"""Small, auditable learning pipeline for the Taizhou voice service.

The inference service stays text-only. This module keeps collected media and
model artifacts in a separate directory, requires an administrator token for
every mutation, and leaves automatically transcribed clips as candidates until
they are approved. It intentionally does not scrape arbitrary sites or replace
the production model by itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import io
import tempfile
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from contextlib import contextmanager
from threading import RLock
from typing import Any, Dict, List, Optional


MAX_SOURCE_BYTES = 50 * 1024 * 1024
MAX_TEXT = 240
ALLOWED_AUDIO = {"audio/wav", "audio/x-wav", "audio/wave", "application/wav"}
ALLOWED_SCHEMES = {"https"}


class LearningError(ValueError):
    pass


def utc_now() -> int:
    return int(time.time())


def clean_text(value: Any, *, required: bool = True) -> str:
    if not isinstance(value, str):
        if required:
            raise LearningError("text_required")
        return ""
    text = value.strip()
    if required and not text:
        raise LearningError("text_required")
    if len(text) > MAX_TEXT or re.search(r"[\x00-\x1f\ud800-\udfff]", text):
        raise LearningError("text_invalid")
    return text


def validate_url(value: Any) -> str:
    url = clean_text(value)
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError as exc:
        raise LearningError("invalid_url") from exc
    if any(c in url for c in ("@", "\\", "#", " ")) or not parsed.hostname or not re.fullmatch(r"[a-z0-9.-]+", parsed.hostname):
        raise LearningError("invalid_url")
    if parsed.scheme not in ALLOWED_SCHEMES or not parsed.hostname or parsed.username or parsed.password:
        raise LearningError("https_url_required")
    if port not in (None, 443):
        raise LearningError("https_port_required")
    return url


def allowed_hosts() -> set[str]:
    raw = os.getenv("LEARNING_ALLOWED_HOSTS", "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def check_host(url: str) -> None:
    host = urllib.parse.urlparse(url).hostname.lower()
    hosts = allowed_hosts()
    if not hosts or host not in hosts:
        raise LearningError("source_host_not_allowed")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_wav(path: Path) -> Dict[str, Any]:
    try:
        with wave.open(io.BytesIO(path) if isinstance(path,bytes) else str(path), "rb") as audio:
            channels = audio.getnchannels()
            rate = audio.getframerate()
            width = audio.getsampwidth()
            frames = audio.getnframes()
            if frames > 960000 or len(audio.readframes(frames)) != frames*channels*width:
                raise LearningError("invalid_wav_length")
    except (wave.Error, EOFError, OSError) as exc:
        raise LearningError("wav_required") from exc
    if channels != 1 or rate != 16000 or width != 2:
        raise LearningError("wav_must_be_16khz_mono_pcm16")
    if frames < 1600 or frames > 16000 * 60:
        raise LearningError("wav_duration_out_of_range")
    return {"channels": channels, "sample_rate": rate, "sample_width": width,
            "frames": frames, "duration": round(frames / rate, 3)}


def heuristic_score(text: str) -> float:
    """Score transcript shape, not ASR confidence.

    sherpa's CTC result used here does not expose calibrated confidence. The
    value is therefore only a filtering hint and is recorded as such.
    """
    text = clean_text(text)
    if "<unk>" in text or re.search(r"[\x00-\x1f]", text):
        return 0.0
    han = len(re.findall(r"[\u3400-\u9fff]", text))
    if han == 0:
        return 0.15
    score = 0.55
    if 2 <= han <= 80:
        score += 0.25
    if len(set(text)) >= max(2, min(8, han // 2)):
        score += 0.10
    if re.search(r"[。！？!?，,]$", text):
        score += 0.05
    if re.search(r"(.)\1{3,}", text):
        score -= 0.30
    return max(0.0, min(1.0, round(score, 3)))


class LearningStore:
    def __init__(self, root: Optional[str] = None):
        self.root = Path(root or os.getenv("LEARNING_DATA_DIR", ".learning-data")).resolve()
        self.clips = self.root / "clips"
        self.models = self.root / "models"
        self.root.mkdir(parents=True, exist_ok=True)
        self.clips.mkdir(exist_ok=True)
        self.models.mkdir(exist_ok=True)
        self.db = self.root / "learning.sqlite3"
        self.lock = RLock()
        self._init_db()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=20000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def connection(self):
        conn = self.connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.lock, self.connection() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY,
                url TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL DEFAULT '',
                region TEXT NOT NULL DEFAULT '',
                license TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'registered',
                last_collected INTEGER,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clips (
                id INTEGER PRIMARY KEY,
                source_id INTEGER REFERENCES sources(id) ON DELETE SET NULL,
                sha256 TEXT NOT NULL UNIQUE,
                path TEXT NOT NULL,
                content_type TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                duration REAL,
                raw_text TEXT,
                normalized_text TEXT,
                score REAL,
                score_kind TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                error TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS origins (
                source_id INTEGER NOT NULL REFERENCES sources(id),
                member TEXT NOT NULL, media_hash TEXT NOT NULL,
                start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
                clip_id INTEGER NOT NULL REFERENCES clips(id), reference TEXT NOT NULL,
                PRIMARY KEY(source_id,member,media_hash,start_ms)
            );
            CREATE INDEX IF NOT EXISTS by_clip ON origins(clip_id);
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY,
                finished_at INTEGER NOT NULL,
                processed INTEGER NOT NULL,
                errors TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY,
                version TEXT NOT NULL UNIQUE,
                path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                bytes INTEGER NOT NULL,
                base_model TEXT NOT NULL,
                metrics TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'candidate',
                created_at INTEGER NOT NULL,
                approved_at INTEGER
            );
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY,
                version TEXT,
                started_at INTEGER NOT NULL,
                finished_at INTEGER,
                status TEXT NOT NULL,
                clips INTEGER NOT NULL DEFAULT 0,
                seconds REAL NOT NULL DEFAULT 0,
                command TEXT NOT NULL DEFAULT '',
                artifact_sha256 TEXT,
                artifact_bytes INTEGER,
                details TEXT NOT NULL DEFAULT '{}',
                error TEXT
            );
            """)

    def register_source(self, url: str, title: str = "", region: str = "", license_name: str = "") -> Dict[str, Any]:
        url = validate_url(url)
        title, region, license_name = clean_text(title, required=False), clean_text(region, required=False), clean_text(license_name, required=False)
        now = utc_now()
        with self.lock, self.connection() as db:
            try:
                row = db.execute("INSERT INTO sources(url,title,region,license,created_at) VALUES(?,?,?,?,?) RETURNING *",
                                 (url, title, region, license_name, now)).fetchone()
            except sqlite3.IntegrityError:
                row = db.execute("SELECT * FROM sources WHERE url=?", (url,)).fetchone()
        return dict(row)

    def source_for_url(self, url: str) -> Dict[str, Any]:
        with self.lock, self.connection() as db:
            row = db.execute("SELECT * FROM sources WHERE url=?", (url,)).fetchone()
        if row is None:
            raise LearningError("source_not_registered")
        return dict(row)

    def save_media(self, source_id: Optional[int], data: bytes, content_type: str, *, status: str = "pending") -> Dict[str, Any]:
        if not data or len(data) > MAX_SOURCE_BYTES:
            raise LearningError("media_size_invalid")
        content_type = (content_type or "application/octet-stream").split(";", 1)[0].lower()
        digest = sha256_bytes(data)
        if content_type not in ALLOWED_AUDIO or status!="pending":
            raise LearningError("wav_required")
        duration = inspect_wav(data)["duration"]
        target = self.clips / (digest+".wav")
        if not target.exists() or sha256_bytes(target.read_bytes())!=digest:
            with tempfile.NamedTemporaryFile(dir=self.clips,delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name,target)
        now = utc_now()
        with self.lock, self.connection() as db:
            existing = db.execute("SELECT * FROM clips WHERE sha256=?", (digest,)).fetchone()
            if existing:
                return dict(existing)
            row = db.execute("""INSERT INTO clips(source_id,sha256,path,content_type,bytes,duration,status,created_at,updated_at)
                               VALUES(?,?,?,?,?,?,?,?,?) RETURNING *""",
                             (source_id, digest, str(target), content_type, len(data), duration, status, now, now)).fetchone()
        return dict(row)

    def record_batch(self, processed, errors):
        with self.lock, self.connection() as db:
            db.execute("INSERT INTO batches(finished_at,processed,errors) VALUES (?,?,?)",
                       (utc_now(), processed, json.dumps(errors)))

    def last_batch(self):
        with self.connection() as db:
            row = db.execute("SELECT * FROM batches ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return {}
        return dict(at=row["finished_at"], processed=row["processed"], errors=json.loads(row["errors"]))

    def list_clips(self, status: Optional[str] = None, limit: int = 100, before: int = 0) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self.lock, self.connection() as db:
            rows = db.execute("""SELECT c.*,o.reference,o.member,o.start_ms,o.end_ms,
                       s.title,s.region,s.license FROM clips c
                    LEFT JOIN origins o ON o.rowid=(SELECT min(rowid) FROM origins WHERE clip_id=c.id)
                    LEFT JOIN sources s ON s.id=o.source_id
                    WHERE (? IS NULL OR c.status=?) AND (?=0 OR c.id<?)
                    ORDER BY c.id DESC LIMIT ?""",
                    (status, status, before, before, limit)).fetchall()
        return [dict(row) for row in rows]

    def set_clip(self, clip_id: int, **fields: Any) -> Dict[str, Any]:
        allowed = {"raw_text", "normalized_text", "score", "score_kind", "status", "error"}
        fields = {key: value for key, value in fields.items() if key in allowed}
        if not fields:
            raise LearningError("no_clip_update")
        if "raw_text" in fields and fields["raw_text"] is not None:
            fields["raw_text"] = clean_text(fields["raw_text"])
        if "normalized_text" in fields and fields["normalized_text"] is not None:
            fields["normalized_text"] = clean_text(fields["normalized_text"])
        fields["updated_at"] = utc_now()
        assignment = ",".join(key + "=?" for key in fields)
        with self.lock, self.connection() as db:
            values = list(fields.values()) + [int(clip_id)]
            db.execute(f"UPDATE clips SET {assignment} WHERE id=?", values)
            row = db.execute("SELECT * FROM clips WHERE id=?", (int(clip_id),)).fetchone()
        if row is None:
            raise LearningError("clip_not_found")
        return dict(row)

    def clip_path(self,clip_id):
        with self.connection() as db:
            row=db.execute("SELECT sha256,path FROM clips WHERE id=?",(clip_id,)).fetchone()
        if not row:
            return None
        file=self.clips/(row["sha256"]+".wav")
        if (file.is_file() and not file.is_symlink() and file.parent==self.clips and
                sha256_bytes(file.read_bytes())==row["sha256"]):
            return file
        return None

    def has_clip(self,clip_id):
        return self.clip_path(clip_id) is not None

    def claim(self):
        with self.lock,self.connection() as db:
            now=utc_now()
            row=db.execute("""UPDATE clips SET status='transcribing',updated_at=?,error=NULL WHERE id=(
              SELECT id FROM clips WHERE content_type IN ('audio/wav','audio/x-wav','audio/wave','application/wav')
              AND (status='pending' OR (status='transcribing' AND updated_at<?)) ORDER BY id LIMIT 1)
              RETURNING *""",(now,now-900)).fetchone()
            if row is None: return None
            refs=db.execute("SELECT DISTINCT reference FROM origins WHERE clip_id=? AND reference!=''",(row["id"],)).fetchall()
            return dict(row,reference=[r[0] for r in refs])

    def review(self,clip_id,status,text=None):
        if status not in ("accepted","rejected","candidate","pending"):
            raise LearningError("invalid_status")
        if status=="accepted": text=clean_text(text)
        with self.lock,self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM clips WHERE id=?",(clip_id,)).fetchone()
            if not row or row["status"] in ("pending","transcribing","needs_audio_extraction"):
                raise LearningError("clip_not_reviewable")
            clip_file=self.clips/(row["sha256"]+".wav")
            intact=(clip_file.is_file() and not clip_file.is_symlink() and
                    clip_file.parent==self.clips and sha256_bytes(clip_file.read_bytes())==row["sha256"])
            if status=="accepted" and (not intact or not db.execute(
                    "SELECT 1 FROM origins o JOIN sources s ON o.source_id=s.id WHERE clip_id=? AND s.license!=''",(clip_id,)).fetchone()):
                raise LearningError("licensed_clip_required")
            if status=="accepted":
                return dict(db.execute("""UPDATE clips SET normalized_text=?,status='accepted',updated_at=?,
                    score=1.0,score_kind='human',error=NULL WHERE id=? RETURNING *""",
                    (text,utc_now(),clip_id)).fetchone())
            return dict(db.execute("""UPDATE clips SET normalized_text=raw_text,status=?,updated_at=?,
                    score=NULL,score_kind=NULL,error=NULL WHERE id=? RETURNING *""",
                    (status,utc_now(),clip_id)).fetchone())

    def stage_model(self,version,tmp):
        from model_release import digest,payload,BASE
        size=tmp.stat().st_size
        sha=digest(tmp)
        try: payload(version,size,sha)
        except ValueError as exc: raise LearningError("invalid_model_metadata") from exc
        target=self.models/(version+"-"+sha+".onnx")
        with self.lock,self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM models WHERE version=?",(version,)).fetchone():
                raise LearningError("model_version_exists")
            os.replace(tmp,target)
            row=db.execute("""INSERT INTO models(version,path,sha256,bytes,base_model,status,created_at)
                          VALUES(?,?,?,?,?,'candidate',?) RETURNING *""",
                         (version,str(target),sha,size,BASE,utc_now())).fetchone()
        return dict(row)

    def approve_model(self,version,proof):
        from model_release import verify
        with self.lock,self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM models WHERE version=? AND status='candidate'",(version,)).fetchone()
            if not row or not verify(row,proof):
                raise LearningError("signed_evaluation_required")
            newest=db.execute("SELECT max(CAST(version AS INTEGER)) FROM models WHERE status='approved' AND metrics LIKE '%signature%'").fetchone()[0]
            if newest and int(version)<=newest: raise LearningError("old_model")
            return dict(db.execute("""UPDATE models SET metrics=?,status='approved',approved_at=?
                       WHERE version=? RETURNING *""",
                       (json.dumps(dict(passed=True,signature=proof["signature"])),utc_now(),version)).fetchone())

    def latest_model(self):
        return self.model(None)

    def model(self,version):
        from model_release import verify
        with self.connection() as db:
            rows=db.execute("""SELECT * FROM models WHERE status='approved' AND (? IS NULL OR version=?)
                             ORDER BY CAST(version AS INTEGER) DESC""",(version,version)).fetchall()
        for row in rows:
            if verify(row,json.loads(row["metrics"])): return dict(row)
        return None

    def training_examples(self):
        """Return only human-labelled, licensed and integrity-checked examples.

        Machine candidates and review items are intentionally excluded. A
        missing or changed WAV is a hard error so a trainer cannot silently
        learn from an incomplete corpus.
        """
        with self.lock, self.connection() as db:
            rows = db.execute("""SELECT c.id,c.sha256,c.path,c.duration,c.normalized_text,
                    o.reference,s.license
                FROM clips c
                JOIN origins o ON o.clip_id=c.id
                JOIN sources s ON s.id=o.source_id
                WHERE c.status='accepted' AND c.normalized_text IS NOT NULL
                  AND c.normalized_text!='' AND s.license!=''
                GROUP BY c.id ORDER BY c.id""").fetchall()
        result=[]
        for row in rows:
            path=self.clip_path(row["id"])
            if path is None or sha256_bytes(path.read_bytes()) != row["sha256"]:
                raise LearningError("training_audio_integrity")
            result.append(dict(row, path=str(path)))
        return result

    def next_model_version(self):
        with self.lock, self.connection() as db:
            row=db.execute("SELECT max(CAST(version AS INTEGER)) FROM models").fetchone()
        return str((row[0] or 0)+1)

    def start_training(self, version, clips, seconds, command):
        with self.lock, self.connection() as db:
            row=db.execute("""INSERT INTO training_runs(version,started_at,status,clips,seconds,command)
                VALUES(?,?,?,?,?,?) RETURNING *""", (version,utc_now(),"running",clips,seconds,command)).fetchone()
        return dict(row)

    def finish_training(self, run_id, status, *, artifact_sha256=None, artifact_bytes=None,
                        details=None, error=None):
        with self.lock, self.connection() as db:
            row=db.execute("""UPDATE training_runs SET finished_at=?,status=?,artifact_sha256=?,
                    artifact_bytes=?,details=?,error=? WHERE id=? RETURNING *""",
                    (utc_now(),status,artifact_sha256,artifact_bytes,json.dumps(details or {},ensure_ascii=False),
                     error,run_id)).fetchone()
        if row is None: raise LearningError("training_run_not_found")
        return dict(row)

    def latest_training(self):
        with self.lock, self.connection() as db:
            row=db.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT 1").fetchone()
        if row is None: return {}
        result=dict(row)
        try: result["details"]=json.loads(result["details"])
        except (TypeError,ValueError): pass
        return result


class TaizhouTranscriber:
    def __init__(self):
        self._recognizer = None

    def recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        try:
            import sherpa_onnx as sh
        except ImportError as exc:
            raise LearningError("transcriber_not_installed") from exc
        model_dir = Path(os.getenv("LEARNING_ASR_MODEL_DIR") or Path(__file__).resolve().parents[1] / "android/assets/wu")
        model = model_dir / "model.int8.onnx"
        tokens = model_dir / "tokens.txt"
        if not model.is_file() or not tokens.is_file():
            raise LearningError("transcriber_model_missing")
        self._recognizer = sh.OfflineRecognizer.from_wenet_ctc(model=str(model), tokens=str(tokens), num_threads=1)
        return self._recognizer

    def transcribe(self, path: Path) -> str:
        try:
            import numpy as np
            import soundfile as sf
        except ImportError as exc:
            raise LearningError("audio_decoder_not_installed") from exc
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != 16000:
            raise LearningError("wav_must_be_16khz")
        pcm = np.asarray(audio.mean(axis=1), dtype="float32")
        if not np.isfinite(pcm).all() or np.std(pcm)<0.001:
            return ""
        pcm=np.pad(pcm,(4000,5000))
        recognizer = self.recognizer()
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, pcm)
        recognizer.decode_stream(stream)
        return clean_text(stream.result.text.strip()) if stream.result.text.strip() else ""


def transcribe_pending(store: LearningStore, limit: int = 5) -> Dict[str, Any]:
    transcriber = TaizhouTranscriber()
    counts=dict(processed=0,candidate=0,rejected=0,review=0,failed=0)
    for _ in range(max(1,min(100,int(limit)))):
        clip=store.claim()
        if not clip: break
        counts["processed"]+=1
        try:
            path=store.clip_path(clip["id"])
            if path is None: raise LearningError("clip_changed")
            text=transcriber.transcribe(path)
            score=heuristic_score(text) if text else 0.0
            reason=None
            if clip["reference"] and clip["reference"]!=[re.sub(r"\W","",text)]:
                status,reason="review","reference_mismatch"
            elif not text or score<0.4:
                status,reason="rejected","empty_or_noisy"
            elif score<0.65 and not clip["reference"]:
                status,reason="review","short_or_repetitive"
            else:
                status="candidate"
            store.set_clip(clip["id"],raw_text=text or None,normalized_text=text or None,score=score,
                           score_kind="text_heuristic",status=status,error=reason)
            counts[status]+=1
        except Exception as exc:
            store.set_clip(clip["id"],status="error",error=str(exc)[:100] if isinstance(exc,LearningError) else "decode_failed")
            counts["failed"]+=1
    return counts


def fetch_source(store: LearningStore, url: str) -> Dict[str, Any]:
    url = validate_url(url)
    check_host(url)
    source = store.source_for_url(url)
    if not source["license"] or not source["region"]:
        raise LearningError("register_rights_and_region_first")
    from field_audio import read_url
    from audio_ingest import ingest
    try:
        data=read_url(url,MAX_SOURCE_BYTES)
    except (OSError,ValueError) as exc:
        raise LearningError("source_fetch_failed") from exc
    ids=ingest(store,source,data)
    return {"source_id":source["id"],"clip_ids":ids}
