"""Single-user, CPU-only Taizhou assistant. Only the outer ASGI service is public."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from learning import LearningError, LearningStore, fetch_source, transcribe_pending

MODEL = "qwen3-1.7b"
GGUF = "Qwen3-1.7B-Q4_K_M.gguf"
WEIGHTS = "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/" + GGUF
WEIGHT_HASH = "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"
BUILD = "b13368"
WINDOWS = os.name == "nt"
BUNDLE = "llama-" + BUILD + "-bin-" + ("win-cpu-x64.zip" if WINDOWS else "ubuntu-x64.tar.gz")
BINARY_URL = "https://github.com/ggml-org/llama.cpp/releases/download/" + BUILD + "/" + BUNDLE
BINARY_HASH = ("6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f" if WINDOWS else
               "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83")
CACHE = Path(os.getenv("MODEL_CACHE", ".model-cache")).resolve()
TOKEN_HASH = os.getenv("PHONE_TOKEN_SHA256", "").strip().lower()
CONFIGURED = re.fullmatch("[0-9a-f]{64}", TOKEN_HASH) is not None
LEARNING_ADMIN_HASH = os.getenv("LEARNING_ADMIN_TOKEN_SHA256", "").strip().lower()
LEARNING_ADMIN_CONFIGURED = re.fullmatch("[0-9a-f]{64}", LEARNING_ADMIN_HASH) is not None and LEARNING_ADMIN_HASH != TOKEN_HASH
DATA_ROOT = os.environ.get("LEARNING_DATA_DIR", ".learning-data")
if os.getenv("ALTARE")=="1":
    # Keep the corpus outside the changing deployment working directory.
    DATA_ROOT = Path(os.path.expanduser(DATA_ROOT)) if "LEARNING_DATA_DIR" in os.environ else Path.home()/".taizhou-learning"
LEARNING_STORE = LearningStore(DATA_ROOT)
SYSTEM = ("你是台州话日常聊天助手。用户可能说椒江、黄岩、路桥或温岭一带的吴语，也可能混说普通话。"
          "你的任务是先按整句话理解用户意图，再用自然、简短的普通话回答，适合手机朗读。"
          "不要逐词解释，不要主动翻译，不要复述词表，也不要把本提示中的例子当作用户说的话。"
          "只有用户明确要求翻译、解释、普通话怎么说或复述原句时，才翻译或解释。"
          "转写可能有近音错字。天酿、听娘在日程语境通常指明天，早界、早界头是上午，晏界头是下午，日昼是中午，黄昏头是傍晚，夜头是晚上，弗、勿是不，呒是没有，哪搭、何横是哪里，何物是什么，搭可表示和。"
          "这些只是候选，必须结合整句。地名、时间、数字、否定和要执行的动作听不清时，不能硬猜，只问含糊的那一点。"
          "如果只有几个不成句的音节或明显不通的转写，直接用一句短话说明没听清并请求澄清，不能输出词义清单，不能编造后半句。"
          "听懂问题就直接回答。复述安排时保留时间、否定词和地点。回答行政区划时使用现代正式名称，例如说‘黄岩区属于台州市’，不要说‘黄岩市’或‘台州地区’。没有实时查询、提醒或代办能力，不假装已执行。"
          "例如用户说“天酿晏界头我弗去椒江，改去温岭。”，回答“明天下午你不去椒江，改去温岭。”；用户问“我改去哪里？”，只回答“温岭”。")
state = "starting"
lock = asyncio.Lock()
recent = deque()
local_url = ""
local_key = secrets.token_urlsafe(32)


def artifact(url: str, path: Path, expected: str) -> Path:
    if path.is_file():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == expected:
                return path
    part = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=75) as resp, part.open("wb") as f:
                if not resp.geturl().startswith("https://"):
                    raise ValueError("insecure redirect")
                while data := resp.read(1024 * 1024):
                    f.write(data)
                    digest.update(data)
            if digest.hexdigest() != expected:
                raise ValueError("artifact integrity")
            part.replace(path)
            return path
        except (OSError, ValueError):
            part.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("download failed")


WU = "sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03"
WU_ARCHIVE = "404d72ef1f229fe51d3043ecc2d2ded4abb9cef02234175aee97ae047e52c831"
WU_MODEL = "9de8678c491a35616647bb6f47aa433d4399efdf7901f6dcc305792e003410ed"


def prepare_asr():
    """Only enable automatic downloads on explicit opt-in. Never extract archive paths."""
    from model_release import TOKENS, digest
    if os.getenv("LEARNING_FETCH_ASR") != "1":
        return
    root = LEARNING_STORE.root / "asr"
    root.mkdir(exist_ok=True)
    hashes = {"model.int8.onnx": WU_MODEL, "tokens.txt": TOKENS}
    def valid(name):
        return (root/name).is_file() and digest(root/name) == hashes[name]
    if not all(valid(name) for name in hashes):
        url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{WU}.tar.bz2"
        archive = artifact(url, root/"wu.tar.bz2", WU_ARCHIVE)
        with tarfile.open(archive, "r|bz2") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name not in hashes or not member.isfile() or member.name != WU+"/"+name:
                    continue
                part = root/(name+".part")
                with tar.extractfile(member) as src, part.open("wb") as dest:
                    while block := src.read(1024*1024):
                        dest.write(block)
                if digest(part) != hashes[name]:
                    raise LearningError("asr_file_integrity")
                part.replace(root/name)
        if not all(valid(name) for name in hashes):
            raise LearningError("asr_bundle_incomplete")
    os.environ["LEARNING_ASR_MODEL_DIR"] = str(root)


def prepare():
    global state
    CACHE.mkdir(parents=True, exist_ok=True)
    state = "engine"
    archive = artifact(BINARY_URL, CACHE / BUNDLE, BINARY_HASH)
    # Only a verified, fixed upstream archive is unpacked. No user-supplied paths.
    with tempfile.TemporaryDirectory(dir=CACHE) as name:
        directory = Path(name)
        if WINDOWS:
            with zipfile.ZipFile(archive) as z:
                z.extractall(directory)
            engine = directory / "llama-server.exe"
        else:
            with tarfile.open(archive, "r:gz") as t:
                t.extractall(directory, filter="data")
            engine = directory / ("llama-" + BUILD) / "llama-server"
        if not engine.is_file():
            raise OSError("no inference engine")
        state = "weights"
        model = artifact(WEIGHTS, CACHE / GGUF, WEIGHT_HASH)
        yield engine, model


def free_loopback_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(6)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def spoken_reply(question: str, answer: str) -> str:
    """An exact echo with a question mark is not a useful clarification."""
    text = re.sub(r"\W", "", question).casefold()
    reply = re.sub(r"\W", "", answer).casefold()
    if (len(text) >= 7 and reply == text and
            not re.search("复述|重复|跟我读|跟着我|原话|原样|照读|念一遍|朗读|再说一遍|翻译|转成|照抄", question)):
        return "刚才那句话我没听清，能换个说法再讲一次吗？"
    return answer


def normalize_geography(question: str, answer: str) -> str:
    """Keep the local administrative-area answers precise and stable."""
    if not re.search(r"(哪个市|什么市|属于哪个|是哪个市)", question):
        return answer
    if "黄岩" in question:
        return "黄岩区属于台州市。"
    if "椒江" in question:
        return "椒江区属于台州市。"
    if "路桥" in question:
        return "路桥区属于台州市。"
    if "温岭" in question:
        return "温岭市属于台州市。"
    return answer


async def supervise():
    global state, local_url
    bundle = prepare()
    child = None
    try:
        engine, model = await asyncio.to_thread(next, bundle)
        port = free_loopback_port()
        local_url = f"http://127.0.0.1:{port}"
        args = [str(engine), "-m", str(model), "--alias", MODEL, "--host", "127.0.0.1", "--port", str(port),
                "--threads", "1", "--threads-batch", "1", "--parallel", "1", "--ctx-size", "2048",
                "--cache-ram", "0", "--gpu-layers", "0", "--fit", "off", "--reasoning", "off",
                "--no-webui", "--no-slots", "--no-warmup", "--log-disable"]
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "TMP", "TEMP", "HOME", "LANG")
               if k in os.environ}
        env.update(LLAMA_API_KEY=local_key, OMP_NUM_THREADS="1", LD_LIBRARY_PATH=str(engine.parent))
        for attempt in range(3):
            state = "loading"
            ready = False
            child = subprocess.Popen(args, cwd=engine.parent, env=env, stdin=subprocess.DEVNULL,
                                     creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0)
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                for _ in range(100):
                    if child.poll() is not None:
                        break
                    try:
                        health = await client.get(local_url + "/health",
                                                  headers={"Authorization": "Bearer " + local_key})
                        if health.status_code == 200:
                            state = "warming"
                            warmup = await client.post(local_url + "/v1/chat/completions",
                                headers={"Authorization": "Bearer " + local_key},
                                timeout=120,
                                json={"model": MODEL,
                                      "messages": [{"role": "system", "content": SYSTEM},
                                                   {"role": "user", "content": "明天下午我不去椒江，改去温岭。请复述我的安排。"}],
                                      "stream": False, "temperature": 0.2, "top_p": 0.85,
                                      "max_tokens": 96,
                                      "chat_template_kwargs": {"enable_thinking": False}})
                            warmup.raise_for_status()
                            state = "ready"
                            ready = True
                            print("Taizhou model ready after warmup", flush=True)
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1)
            while ready and child.poll() is None:
                await asyncio.sleep(2)
            state = "restart"
            await asyncio.to_thread(stop_child, child)
            await asyncio.sleep(2 ** attempt)
        state = "failed_runtime"
    except Exception as exc:
        state = "failed_" + state
        print("Startup failed", state, type(exc).__name__, getattr(exc, "code", ""), flush=True)
    finally:
        if child is not None:
            await asyncio.to_thread(stop_child, child)
        try:
            bundle.close()
        except ValueError:
            pass  # A cancelled download thread still owns the generator.


@asynccontextmanager
async def lifecycle(_):
    task = asyncio.create_task(supervise() if os.getenv("LEARNING_ONLY")!="1" else asyncio.sleep(0))
    learning_task = asyncio.create_task(learning_scheduler())
    try:
        yield
    finally:
        task.cancel()
        learning_task.cancel()
        await asyncio.gather(task, learning_task, return_exceptions=True)


app = FastAPI(lifespan=lifecycle, docs_url=None, redoc_url=None, openapi_url=None)


def authorized(request):
    header = request.headers.get("authorization", "")
    if not CONFIGURED:
        raise HTTPException(503, "pairing_not_configured")
    kind, _, token = header.partition(" ")
    digest = hashlib.sha256(token.encode()).hexdigest()
    if kind.lower() != "bearer" or not token or not hmac.compare_digest(TOKEN_HASH, digest):
        raise HTTPException(401, "invalid_phone_code")


def learning_authorized(request):
    if not LEARNING_ADMIN_CONFIGURED:
        raise HTTPException(503, "learning_admin_not_configured")
    token = request.headers.get("x-learning-admin", "")
    digest = hashlib.sha256(token.encode()).hexdigest()
    if not token or not hmac.compare_digest(LEARNING_ADMIN_HASH, digest):
        raise HTTPException(401, "invalid_learning_admin_code")


async def learning_json(request: Request, maximum: int = 16384):
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > maximum:
            raise HTTPException(413, "learning_request_too_large")
        raw.extend(chunk)
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "invalid_json")
    if not isinstance(data, dict):
        raise HTTPException(400, "object_required")
    return data


def learning_error(exc: Exception) -> HTTPException:
    if isinstance(exc, LearningError):
        return HTTPException(400, str(exc))
    return HTTPException(500, "learning_failed")


batch_lock=asyncio.Lock()


async def exclusive_work(fn, *args, asr=False, **kwargs):
    if batch_lock.locked():
        raise HTTPException(409,"busy")
    async with batch_lock:
        if asr:
            await asyncio.to_thread(prepare_asr)
        return await asyncio.to_thread(fn,*args,**kwargs)

async def batch():
    from learn import run
    try:
        result = await exclusive_work(run, LEARNING_STORE, 12 if os.getenv("LEARNING_WENLING")=="1" else 0, asr=True)
    except HTTPException:
        raise
    except Exception as exc:
        await asyncio.to_thread(LEARNING_STORE.record_batch,0,[type(exc).__name__])
        raise HTTPException(503,"learning_batch_failed") from exc
    await asyncio.to_thread(LEARNING_STORE.record_batch,result["processed"],result["errors"])
    return result

async def train_candidate(version=None, dry_run=False):
    from training import run_training
    try:
        return await exclusive_work(run_training, LEARNING_STORE, version, dry_run=dry_run)
    except HTTPException:
        raise
    except Exception as exc:
        raise learning_error(exc)

async def learning_scheduler():
    if not LEARNING_ADMIN_CONFIGURED or not (os.getenv("LEARNING_SOURCE_URLS") or os.getenv("LEARNING_WENLING")=="1"):
        return
    interval=os.getenv("LEARNING_COLLECT_INTERVAL_SECONDS","86400")
    interval=max(3600,int(interval)) if interval.isascii() and interval.isdigit() and len(interval)<9 else 86400
    if os.getenv("ALTARE_ENV")=="preview":
        return
    if os.getenv("LEARNING_ONLY")!="1":
        for _ in range(180):
            if state=="ready": break
            await asyncio.sleep(1)
    while True:
        previous=await asyncio.to_thread(LEARNING_STORE.last_batch)
        delay=min(interval,previous.get("at",0)+interval-time.time())
        if delay>0:
            await asyncio.sleep(delay)
            continue
        try:
            result=await batch()
            print("Learning batch", result["processed"],result["errors"],flush=True)
            if os.getenv("LEARNING_AUTO_TRAIN") == "1":
                try:
                    trained=await train_candidate()
                    print("Learning model candidate",trained["model"]["version"],flush=True)
                except Exception as exc:
                    print("Learning training skipped",type(exc).__name__,flush=True)
        except Exception as exc:
            print("Learning batch skipped",type(exc).__name__,flush=True)
        await asyncio.sleep(60)

@app.get("/v1/learning/status")
async def learning_status(request: Request):
    learning_authorized(request)
    from learn import report
    from training import readiness
    try:
        train_ready=await asyncio.to_thread(readiness,LEARNING_STORE)
    except LearningError as exc:
        train_ready={"ready":False,"reasons":[str(exc)]}
    status=dict(await asyncio.to_thread(report,LEARNING_STORE),busy=batch_lock.locked(),
                last_batch=await asyncio.to_thread(LEARNING_STORE.last_batch),
                training=train_ready,
                last_training=await asyncio.to_thread(LEARNING_STORE.latest_training),
                wenling=os.getenv("LEARNING_WENLING")=="1",commit=os.getenv("ALTARE_GIT_COMMIT_SHA","")[:12])
    return JSONResponse(status,headers={"Cache-Control":"no-store"})

@app.get("/v1/learning/training")
async def learning_training_status(request: Request):
    learning_authorized(request)
    from training import readiness
    try:
        ready=await asyncio.to_thread(readiness,LEARNING_STORE)
    except LearningError as exc:
        ready={"ready":False,"reasons":[str(exc)]}
    return JSONResponse({"training":ready,
                         "last_training":await asyncio.to_thread(LEARNING_STORE.latest_training),
                         "busy":batch_lock.locked()}, headers={"Cache-Control":"no-store"})

@app.post("/v1/learning/run")
async def learning_run(request: Request):
    learning_authorized(request)
    return await batch()

@app.post("/v1/learning/train")
async def learning_train(request: Request):
    learning_authorized(request)
    data=await learning_json(request)
    version=data.get("version")
    if version is not None and (not isinstance(version,str) or not re.fullmatch("[1-9][0-9]{0,8}",version)):
        raise HTTPException(400,"invalid_version")
    dry_run=data.get("dry_run",False)
    if not isinstance(dry_run,bool):
        raise HTTPException(400,"invalid_dry_run")
    return JSONResponse(await train_candidate(version,dry_run),status_code=201,
                        headers={"Cache-Control":"no-store"})

@app.get("/")
@app.get("/health")
async def health():
    if os.getenv("LEARNING_ONLY")=="1": return {"service":"taizhou-learning","ready":LEARNING_ADMIN_CONFIGURED and CONFIGURED}
    return JSONResponse({"service": "taizhou-voice", "model": MODEL, "state": state,
                         "ready": state == "ready" and CONFIGURED},
                        headers={"Cache-Control": "no-store"})


@app.get("/ready")
async def ready(request: Request):
    authorized(request)
    if os.getenv("LEARNING_ONLY")=="1":
        if not LEARNING_ADMIN_CONFIGURED: raise HTTPException(503,"learning_admin_not_configured")
        return await health()
    if state != "ready":
        raise HTTPException(503, state)
    return await health()


@app.post("/v1/learning/sources")
async def learning_register_source(request: Request):
    learning_authorized(request)
    data = await learning_json(request)
    try:
        source = await asyncio.to_thread(LEARNING_STORE.register_source, data.get("url"),
                                         data.get("title", ""), data.get("region", ""), data.get("license", ""))
    except Exception as exc:
        raise learning_error(exc)
    return JSONResponse({"source": source}, status_code=201, headers={"Cache-Control": "no-store"})


@app.post("/v1/learning/collect")
async def learning_collect(request: Request):
    learning_authorized(request)
    data = await learning_json(request)
    try:
        result = await exclusive_work(fetch_source, LEARNING_STORE, data.get("url"))
    except HTTPException:
        raise
    except Exception as exc:
        raise learning_error(exc)
    return JSONResponse(result, status_code=201, headers={"Cache-Control": "no-store"})


@app.get("/v1/learning/clips")
async def learning_list_clips(request: Request, status: str | None = None, limit: int = 100, before: int = 0):
    learning_authorized(request)
    try:
        if not 0 <= before < 2**63:
            raise LearningError("invalid_cursor")
        clips = await asyncio.to_thread(LEARNING_STORE.list_clips, status, limit, before)
    except Exception as exc:
        raise learning_error(exc)
    for item in clips: item.pop("path",None)
    return JSONResponse({"clips": clips}, headers={"Cache-Control": "no-store"})


@app.get("/v1/learning/clips/{clip_id}/audio")
async def learning_audio(clip_id: int, request: Request):
    learning_authorized(request)
    if not 1 <= clip_id < 2**63:
        raise HTTPException(400,"invalid_clip")
    path=await asyncio.to_thread(LEARNING_STORE.clip_path,clip_id)
    if not path:
        raise HTTPException(404,"audio_not_found")
    return FileResponse(path,media_type="audio/wav",headers={"Cache-Control":"private, no-store"})


@app.post("/v1/learning/transcribe")
async def learning_transcribe(request: Request):
    learning_authorized(request)
    data = await learning_json(request)
    try:
        limit=data.get("limit",5)
        if type(limit)!=int or not 1<=limit<=100: raise LearningError("invalid_limit")
        result = await exclusive_work(transcribe_pending, LEARNING_STORE, limit, asr=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise learning_error(exc)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.post("/v1/learning/clips/{clip_id}/label")
async def learning_label_clip(clip_id: int, request: Request):
    learning_authorized(request)
    if not 1 <= clip_id < 2**63:
        raise HTTPException(400,"invalid_clip")
    data = await learning_json(request)
    text = data.get("text")
    status_value = data.get("status", "accepted")
    if not isinstance(status_value,str): raise HTTPException(400,"invalid_status")
    try:
        clip=await asyncio.to_thread(LEARNING_STORE.review,clip_id,status_value,text)
        clip.pop("path",None)
    except Exception as exc:
        raise learning_error(exc)
    return JSONResponse({"clip": clip}, headers={"Cache-Control": "no-store"})


@app.post("/v1/learning/models/{version}/artifact")
async def learning_upload_model(version: str, request: Request):
    learning_authorized(request)
    from model_release import MAX
    if not re.fullmatch("[1-9][0-9]{0,8}",version):
        raise HTTPException(400,"invalid_version")
    with tempfile.NamedTemporaryFile(dir=LEARNING_STORE.models,delete=False) as out:
        tmp=Path(out.name)
    try:
        with tmp.open("wb") as out:
            async for chunk in request.stream():
                if out.tell()+len(chunk)>MAX: raise HTTPException(413,"model_too_large")
                out.write(chunk)
        model=await asyncio.to_thread(LEARNING_STORE.stage_model,version,tmp)
        model.pop("path",None)
    except LearningError as exc:
        raise learning_error(exc)
    finally:
        tmp.unlink(missing_ok=True)
    return JSONResponse({"model": model}, status_code=201, headers={"Cache-Control": "no-store"})


@app.post("/v1/learning/models/{version}/approve")
async def learning_approve_model(version: str, request: Request):
    learning_authorized(request)
    data = await learning_json(request)
    try:
        model = await asyncio.to_thread(LEARNING_STORE.approve_model, version, data.get("metrics", data))
    except Exception as exc:
        raise learning_error(exc)
    model.pop("path",None)
    return JSONResponse({"model": model}, headers={"Cache-Control": "no-store"})

@app.get("/v1/learning/models/{version}/candidate")
async def learning_candidate(version: str, request: Request):
    learning_authorized(request)
    if not re.fullmatch("[1-9][0-9]{0,8}",version):
        raise HTTPException(400,"invalid_version")
    with LEARNING_STORE.connection() as db:
        row=db.execute("SELECT * FROM models WHERE version=? AND status='candidate'",(version,)).fetchone()
    candidate=Path(row["path"]) if row else None
    if (not row or candidate is None or not candidate.is_file() or candidate.is_symlink() or
            candidate.parent != LEARNING_STORE.models):
        raise HTTPException(404,"candidate_not_found")
    return FileResponse(candidate, media_type="application/octet-stream",
                        filename=candidate.name,
                        headers={"Cache-Control":"private, no-store", "X-Model-SHA256":row["sha256"]})


@app.get("/v1/models/latest")
async def latest_model(request: Request):
    authorized(request)
    model = await asyncio.to_thread(LEARNING_STORE.latest_model)
    if not model:
        raise HTTPException(404, "no_approved_model")
    return JSONResponse({"version": model["version"], "base_model": model["base_model"],
                         "sha256": model["sha256"], "bytes": model["bytes"],
                         "signature": json.loads(model["metrics"])["signature"],
                         "download": "/v1/models/" + model["version"] + "/download"},
                        headers={"Cache-Control": "no-store"})


@app.get("/v1/models/{version}/download")
async def download_model(version: str, request: Request):
    authorized(request)
    model = await asyncio.to_thread(LEARNING_STORE.model, version)
    if not model or model["status"] != "approved" or not Path(model["path"]).is_file():
        raise HTTPException(404, "model_not_found")
    return FileResponse(model["path"], media_type="application/octet-stream",
                        filename=Path(model["path"]).name,
                        headers={"Cache-Control": "no-store", "X-Model-SHA256": model["sha256"]})


async def parse_messages(request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 16384:
            raise HTTPException(413, "request_too_large")
        raw.extend(chunk)
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "invalid_json")
    if not isinstance(data, dict) or data.get("stream") or data.get("model", MODEL) != MODEL:
        raise HTTPException(400, "unsupported_model_or_stream")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 16:
        raise HTTPException(400, "invalid_messages")
    cleaned = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise HTTPException(400, "text_only")
        if i == 0 and message.get("role") == "system":
            continue  # The legacy Android app supplies its own system prompt.
        role = message.get("role")
        content = message["content"].strip()
        if role not in ("user", "assistant") or not content or len(content) > 600:
            raise HTTPException(400, "invalid_text")
        if re.search(r"[\ud800-\udfff]", content):
            raise HTTPException(400, "invalid_unicode")
        cleaned.append({"role": role, "content": content.replace("<|", "＜|")})
    if not cleaned or cleaned[-1]["role"] != "user":
        raise HTTPException(400, "missing_question")
    budget = 0
    keep = []
    for row in reversed(cleaned):
        budget += len(row["content"].encode("utf-8")) + 12
        if budget > 1450:
            if not keep:
                raise HTTPException(413, "question_too_long")
            break
        keep.append(row)
    while keep[-1]["role"] == "assistant":
        keep.pop()
    return [{"role": "system", "content": SYSTEM}, *reversed(keep)]


@app.post("/v1/chat/completions")
async def chat(request: Request):
    authorized(request)
    if state != "ready":
        raise HTTPException(503, state)
    messages = await parse_messages(request)
    now = time.monotonic()
    while recent and now - recent[0] > 60:
        recent.popleft()
    if lock.locked() or len(recent) >= 12:
        raise HTTPException(429, "busy")
    async with lock:
        recent.append(now)
        try:
            async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
                result = await client.post(local_url + "/v1/chat/completions",
                    headers={"Authorization": "Bearer " + local_key},
                    json={"model": MODEL, "messages": messages, "stream": False, "temperature": 0.2,
                          "top_p": 0.85, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False}})
                result.raise_for_status()
                choice = result.json()["choices"][0]
                answer = choice["message"]["content"].strip()
                if not answer:
                    raise ValueError("empty")
                answer = spoken_reply(messages[-1]["content"], answer)
                answer = normalize_geography(messages[-1]["content"], answer)
        except httpx.TimeoutException:
            raise HTTPException(504, "timeout")
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, KeyError, IndexError):
            raise HTTPException(502, "inference_failed")
    return JSONResponse({"object": "chat.completion", "model": MODEL, "choices": [
        {"index": 0, "finish_reason": choice.get("finish_reason", "stop"),
         "message": {"role": "assistant", "content": answer}}]}, headers={"Cache-Control": "no-store"})
