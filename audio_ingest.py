"""Decode approved media with a local demuxer only. Never interpret a playlist."""
from pathlib import Path
import io
import os
import subprocess
import wave
import shutil
from learning import LearningError, MAX_SOURCE_BYTES

RATE = 16000
MAX_SECONDS = 600

def pcm16(data):
    if not 0 < len(data) <= MAX_SOURCE_BYTES:
        raise LearningError("media_size_invalid")
    if data[:4]==b"RIFF" and data[8:12]==b"WAVE":
        fmt="wav"
    elif data.startswith(b"\x1aE\xdf\xa3"):
        fmt="matroska"
    elif data[:4]==b"OggS":
        fmt="ogg"
    elif data[:4]==b"fLaC":
        fmt="flac"
    elif data.startswith(b"ID3") or data[:2] in (b"\xff\xfb",b"\xff\xf3",b"\xff\xf2"):
        fmt="mp3"
    elif data[4:8]==b"ftyp":
        fmt="mov"
    else:
        raise LearningError("unsupported_media")
    ff=shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    try:
        p=subprocess.run([ff,"-nostdin","-v","error","-xerror","-max_alloc","67108864",
                "-protocol_whitelist","pipe","-threads","1","-f",fmt,"-i","pipe:0","-map","0:a:0",
                "-t",str(MAX_SECONDS+1),"-vn","-sn","-dn","-ar",str(RATE),"-ac","1","-f","s16le","pipe:1"],
                input=data,capture_output=True,timeout=65,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise LearningError("decoder_unavailable") from exc
    if p.returncode or not 3200<=len(p.stdout)<=MAX_SECONDS*RATE*2:
        raise LearningError("invalid_or_long_audio")
    return p.stdout

def chunks(pcm):
    import numpy as np
    x=np.frombuffer(pcm,dtype="<i2").astype("float32")
    pos=0
    while pos<len(x):
        end=min(len(x),pos+12*RATE)
        if end<len(x):
            start=end-4*RATE
            power=np.mean(x[start:end].reshape(-1,320)**2,axis=1)
            end=start+(int(np.argmin(np.convolve(power,np.ones(8),"valid")))+4)*320
            if len(x)-end < RATE: end=len(x)
        buf=io.BytesIO()
        with wave.open(buf,"wb") as w:
            w.setparams((1,2,RATE,0,"NONE","not compressed"))
            w.writeframes(pcm[2*pos:2*end])
        yield pos//16,end//16,buf.getvalue()
        pos=end

def ingest(store,source,data,member="",reference=""):
    from learning import sha256_bytes,utc_now
    digest=sha256_bytes(data)
    with store.connection() as db:
        known=db.execute("SELECT clip_id FROM origins WHERE source_id=? AND member=? AND media_hash=? ORDER BY start_ms",
                         (source["id"],member,digest)).fetchall()
    if known and all(store.has_clip(row[0]) for row in known):
        return [row[0] for row in known]
    rows=[]
    for start,end,wav in chunks(pcm16(data)):
        clip=store.save_media(source["id"],wav,"audio/wav")
        rows.append((source["id"],member,digest,start,end,clip["id"],reference))
    with store.connection() as db:
        db.executemany("INSERT OR IGNORE INTO origins VALUES(?,?,?,?,?,?,?)",rows)
        db.execute("UPDATE sources SET status='collected',last_collected=? WHERE id=?",(utc_now(),source["id"]))
    return [r[5] for r in rows]

def wenling(store,limit,offline=False):
    from field_audio import collect, URL, ATTRIBUTION
    src=store.register_source(URL,"温岭词汇田野录音","温岭",ATTRIBUTION)
    ids=[]
    for member,data in collect(store.root/"field",limit,offline):
        # Word prompts in filenames are independent weak labels, not ASR output.
        ids.extend(ingest(store,src,data,member,member[5:].split("：",1)[0][:12]))
    return len(set(ids))
