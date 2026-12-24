"""Bounded collection + transcription batch. Also usable without hosting the chat model."""
import argparse
import json
import os
from pathlib import Path
from learning import LearningStore,transcribe_pending,fetch_source,sha256_bytes
from audio_ingest import wenling,ingest

WIKI="https://commons.wikimedia.org/wiki/File:Jiali_speaking_%E6%B8%A9%E5%B2%AD%E8%AF%9D_-_Wenlingnese_-_Wenling_Hua.webm"
def report(store):
    with store.connection() as db:
        counts=dict(db.execute("SELECT status,count(*) FROM clips GROUP BY status"))
        sources=[dict(row) for row in db.execute("""SELECT s.title,s.region,s.license,count(DISTINCT clip_id) AS clips
          FROM sources s JOIN origins o ON o.source_id=s.id GROUP BY s.id""")]
        seconds=db.execute("SELECT round(sum(duration),2) FROM clips").fetchone()[0]
    return dict(sources=sources,status=counts,seconds=seconds,clips=sum(counts.values()))

def run(store,limit,video=None,offline=False,max_batches=3):
    errors=[]
    if video:
        data=Path(video).read_bytes()
        if sha256_bytes(data)!="f8c91c5490a0a34bfe0646c0031853523c25e124669b185534e7ae01479918de":
            raise ValueError("wrong_wenling_video")
        src=store.register_source(WIKI,"温岭话口述","温岭","Wikitongues, Inc · Public domain per Wikimedia Commons")
        ingest(store,src,data)
    if limit or offline:
        try:
            wenling(store,limit,offline)
        except Exception as exc:
            errors.append("wenling:"+type(exc).__name__)
    if not offline:
        for url in os.getenv("LEARNING_SOURCE_URLS","").split(","):
            if url.strip():
                try: fetch_source(store,url.strip())
                except Exception as exc: errors.append("source:"+type(exc).__name__)
    processed=0
    for _ in range(max_batches):
        counts=transcribe_pending(store,40)
        processed+=counts["processed"]
        if counts["failed"]: errors.append("asr_failure")
        if counts["processed"]<40 or counts["failed"]: break
    return dict(report(store),processed=processed,errors=errors)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default=os.environ.get("LEARNING_DATA_DIR",".learning-data"))
    parser.add_argument("--limit",type=int,default=12)
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--wenling-video")
    args=parser.parse_args()
    s=LearningStore(args.root)
    result=run(s,args.limit,args.wenling_video,args.offline,20)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    (s.root/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    if result["errors"]: raise SystemExit(1)
