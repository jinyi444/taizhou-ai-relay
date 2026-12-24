"""Read only WAV members from a pinned public Wenling field collection."""
import hashlib
import io
import json
import os
import re
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

RECORD = "https://zenodo.org/api/records/21759387"
URL = RECORD + "/files/Taizhou.zip/content"
SIZE = 1179596972
INDEX = "c6554e34c3e11ce4c2158e19db00d7cb7fb38ed159196da3f912aef10bb4b0bf"
ATTRIBUTION = "Karl Brugmannn · 10.5281/zenodo.21759387 · CC BY 4.0"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("redirect_refused")

def read_url(url, maximum, start=None):
    req = urllib.request.Request(url, headers={"User-Agent":"TaizhouVoiceLearning/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{start+maximum-1}")
    with urllib.request.build_opener(NoRedirect).open(req, timeout=25) as r:
        if start is not None and (r.status != 206 or r.headers.get("Content-Range") !=
                f"bytes {start}-{start+maximum-1}/{SIZE}"):
            raise ValueError("invalid_range")
        data = r.read(maximum+1)
        if len(data)>maximum or (start is not None and len(data)!=maximum):
            raise ValueError("length_mismatch")
        return data

def directory(cache):
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/"index.bin"
    if not target.exists():
        info=json.loads(read_url(RECORD,100000))
        if (info["metadata"]["license"]["id"]!="cc-by-4.0" or info["id"]!=21759387 or
                not any(f["key"]=="Taizhou.zip" and f["size"]==SIZE for f in info["files"])):
            raise ValueError("source_changed")
        data=read_url(URL,500000,SIZE-500000)
        if hashlib.sha256(data).hexdigest()!=INDEX:
            raise ValueError("index_changed")
        target.write_bytes(data)
        (cache/"source.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
    data=target.read_bytes()
    if hashlib.sha256(data).hexdigest()!=INDEX:
        raise ValueError("index_mismatch")
    with zipfile.ZipFile(io.BytesIO(data),metadata_encoding="utf-8") as archive:
        entries=[i for i in archive.infolist() if i.filename.startswith("Taizhou/") and
                 re.fullmatch(r"\d{5}[^/]+\.wav",i.filename.split("/")[-1])]
    return sorted(entries,key=lambda i:i.filename.split("/")[-1][:5])

def download(cache, entry):
    offset=entry.header_offset+SIZE-500000
    if not (0<=offset<SIZE and 0<entry.compress_size<1000000 and 0<entry.file_size<2000000):
        raise ValueError("invalid_size")
    chunk=read_url(URL,min(SIZE-offset,entry.compress_size+1024),offset)
    if chunk[:4]!=b"PK\x03\x04": raise ValueError("invalid_header")
    start=30+sum(struct.unpack_from("<HH",chunk,26))
    data=chunk[start:start+entry.compress_size]
    if entry.compress_type==8:
        data=zlib.decompressobj(-15).decompress(data,entry.file_size+1)
    if len(data)!=entry.file_size or zlib.crc32(data)!=entry.CRC or data[:4]!=b"RIFF":
        raise ValueError("bad_member")
    return data

def collect(cache,limit=12,offline=False):
    """Download bounded new items per run. Reuse previously checked WAVs."""
    if offline and not (cache/"index.bin").is_file():
        raise ValueError("no_local_index")
    entries=directory(cache)
    budget=0 if offline else max(0,min(608,limit))
    for item in entries:
        title=item.filename.rsplit("/",1)[-1][:-4]
        target=cache/(title[:5]+".wav")
        if not target.exists():
            if budget==0: continue
            budget-=1
            time.sleep(1.1)
            data=download(cache,item)
            tmp=target.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp,target)
        data=target.read_bytes()
        if len(data)!=item.file_size or zlib.crc32(data)!=item.CRC:
            raise ValueError("cache_corrupt")
        yield title,data

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--limit",type=int,default=12)
    args=p.parse_args()
    for i,(title,_) in enumerate(collect(args.cache,args.limit),1):
        if i==1 or i%10==0: print(i,title[:6],flush=True)
    print("verified",len(list(args.cache.glob("*.wav"))))
