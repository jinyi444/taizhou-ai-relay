"""Only the offline evaluation tool holds a private key. Service verifies detached proofs."""
import base64
import hashlib
import re
from pathlib import Path
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.exceptions import InvalidSignature

TOKENS="7c74b54485b599842bf7a70c1c59d020f7dfb02a49036c211b4baf74d2c84fa9"
MAX=256*1024*1024
BASE="wenetspeech-wu"
def digest(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def payload(version,size,sha):
    if not isinstance(version,str) or not re.fullmatch("[1-9][0-9]{0,8}",version):
        raise ValueError("invalid_version")
    if type(size)!=int or not 1048576<=size<=MAX or not re.fullmatch("[a-f0-9]{64}",sha):
        raise ValueError("invalid_file")
    return f"TZ-WU-1\n{version}\n{size}\n{sha}\n{TOKENS}\n".encode("ascii")

def verify(row,proof):
    if row["base_model"]!=BASE or not isinstance(proof,dict) or proof.get("passed") is not True:
        return False
    try:
        pub=serialization.load_der_public_key(base64.b64decode(Path(__file__).with_name("model-public.b64").read_bytes()))
        msg=payload(row["version"],row["bytes"],row["sha256"])
        pub.verify(base64.b64decode(proof["signature"],validate=True),msg,padding.PKCS1v15(),hashes.SHA256())
        file=Path(row["path"])
        return file.stat().st_size==row["bytes"] and digest(file)==row["sha256"]
    except (InvalidSignature,ValueError,TypeError,KeyError,OSError):
        return False
