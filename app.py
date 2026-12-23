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
from fastapi.responses import JSONResponse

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
            with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as f:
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
                            print("Taizhou model ready after warmup", flush=True)
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1)
            while state == "ready" and child.poll() is None:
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
    task = asyncio.create_task(supervise())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


app = FastAPI(lifespan=lifecycle, docs_url=None, redoc_url=None, openapi_url=None)


def authorized(request):
    header = request.headers.get("authorization", "")
    if not CONFIGURED:
        raise HTTPException(503, "pairing_not_configured")
    kind, _, token = header.partition(" ")
    digest = hashlib.sha256(token.encode()).hexdigest()
    if kind.lower() != "bearer" or not token or not hmac.compare_digest(TOKEN_HASH, digest):
        raise HTTPException(401, "invalid_phone_code")


@app.get("/")
@app.get("/health")
async def health():
    return JSONResponse({"service": "taizhou-voice", "model": MODEL, "state": state,
                         "ready": state == "ready" and CONFIGURED},
                        headers={"Cache-Control": "no-store"})


@app.get("/ready")
async def ready(request: Request):
    authorized(request)
    if state != "ready":
        raise HTTPException(503, state)
    return await health()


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
