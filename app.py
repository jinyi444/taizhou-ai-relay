import os
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Taizhou AI Relay")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


def require_relay_token(authorization: str | None) -> None:
    expected = os.environ.get("RELAY_TOKEN", "").strip()
    if not expected:
        raise HTTPException(503, "RELAY_TOKEN is not configured")
    actual = (authorization or "").removeprefix("Bearer ").strip()
    if actual != expected:
        raise HTTPException(401, "invalid relay token")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "taizhou-ai-relay"}


@app.post("/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(default=None)) -> Any:
    require_relay_token(authorization)
    upstream = os.environ.get("UPSTREAM_BASE_URL", "").strip().rstrip("/")
    upstream_key = os.environ.get("UPSTREAM_API_KEY", "").strip()
    if not upstream or not upstream_key:
        raise HTTPException(503, "upstream model is not configured")
    payload = await request.json()
    target = upstream if upstream.endswith("/chat/completions") else upstream + "/chat/completions"
    headers = {"Authorization": f"Bearer {upstream_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(target, json=payload, headers=headers)
    return response.json()
