import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from engine import MAX_BYTES, analyze, session


@asynccontextmanager
async def lifespan(app):
    await run_in_threadpool(session)
    app.state.capacity = asyncio.Semaphore(4)
    yield


app = FastAPI(title="TravelVision AI", lifespan=lifespan)
origins = os.getenv("WEB_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"],
                   allow_headers=["Content-Type"])


@app.get("/health")
def health():
    return {"status": "ready"}


@app.post("/v1/analyze")
async def predict(request: Request):
    if request.headers.get("content-type") not in {"image/jpeg", "image/webp", "image/png"}:
        raise HTTPException(415, "Send a JPEG, PNG or WebP image body")
    if app.state.capacity.locked():
        raise HTTPException(429, "Busy, please retry")
    async with app.state.capacity:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Max 2 MiB")
            data.extend(chunk)
        try:
            return await run_in_threadpool(analyze, bytes(data))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
