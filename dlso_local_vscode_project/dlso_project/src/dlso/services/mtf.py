from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("MTF Service")


@app.post("/train")
def train(payload: dict = Body(...)) -> dict:
    return {"service": "MTF", "status": "queued", "payload_keys": list(payload.keys())}
