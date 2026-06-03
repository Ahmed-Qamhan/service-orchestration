from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("STF Service")


@app.post("/track")
def track(payload: dict = Body(...)) -> dict:
    return {"service": "STF", "tracked": True, "payload": payload}
