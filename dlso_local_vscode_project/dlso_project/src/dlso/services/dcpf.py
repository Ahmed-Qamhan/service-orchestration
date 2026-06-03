from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("DCPF Service")


@app.post("/collect")
def collect(payload: dict = Body(...)) -> dict:
    return {"service": "DCPF", "accepted": True, "items": len(payload) if isinstance(payload, dict) else 1}
