from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("RCF Service")


@app.post("/requests")
def receive_requests(payload: dict = Body(...)) -> dict:
    requests = payload.get("requests", [])
    return {"service": "RCF", "count": len(requests)}
