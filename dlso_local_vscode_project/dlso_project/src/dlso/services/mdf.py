from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("MDF Service")


@app.post("/deploy")
def deploy(payload: dict = Body(...)) -> dict:
    return {"service": "MDF", "status": "planned", "payload": payload}
