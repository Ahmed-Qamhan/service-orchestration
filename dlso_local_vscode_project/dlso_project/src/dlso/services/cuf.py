from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("CUF Service")


@app.post("/update")
def update(payload: dict = Body(...)) -> dict:
    return {"service": "CUF", "status": "update_triggered", "payload": payload}
