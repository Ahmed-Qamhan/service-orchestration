from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("MSF Service")


@app.post("/execute")
def execute(payload: dict = Body(...)) -> dict:
    return {"service": "MSF", "executed": True, "payload": payload}
