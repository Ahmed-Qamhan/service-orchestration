from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("MVF Service")


@app.post("/validate")
def validate(payload: dict = Body(...)) -> dict:
    return {"service": "MVF", "status": "validated", "checks": list(payload.keys())}
