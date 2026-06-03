from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("DPF Service")


@app.post("/predict")
def predict(payload: dict = Body(...)) -> dict:
    return {"service": "DPF", "status": "ok", "received": list(payload.keys())}
