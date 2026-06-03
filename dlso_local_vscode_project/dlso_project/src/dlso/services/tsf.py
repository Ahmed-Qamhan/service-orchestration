from __future__ import annotations

from fastapi import Body

from dlso.services.common import build_app

app = build_app("TSF Service")


@app.post("/select-template")
def select_template(payload: dict = Body(...)) -> dict:
    service_type = payload.get("service_type", "generic")
    return {"service": "TSF", "template_id": f"template-{service_type}"}
