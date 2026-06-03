from __future__ import annotations

from fastapi import FastAPI


def build_app(title: str) -> FastAPI:
    return FastAPI(title=title, version="0.1.0")
