from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import Body, HTTPException

from dlso.config import load_config
from dlso.core.candidates import build_candidates
from dlso.core.feasibility import RuntimeState
from dlso.core.orchestrator import OnlineOrchestrator
from dlso.data.loader import load_scenario
from dlso.data.preparation import build_training_artifacts
from dlso.ml.predict import load_model
from dlso.services.common import build_app

app = build_app("OE Service")
_STATE: dict = {}


@app.post("/load")
def load_runtime(payload: dict = Body(...)) -> dict:
    config = load_config(payload["config"])
    data = load_scenario(payload["data_dir"])
    assignments = pd.read_csv(Path(payload["labels_dir"]) / "assignments.csv")
    artifacts = build_training_artifacts(config, data.nodes, data.models, data.links, data.requests, assignments)
    model, _ = load_model(Path(payload["model_dir"]) / "model.pt")
    orchestrator = OnlineOrchestrator(model=model, functionalities=config.functionalities, node_ids=artifacts.node_ids)
    _STATE["config"] = config
    _STATE["data"] = data
    _STATE["artifacts"] = artifacts
    _STATE["orchestrator"] = orchestrator
    _STATE["runtime"] = RuntimeState(nodes=data.nodes, candidates=build_candidates(data.nodes, data.models), links=data.links)
    return {"status": "loaded"}


@app.post("/orchestrate")
def orchestrate(payload: dict = Body(...)) -> dict:
    if not _STATE:
        raise HTTPException(status_code=400, detail="Runtime not loaded. Call /load first.")
    interval = int(payload["interval"])
    data = _STATE["data"]
    config = _STATE["config"]
    interval_requests = data.requests.loc[data.requests["interval"] == interval].copy().reset_index(drop=True)
    history = _STATE["artifacts"].history_vectors[max(0, interval - config.sequence_length + 1) : interval + 1]
    result = _STATE["orchestrator"].orchestrate(history, interval_requests, _STATE["runtime"])
    _STATE["runtime"].finalize_interval(release_unused_instances=config.raw["runtime"]["release_unused_instances"])
    return {
        "interval": interval,
        "accepted_requests": result.accepted_requests,
        "assignments": result.assignments.to_dict(orient="records"),
    }
