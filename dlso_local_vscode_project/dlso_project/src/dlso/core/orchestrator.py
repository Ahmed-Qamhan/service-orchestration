from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from dlso.core.feasibility import RuntimeState, build_interval_feasibility_mask, commit_assignment, rollback_request
from dlso.data.features import build_tuple_features, state_vector_from_history


@dataclass(slots=True)
class OrchestrationResult:
    assignments: pd.DataFrame
    accepted_requests: list[str]


class OnlineOrchestrator:
    def __init__(self, model: torch.nn.Module, functionalities: list[str], node_ids: list[str], device: str = "cpu") -> None:
        torch.set_num_threads(1)
        self.model = model.to(device)
        self.functionalities = functionalities
        self.node_ids = node_ids
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def orchestrate(
        self,
        history_vectors: list[np.ndarray],
        interval_requests: pd.DataFrame,
        state: RuntimeState,
    ) -> OrchestrationResult:
        if interval_requests.empty:
            return OrchestrationResult(pd.DataFrame(columns=["tuple_id", "candidate_id"]), [])
        state_seq = state_vector_from_history(history_vectors)
        tuple_features = build_tuple_features(interval_requests, self.functionalities, self.node_ids)
        state_tensor = torch.tensor(state_seq[None, :, :], dtype=torch.float32, device=self.device)
        tuple_tensor = torch.tensor(tuple_features[None, :, :], dtype=torch.float32, device=self.device)
        tuple_mask = torch.tensor(np.ones((1, tuple_features.shape[0]), dtype=np.float32), device=self.device)
        logits = self.model(state_tensor, tuple_tensor, tuple_mask).cpu().numpy()[0]

        rows: list[dict] = []
        accepted: list[str] = []
        tuple_idx_map = {tuple_id: idx for idx, tuple_id in enumerate(interval_requests["tuple_id"].tolist())}

        for request_id, req_df in interval_requests.groupby("request_id", sort=False):
            checkpoint = state.clone()
            request_rows: list[dict] = []
            feasible_request = True
            for _, tuple_row in req_df.sort_values("order_index").iterrows():
                idx = tuple_idx_map[str(tuple_row["tuple_id"])]
                mask = build_interval_feasibility_mask(pd.DataFrame([tuple_row]), state.candidates, state, state.candidates.shape[0] + 1)[0]
                masked_logits = logits[idx].copy()
                masked_logits[mask <= 0] = -1e9
                if np.all(mask[1:] <= 0):
                    feasible_request = False
                    break
                class_id = int(np.argmax(masked_logits))
                if class_id <= 0:
                    feasible_request = False
                    break
                candidate = state.get_candidate(class_id - 1)
                result = commit_assignment(tuple_row, candidate, state)
                if not result.feasible:
                    feasible_request = False
                    break
                request_rows.append({"tuple_id": tuple_row["tuple_id"], "candidate_id": class_id})
            if not feasible_request:
                rollback_request(checkpoint, state)
                for _, tuple_row in req_df.iterrows():
                    rows.append({"tuple_id": tuple_row["tuple_id"], "candidate_id": 0})
                continue
            accepted.append(str(request_id))
            rows.extend(request_rows)
        return OrchestrationResult(pd.DataFrame(rows), accepted)
