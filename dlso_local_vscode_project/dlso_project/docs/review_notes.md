# Reviewer Notes

## Scope

This is a local software implementation of the DLSO chapter, suitable for VS Code execution and code review.

## What is already validated in the repository

- dataset generation works for both the smoke config and the 1000+ request config
- offline MILP label generation runs successfully on the included 1057-request scenario
- LSTM training runs successfully on the included 1057-request scenario
- evaluation runs successfully and exports DLSO, Greedy, and Random comparison tables
- local real-time replay runs successfully and exports interval and per-tuple outputs

## What is synthetic versus real

- `data/vscode_1000/` is synthetic and reviewer-safe
- the code is ready for a real dataset that follows `docs/data_contract.md`
- no claim is made here that the included data are real network traces
