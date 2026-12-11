# Changelog

## 0.1.0
- Initial public release of `causa`:
  - Content-addressed `CausalGraph`, `CausalNode`, `ResourceSnapshot`, and `fingerprint()`.
  - Sync/async `contextvars` tracing (`@trace`, `span`, `record`).
  - Executable contracts (`ContractEngine`, `Invariant`, `LatencyBudget`, `EnergyBudget`, `DriftBound`).
  - `InsightEngine` (`failures`, `violations`, `root_cause`, `critical_path`, `resource_hotspots`, `summary`, `compare`).
  - Append-only JSONL persistence (`JsonlSink`, `load_jsonl`).
  - Domain adapters (`agent`, `training`, `multimodal`) and CLI (`causa inspect`, `causa diff`).
