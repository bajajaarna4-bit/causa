# causa

**Causal provenance, executable contracts, and living system insight for AI systems.**

> **What makes `causa` unique?**
> Existing tools solve pieces of this in isolation: OpenTelemetry/LangSmith record flat timing spans without content-addressed data/RNG lineage; W&B/MLflow log scalar training metrics without causal blame; guardrails run out-of-band. **No single lightweight library unifies a content-addressed Causal DAG, inline executable contracts, and deterministic run-to-run causal diffing across AI agents, distributed training, and multimodal pipelines** with zero required runtime dependencies.

## Status

**Alpha (v0.1.0)** — Core Python engine, executable contracts, append-only JSONL streaming, causal diff/blame insight, domain adapters (`agent`, `training`, `multimodal`), and CLI (`causa inspect`, `causa diff`) are implemented and tested.

## Installation

```bash
pip install -e ".[dev]"
```

---

## Usage

### 1. AI Agents: Causal Tracing + Inline Contracts

Trace nested sync/async agent & tool calls automatically via `contextvars` and enforce contracts inline (`record`, `warn`, or `raise` as a circuit breaker):

```python
from causa import CausalGraph, ContractEngine, InsightEngine, LatencyBudget, trace
from causa.contracts import Invariant

engine = ContractEngine(
    contracts=[
        LatencyBudget(max_ms=250.0, applies_to="tool_call"),
        Invariant(
            name="non_empty_answer",
            predicate=lambda node, ctx: bool(ctx.get("output")),
            applies_to="agent_step",
        ),
    ],
    on_violation="record",  # or "raise" to halt immediately on violation
)

graph = CausalGraph(run_id="agent-run-001")

@trace(kind="tool_call", name="search_docs")
def search_docs(query: str) -> list[str]:
    return [f"doc:{query}"]

@trace(kind="agent_step", name="answer_user")
def answer_user(query: str) -> str:
    docs = search_docs(query)
    return f"Answer based on {docs[0]}"

with graph.activate(contract_engine=engine):
    answer_user("flash-attention")

insight = InsightEngine(graph)
print(insight.summary())
print("Violations:", insight.violations())
```

### 2. Deterministic Replay & Regression Diffing

Pinpoint the exact node where a candidate run diverged from a baseline (inputs, outputs, errors, or topology):

```python
from causa import InsightEngine

diff = InsightEngine(baseline_graph).compare(candidate_graph)
if not diff.identical:
    print("First divergence:", diff.first_divergence)
```

### 3. Distributed Training: Thermal, Energy & Collective Lineage

Capture per-rank RNG seeds, energy (Joules), and GPU temperature alongside training steps and collectives, and enforce thermal/energy ceilings:

```python
from causa import CausalGraph, ContractEngine, EnergyBudget, ResourceSnapshot, Severity
from causa.adapters import collective_op, training_step

engine = ContractEngine(
    [EnergyBudget(max_joules=50.0, max_temp_c=80.0, severity=Severity.ERROR)],
    on_violation="record",
)
graph = CausalGraph(run_id="train-step-1")

with graph.activate(contract_engine=engine):
    res = ResourceSnapshot(rank=0, rng_seed=42, energy_joules=62.0, gpu_temp_c=83.5)
    with training_step(1, rank=0, rng_seed=42, resources=res) as step:
        with collective_op("allreduce", rank=0, world_size=8) as coll:
            coll.set_output("synced")
        step.set_output("loss=0.41")
```

### 4. Multimodal Audio-Visual Sync Drift Guardrails

Track A/V presentation timestamp drift (`av_drift_ms`) and fail fast when synchronization drifts outside tolerance:

```python
from causa import CausalGraph, ContractEngine, DriftBound, NodeKind
from causa.adapters import av_sync_step

engine = ContractEngine(
    [DriftBound(metric_key="av_drift_ms", max_abs=20.0, applies_to=NodeKind.MEDIA_OP)],
    on_violation="raise",
)
graph = CausalGraph(run_id="av-pipeline")

with graph.activate(contract_engine=engine):
    with av_sync_step("sync_frame", audio_pts_ms=105.0, video_pts_ms=100.0) as s:
        s.set_output("frame_001")
```

### 5. Streaming JSONL Persistence & CLI CI Gates

Stream traces out-of-core with `JsonlSink` and inspect or diff runs from the command line:

```python
from causa import CausalGraph, JsonlSink

graph = CausalGraph(run_id="ci-run")
with graph.activate(sink=JsonlSink("traces/run.jsonl")):
    ...
```

```bash
# Summarize run and exit 1 if any node failed or contract was violated
causa inspect traces/run.jsonl --strict

# Compare two runs in CI; exits 0 if identical, 1 on first causal divergence
causa diff traces/baseline.jsonl traces/candidate.jsonl
```

---

## Architecture

- `causa.core`: `fingerprint`, `CausalNode`, `CausalGraph`, `ResourceSnapshot`, `NodeKind`, `Verdict`, `Severity`
- `causa.trace`: `@trace`, `span()`, `record()`, `active_graph()` (sync + async `contextvars`)
- `causa.contracts`: `Contract`, `ContractEngine`, `Invariant`, `LatencyBudget`, `EnergyBudget`, `DriftBound`
- `causa.insight`: `InsightEngine`, `GraphDiff`, `Divergence`, `RunSummary`
- `causa.storage`: Append-only `JsonlSink` and `load_jsonl`
- `causa.adapters`: Domain helpers for `agent`, `training`, and `multimodal` pipelines
- `causa.cli`: `causa inspect` and `causa diff`

## License

Apache-2.0 — see [LICENSE](LICENSE).
