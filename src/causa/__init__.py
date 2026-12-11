"""causa: Causal provenance, executable contracts, and living system insight."""

from causa.contracts import (
    Contract,
    ContractEngine,
    ContractViolationError,
    DriftBound,
    EnergyBudget,
    Invariant,
    LatencyBudget,
)
from causa.core import (
    CausalGraph,
    CausalNode,
    NodeKind,
    ResourceSnapshot,
    Severity,
    Verdict,
    fingerprint,
)
from causa.insight import Divergence, GraphDiff, InsightEngine, RunSummary
from causa.storage import JsonlSink, load_jsonl
from causa.trace import active_graph, current_parent_id, record, span, trace

__all__ = [
    "CausalGraph",
    "CausalNode",
    "Contract",
    "ContractEngine",
    "ContractViolationError",
    "Divergence",
    "DriftBound",
    "EnergyBudget",
    "GraphDiff",
    "InsightEngine",
    "Invariant",
    "JsonlSink",
    "LatencyBudget",
    "NodeKind",
    "ResourceSnapshot",
    "RunSummary",
    "Severity",
    "Verdict",
    "active_graph",
    "current_parent_id",
    "fingerprint",
    "load_jsonl",
    "record",
    "span",
    "trace",
]

__version__ = "0.1.0"
