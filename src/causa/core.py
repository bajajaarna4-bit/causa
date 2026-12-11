"""Core data model for `causa`: fingerprinting, causal nodes, verdicts, and graphs."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from causa.contracts import ContractEngine
    from causa.storage import JsonlSink
    from causa.trace import _GraphActivation


class NodeKind(str, Enum):
    """Canonical execution node categories across AI agents, training, and multimodal systems."""

    AGENT_STEP = "agent_step"
    TOOL_CALL = "tool_call"
    MODEL_INFER = "model_infer"
    TRAINING_STEP = "training_step"
    COLLECTIVE = "collective"
    CHECKPOINT = "checkpoint"
    MEDIA_OP = "media_op"
    CUSTOM = "custom"

    @classmethod
    def coerce(cls, value: NodeKind | str) -> NodeKind:
        """Convert a string or NodeKind into a NodeKind, falling back to CUSTOM."""
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError:
            return cls.CUSTOM


class Severity(str, Enum):
    """Severity levels for executable contract verdicts."""

    INFO = "info"
    WARN = "warn"
    ERROR = "error"
    FATAL = "fatal"


@dataclass(frozen=True, slots=True)
class Verdict:
    """Result of evaluating an executable contract against a causal node or graph."""

    contract_name: str
    passed: bool
    severity: Severity
    node_id: str | None = None
    message: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict to a JSON-compatible dictionary."""
        return {
            "contract_name": self.contract_name,
            "passed": self.passed,
            "severity": self.severity.value,
            "node_id": self.node_id,
            "message": self.message,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Verdict:
        """Deserialize a verdict from a dictionary."""
        return cls(
            contract_name=str(data["contract_name"]),
            passed=bool(data["passed"]),
            severity=Severity(data["severity"]),
            node_id=data.get("node_id"),
            message=str(data.get("message", "")),
            evidence=dict(data.get("evidence", {})),
        )


def _normalize_for_hash(value: Any) -> Any:
    """Convert arbitrary Python values into a deterministic JSON-serializable structure."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "__causa_fingerprint__") and callable(value.__causa_fingerprint__):
        return value.__causa_fingerprint__()
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        digest = hashlib.sha256(raw).hexdigest()
        return {"__bytes_sha256__": digest, "len": len(raw)}
    if isinstance(value, Enum):
        return {"__enum__": type(value).__qualname__, "value": _normalize_for_hash(value.value)}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__dataclass__": type(value).__qualname__,
            "fields": _normalize_for_hash(asdict(value)),
        }
    if isinstance(value, Mapping):
        return {
            str(k): _normalize_for_hash(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(v) for v in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_normalize_for_hash(v) for v in value]
        return sorted(normalized, key=lambda x: json.dumps(x, sort_keys=True))
    # Duck-type array/tensor-like objects (NumPy, PyTorch, JAX) without importing them
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        meta: dict[str, Any] = {
            "__tensor__": type(value).__qualname__,
            "shape": tuple(int(d) for d in value.shape),
            "dtype": str(value.dtype),
        }
        if hasattr(value, "device"):
            meta["device"] = str(value.device)
        if hasattr(value, "tobytes") and callable(value.tobytes):
            raw_bytes = value.tobytes()
            meta["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        elif hasattr(value, "detach") and hasattr(value, "cpu"):
            try:
                arr = value.detach().cpu().numpy()
                meta["sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
            except Exception:
                pass
        return meta
    return {"__repr__": type(value).__qualname__, "value": repr(value)}


def fingerprint(value: Any) -> str:
    """Compute a deterministic content-addressed SHA-256 fingerprint for any Python value."""
    normalized = _normalize_for_hash(value)
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Optional hardware, energy, thermal, and RNG state captured alongside a node."""

    gpu_temp_c: float | None = None
    power_watts: float | None = None
    energy_joules: float | None = None
    memory_mb: float | None = None
    rank: int | None = None
    rng_seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot to a JSON-compatible dictionary."""
        data: dict[str, Any] = {}
        for key in ("gpu_temp_c", "power_watts", "energy_joules", "memory_mb", "rank", "rng_seed"):
            val = getattr(self, key)
            if val is not None:
                data[key] = val
        if self.extra:
            data["extra"] = dict(self.extra)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResourceSnapshot:
        """Deserialize a ResourceSnapshot from a dictionary."""
        return cls(
            gpu_temp_c=data.get("gpu_temp_c"),
            power_watts=data.get("power_watts"),
            energy_joules=data.get("energy_joules"),
            memory_mb=data.get("memory_mb"),
            rank=data.get("rank"),
            rng_seed=data.get("rng_seed"),
            extra=dict(data.get("extra", {})),
        )


@dataclass(frozen=True, slots=True)
class CausalNode:
    """Immutable execution record in a content-addressed CausalGraph."""

    node_id: str
    kind: NodeKind
    name: str
    parents: tuple[str, ...] = ()
    inputs_fp: str = ""
    outputs_fp: str = ""
    started_at_ns: int = 0
    ended_at_ns: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    resources: ResourceSnapshot | None = None
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        """Wall-clock execution duration in milliseconds."""
        if self.ended_at_ns <= self.started_at_ns:
            return 0.0
        return (self.ended_at_ns - self.started_at_ns) / 1_000_000.0

    @property
    def failed(self) -> bool:
        """Whether this node terminated with an error."""
        return self.error is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize node to a JSON-compatible dictionary."""
        return {
            "node_id": self.node_id,
            "kind": self.kind.value,
            "name": self.name,
            "parents": list(self.parents),
            "inputs_fp": self.inputs_fp,
            "outputs_fp": self.outputs_fp,
            "started_at_ns": self.started_at_ns,
            "ended_at_ns": self.ended_at_ns,
            "metadata": dict(self.metadata),
            "resources": self.resources.to_dict() if self.resources is not None else None,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CausalNode:
        """Deserialize a CausalNode from a dictionary."""
        res_raw = data.get("resources")
        return cls(
            node_id=str(data["node_id"]),
            kind=NodeKind.coerce(str(data["kind"])),
            name=str(data["name"]),
            parents=tuple(str(p) for p in data.get("parents", ())),
            inputs_fp=str(data.get("inputs_fp", "")),
            outputs_fp=str(data.get("outputs_fp", "")),
            started_at_ns=int(data.get("started_at_ns", 0)),
            ended_at_ns=int(data.get("ended_at_ns", 0)),
            metadata=dict(data.get("metadata", {})),
            resources=ResourceSnapshot.from_dict(res_raw) if res_raw is not None else None,
            error=data.get("error"),
        )


def new_node_id() -> str:
    """Generate a compact unique node identifier."""
    return uuid.uuid4().hex[:16]


class CausalGraph:
    """Content-addressed directed acyclic graph of execution nodes and contract verdicts."""

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id: str = run_id or uuid.uuid4().hex[:12]
        self._nodes: dict[str, CausalNode] = {}
        self._children: dict[str, list[str]] = {}
        self._verdicts: list[Verdict] = []

    def add_node(self, node: CausalNode) -> CausalNode:
        """Insert an immutable CausalNode into the graph and index its parent edges."""
        if node.node_id in self._nodes:
            raise ValueError(f"Duplicate node_id: {node.node_id}")
        self._nodes[node.node_id] = node
        self._children.setdefault(node.node_id, [])
        for parent_id in node.parents:
            self._children.setdefault(parent_id, []).append(node.node_id)
        return node

    def add_verdict(self, verdict: Verdict) -> Verdict:
        """Attach a contract evaluation verdict to the graph."""
        self._verdicts.append(verdict)
        return verdict

    def get_node(self, node_id: str) -> CausalNode:
        """Retrieve a node by ID, raising KeyError if absent."""
        return self._nodes[node_id]

    @property
    def nodes(self) -> list[CausalNode]:
        """All nodes in insertion order."""
        return list(self._nodes.values())

    @property
    def verdicts(self) -> list[Verdict]:
        """All recorded contract verdicts."""
        return list(self._verdicts)

    def verdicts_for(self, node_id: str) -> list[Verdict]:
        """Return all verdicts associated with a specific node."""
        return [v for v in self._verdicts if v.node_id == node_id]

    def children_of(self, node_id: str) -> list[CausalNode]:
        """Return direct child nodes of `node_id`."""
        return [
            self._nodes[cid] for cid in self._children.get(node_id, ()) if cid in self._nodes
        ]

    def roots(self) -> list[CausalNode]:
        """Return nodes with no recorded parents in this graph."""
        return [n for n in self._nodes.values() if not any(p in self._nodes for p in n.parents)]

    def leaves(self) -> list[CausalNode]:
        """Return nodes with no recorded children in this graph."""
        return [n for n in self._nodes.values() if not self.children_of(n.node_id)]

    def ancestors(self, node_id: str) -> list[CausalNode]:
        """Return all causal ancestors of `node_id` ordered from earliest to nearest."""
        if node_id not in self._nodes:
            raise KeyError(node_id)
        visited: set[str] = set()
        queue: deque[str] = deque(self._nodes[node_id].parents)
        collected: list[CausalNode] = []
        while queue:
            pid = queue.popleft()
            if pid in visited or pid not in self._nodes:
                continue
            visited.add(pid)
            parent_node = self._nodes[pid]
            collected.append(parent_node)
            queue.extend(parent_node.parents)
        collected.sort(key=lambda n: n.started_at_ns)
        return collected

    def descendants(self, node_id: str) -> list[CausalNode]:
        """Return all causal descendants of `node_id`."""
        if node_id not in self._nodes:
            raise KeyError(node_id)
        visited: set[str] = set()
        queue: deque[str] = deque(self._children.get(node_id, ()))
        collected: list[CausalNode] = []
        while queue:
            cid = queue.popleft()
            if cid in visited or cid not in self._nodes:
                continue
            visited.add(cid)
            child_node = self._nodes[cid]
            collected.append(child_node)
            queue.extend(self._children.get(cid, ()))
        return collected

    def topological_order(self) -> list[CausalNode]:
        """Return nodes in topological order (parents before children)."""
        in_degree: dict[str, int] = {
            nid: sum(1 for p in node.parents if p in self._nodes)
            for nid, node in self._nodes.items()
        }
        queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        ordered: list[CausalNode] = []
        while queue:
            nid = queue.popleft()
            ordered.append(self._nodes[nid])
            for cid in self._children.get(nid, ()):
                if cid in in_degree:
                    in_degree[cid] -= 1
                    if in_degree[cid] == 0:
                        queue.append(cid)
        return ordered

    def blame(self, node_id: str) -> list[CausalNode]:
        """Return the causal chain from root ancestors to `node_id` for root-cause analysis."""
        chain = self.ancestors(node_id)
        chain.append(self.get_node(node_id))
        return chain

    def activate(
        self,
        contract_engine: ContractEngine | None = None,
        sink: JsonlSink | None = None,
    ) -> _GraphActivation:
        """Activate this graph as the ambient tracing target for sync/async contexts."""
        from causa.trace import _GraphActivation

        return _GraphActivation(self, contract_engine=contract_engine, sink=sink)

    def __len__(self) -> int:
        return len(self._nodes)
