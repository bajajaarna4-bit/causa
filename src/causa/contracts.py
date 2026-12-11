"""Executable contracts and runtime/offline verification engine."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from causa.core import CausalGraph, CausalNode, NodeKind, Severity, Verdict


class ContractViolationError(RuntimeError):
    """Raised when a contract fails under `on_violation='raise'`."""

    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        super().__init__(f"[{verdict.severity.value}] {verdict.contract_name}: {verdict.message}")


@runtime_checkable
class Contract(Protocol):
    """Protocol for executable contracts evaluated on CausalNodes."""

    name: str
    severity: Severity

    def applies(self, node: CausalNode) -> bool:
        """Return True if this contract should be evaluated for `node`."""
        ...

    def evaluate(self, node: CausalNode, context: Mapping[str, Any]) -> Verdict:
        """Evaluate the contract against `node` and optional runtime `context`."""
        ...


def _matches_kind(
    node: CausalNode, applies_to: NodeKind | str | Sequence[NodeKind | str] | None
) -> bool:
    if applies_to is None:
        return True
    if isinstance(applies_to, (NodeKind, str)):
        return node.kind == NodeKind.coerce(applies_to)
    return any(node.kind == NodeKind.coerce(k) for k in applies_to)


@dataclass(frozen=True, slots=True)
class Invariant:
    """Custom predicate contract evaluated on matching nodes."""

    name: str
    predicate: Callable[[CausalNode, Mapping[str, Any]], bool]
    applies_to: NodeKind | str | Sequence[NodeKind | str] | None = None
    severity: Severity = Severity.ERROR
    message: str = "Invariant violated"

    def applies(self, node: CausalNode) -> bool:
        return _matches_kind(node, self.applies_to)

    def evaluate(self, node: CausalNode, context: Mapping[str, Any]) -> Verdict:
        try:
            ok = bool(self.predicate(node, context))
        except Exception as exc:
            return Verdict(
                contract_name=self.name,
                passed=False,
                severity=self.severity,
                node_id=node.node_id,
                message=f"Predicate raised {type(exc).__name__}: {exc}",
            )
        return Verdict(
            contract_name=self.name,
            passed=ok,
            severity=self.severity,
            node_id=node.node_id,
            message="" if ok else self.message,
        )


@dataclass(frozen=True, slots=True)
class LatencyBudget:
    """Enforces an upper bound on node wall-clock execution duration (ms)."""

    max_ms: float
    applies_to: NodeKind | str | Sequence[NodeKind | str] | None = None
    name: str = "latency_budget"
    severity: Severity = Severity.WARN

    def applies(self, node: CausalNode) -> bool:
        return _matches_kind(node, self.applies_to)

    def evaluate(self, node: CausalNode, context: Mapping[str, Any]) -> Verdict:
        dur = node.duration_ms
        ok = dur <= self.max_ms
        return Verdict(
            contract_name=self.name,
            passed=ok,
            severity=self.severity,
            node_id=node.node_id,
            message="" if ok else f"Duration {dur:.2f}ms exceeded budget {self.max_ms:.2f}ms",
            evidence={"duration_ms": dur, "max_ms": self.max_ms},
        )


@dataclass(frozen=True, slots=True)
class EnergyBudget:
    """Enforces energy (Joules) and thermal (Celsius) ceilings from ResourceSnapshot."""

    max_joules: float | None = None
    max_temp_c: float | None = None
    applies_to: NodeKind | str | Sequence[NodeKind | str] | None = None
    name: str = "energy_budget"
    severity: Severity = Severity.WARN

    def applies(self, node: CausalNode) -> bool:
        return node.resources is not None and _matches_kind(node, self.applies_to)

    def evaluate(self, node: CausalNode, context: Mapping[str, Any]) -> Verdict:
        res = node.resources
        if res is None:
            return Verdict(
                contract_name=self.name,
                passed=True,
                severity=self.severity,
                node_id=node.node_id,
            )

        reasons: list[str] = []
        evidence: dict[str, Any] = {}
        if self.max_joules is not None and res.energy_joules is not None:
            evidence["energy_joules"] = res.energy_joules
            evidence["max_joules"] = self.max_joules
            if res.energy_joules > self.max_joules:
                reasons.append(f"energy {res.energy_joules:.2f}J > {self.max_joules:.2f}J")
        if self.max_temp_c is not None and res.gpu_temp_c is not None:
            evidence["gpu_temp_c"] = res.gpu_temp_c
            evidence["max_temp_c"] = self.max_temp_c
            if res.gpu_temp_c > self.max_temp_c:
                reasons.append(f"gpu_temp {res.gpu_temp_c:.1f}C > {self.max_temp_c:.1f}C")

        ok = not reasons
        return Verdict(
            contract_name=self.name,
            passed=ok,
            severity=self.severity,
            node_id=node.node_id,
            message="; ".join(reasons),
            evidence=evidence,
        )


@dataclass(frozen=True, slots=True)
class DriftBound:
    """Enforces an absolute bound on a numeric metadata metric (e.g. A/V sync or grad drift)."""

    metric_key: str
    max_abs: float
    applies_to: NodeKind | str | Sequence[NodeKind | str] | None = None
    name: str = "drift_bound"
    severity: Severity = Severity.ERROR

    def applies(self, node: CausalNode) -> bool:
        return self.metric_key in node.metadata and _matches_kind(node, self.applies_to)

    def evaluate(self, node: CausalNode, context: Mapping[str, Any]) -> Verdict:
        raw = node.metadata.get(self.metric_key)
        if not isinstance(raw, (int, float)):
            return Verdict(
                contract_name=self.name,
                passed=False,
                severity=self.severity,
                node_id=node.node_id,
                message=f"Metric '{self.metric_key}' is not numeric: {raw!r}",
            )
        val = abs(float(raw))
        ok = val <= self.max_abs
        return Verdict(
            contract_name=self.name,
            passed=ok,
            severity=self.severity,
            node_id=node.node_id,
            message="" if ok else f"|{self.metric_key}|={val:.3f} exceeded {self.max_abs:.3f}",
            evidence={self.metric_key: raw, "max_abs": self.max_abs},
        )


class ContractEngine:
    """Evaluates a collection of Contracts inline during tracing or offline over a graph."""

    def __init__(
        self,
        contracts: Sequence[Contract] = (),
        *,
        on_violation: Literal["record", "warn", "raise"] = "record",
    ) -> None:
        self.contracts: list[Contract] = list(contracts)
        self.on_violation = on_violation

    def register(self, contract: Contract) -> None:
        """Add a contract to the engine."""
        self.contracts.append(contract)

    def evaluate_node(
        self,
        node: CausalNode,
        context: Mapping[str, Any] | None = None,
    ) -> list[Verdict]:
        """Evaluate all applicable contracts against a single CausalNode."""
        ctx = context or {}
        verdicts: list[Verdict] = []
        for contract in self.contracts:
            if not contract.applies(node):
                continue
            verdict = contract.evaluate(node, ctx)
            verdicts.append(verdict)
            if not verdict.passed:
                self._handle_violation(verdict)
        return verdicts

    def evaluate_graph(self, graph: CausalGraph) -> list[Verdict]:
        """Offline verification pass over all nodes in a CausalGraph."""
        all_verdicts: list[Verdict] = []
        for node in graph.topological_order():
            for verdict in self.evaluate_node(node):
                graph.add_verdict(verdict)
                all_verdicts.append(verdict)
        return all_verdicts

    def _handle_violation(self, verdict: Verdict) -> None:
        if self.on_violation == "raise":
            raise ContractViolationError(verdict)
        if self.on_violation == "warn":
            warnings.warn(
                f"[{verdict.severity.value}] {verdict.contract_name}: {verdict.message}",
                RuntimeWarning,
                stacklevel=3,
            )
