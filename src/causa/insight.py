"""Living system insight: root-cause blame, critical path, hotspots, and run diffs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from causa.core import CausalGraph, CausalNode, Severity, Verdict

_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.WARN: 1,
    Severity.ERROR: 2,
    Severity.FATAL: 3,
}


@dataclass(frozen=True, slots=True)
class RunSummary:
    """High-level structural, performance, energy, and contract summary of a CausalGraph."""

    run_id: str
    total_nodes: int
    failed_nodes: int
    total_duration_ms: float
    total_verdicts: int
    failed_verdicts: int
    total_energy_joules: float
    max_gpu_temp_c: float | None
    kinds: dict[str, int]


@dataclass(frozen=True, slots=True)
class Divergence:
    """A structural or content-fingerprint divergence between two CausalGraphs."""

    index: int
    node_a: CausalNode | None
    node_b: CausalNode | None
    reason: str


@dataclass(frozen=True, slots=True)
class GraphDiff:
    """Comparison result between two CausalGraphs (e.g., deterministic replay verification)."""

    run_a: str
    run_b: str
    identical: bool
    first_divergence: Divergence | None
    divergences: list[Divergence]


class InsightEngine:
    """Queryable structural, causal, and contract insight over a CausalGraph."""

    def __init__(self, graph: CausalGraph) -> None:
        self.graph = graph

    def failures(self) -> list[CausalNode]:
        """Return all nodes that terminated with an error."""
        return [n for n in self.graph.nodes if n.failed]

    def violations(self, min_severity: Severity = Severity.INFO) -> list[Verdict]:
        """Return failed contract verdicts at or above `min_severity`."""
        threshold = _SEVERITY_ORDER[min_severity]
        return [
            v
            for v in self.graph.verdicts
            if not v.passed and _SEVERITY_ORDER[v.severity] >= threshold
        ]

    def root_cause(self, node_id: str) -> list[CausalNode]:
        """Return the causal ancestor chain leading to `node_id`."""
        return self.graph.blame(node_id)

    def critical_path(self) -> list[CausalNode]:
        """Compute the longest-duration causal chain in the DAG."""
        ordered = self.graph.topological_order()
        if not ordered:
            return []

        best_score: dict[str, float] = {}
        predecessor: dict[str, str | None] = {}
        node_map = {n.node_id: n for n in ordered}

        for node in ordered:
            best_parent_id: str | None = None
            best_parent_score = 0.0
            for pid in node.parents:
                if pid in best_score and best_score[pid] >= best_parent_score:
                    best_parent_score = best_score[pid]
                    best_parent_id = pid
            best_score[node.node_id] = best_parent_score + node.duration_ms
            predecessor[node.node_id] = best_parent_id

        end_id = max(best_score, key=lambda nid: best_score[nid])
        path: list[CausalNode] = []
        cursor: str | None = end_id
        while cursor is not None:
            path.append(node_map[cursor])
            cursor = predecessor[cursor]
        path.reverse()
        return path

    def resource_hotspots(self, top_k: int = 5) -> list[CausalNode]:
        """Return the top-k nodes ranked by duration, energy, or GPU temperature."""
        return sorted(
            self.graph.nodes,
            key=lambda n: (
                n.duration_ms,
                n.resources.energy_joules if n.resources and n.resources.energy_joules else 0.0,
                n.resources.gpu_temp_c if n.resources and n.resources.gpu_temp_c else 0.0,
            ),
            reverse=True,
        )[:top_k]

    def summary(self) -> RunSummary:
        """Compute a concise RunSummary for the graph."""
        nodes = self.graph.nodes
        verdicts = self.graph.verdicts
        kinds = Counter(n.kind.value for n in nodes)
        total_energy = sum(
            n.resources.energy_joules
            for n in nodes
            if n.resources is not None and n.resources.energy_joules is not None
        )
        temps = [
            n.resources.gpu_temp_c
            for n in nodes
            if n.resources is not None and n.resources.gpu_temp_c is not None
        ]
        return RunSummary(
            run_id=self.graph.run_id,
            total_nodes=len(nodes),
            failed_nodes=sum(1 for n in nodes if n.failed),
            total_duration_ms=sum(n.duration_ms for n in nodes),
            total_verdicts=len(verdicts),
            failed_verdicts=sum(1 for v in verdicts if not v.passed),
            total_energy_joules=total_energy,
            max_gpu_temp_c=max(temps) if temps else None,
            kinds=dict(kinds),
        )

    def compare(self, other: CausalGraph) -> GraphDiff:
        """Compare this graph against `other` in topological order to pinpoint divergence."""
        nodes_a = self.graph.topological_order()
        nodes_b = InsightEngine(other).graph.topological_order()
        divergences: list[Divergence] = []

        max_len = max(len(nodes_a), len(nodes_b))
        for idx in range(max_len):
            na = nodes_a[idx] if idx < len(nodes_a) else None
            nb = nodes_b[idx] if idx < len(nodes_b) else None
            if na is None:
                divergences.append(Divergence(idx, None, nb, "missing_in_a"))
                continue
            if nb is None:
                divergences.append(Divergence(idx, na, None, "missing_in_b"))
                continue
            if na.kind != nb.kind:
                divergences.append(Divergence(idx, na, nb, "kind_mismatch"))
            elif na.name != nb.name:
                divergences.append(Divergence(idx, na, nb, "name_mismatch"))
            elif na.inputs_fp != nb.inputs_fp:
                divergences.append(Divergence(idx, na, nb, "inputs_diverged"))
            elif na.outputs_fp != nb.outputs_fp:
                divergences.append(Divergence(idx, na, nb, "outputs_diverged"))
            elif na.error != nb.error:
                divergences.append(Divergence(idx, na, nb, "error_mismatch"))

        return GraphDiff(
            run_a=self.graph.run_id,
            run_b=other.run_id,
            identical=len(divergences) == 0,
            first_divergence=divergences[0] if divergences else None,
            divergences=divergences,
        )
