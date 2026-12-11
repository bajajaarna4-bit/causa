"""Tests for executable contracts, InsightEngine, and domain adapters."""

import pytest

from causa import (
    CausalGraph,
    ContractEngine,
    ContractViolationError,
    DriftBound,
    EnergyBudget,
    InsightEngine,
    Invariant,
    LatencyBudget,
    NodeKind,
    ResourceSnapshot,
    Severity,
    record,
)
from causa.adapters import agent_step, av_sync_step, collective_op, tool_call, training_step


def test_contracts_inline_and_raise() -> None:
    engine = ContractEngine(
        contracts=[
            EnergyBudget(max_joules=50.0, max_temp_c=80.0, severity=Severity.ERROR),
            DriftBound(metric_key="av_drift_ms", max_abs=20.0, applies_to=NodeKind.MEDIA_OP),
        ],
        on_violation="record",
    )
    graph = CausalGraph(run_id="contracts-run")

    with graph.activate(contract_engine=engine):
        record(
            "hot_step",
            kind=NodeKind.TRAINING_STEP,
            resources=ResourceSnapshot(energy_joules=65.0, gpu_temp_c=84.0),
        )
        with av_sync_step("sync_frame", audio_pts_ms=135.0, video_pts_ms=100.0) as s:
            s.set_output("frame_42")

    insight = InsightEngine(graph)
    violations = insight.violations(min_severity=Severity.ERROR)
    assert len(violations) == 2
    assert {v.contract_name for v in violations} == {"energy_budget", "drift_bound"}

    strict_engine = ContractEngine(
        contracts=[
            Invariant(
                name="must_be_positive",
                predicate=lambda _n, ctx: int(ctx.get("output", 0)) > 0,
                severity=Severity.FATAL,
            )
        ],
        on_violation="raise",
    )
    strict_graph = CausalGraph(run_id="strict-run")
    with (
        strict_graph.activate(contract_engine=strict_engine),
        pytest.raises(ContractViolationError),
    ):
        record("bad_step", output=-5)


def test_insight_summary_critical_path_and_diff() -> None:
    def run_once(run_id: str, tool_result: str) -> CausalGraph:
        g = CausalGraph(run_id=run_id)
        with g.activate():
            with agent_step("plan", prompt="hi") as a:
                with tool_call("search", arguments="q") as t:
                    t.set_output(tool_result)
                a.set_output(f"done:{tool_result}")
            with training_step(1, rank=0, rng_seed=7) as ts:
                with collective_op("allreduce", rank=0, world_size=8) as c:
                    c.set_output("ok")
                ts.set_output("loss=0.42")
        return g

    g_a = run_once("run-a", "doc_1")
    g_b = run_once("run-b", "doc_1")
    g_c = run_once("run-c", "doc_2_drifted")

    insight_a = InsightEngine(g_a)
    summary = insight_a.summary()
    assert summary.total_nodes == 4
    assert summary.failed_nodes == 0
    assert len(insight_a.critical_path()) == 2

    assert insight_a.compare(g_b).identical is True
    diff = insight_a.compare(g_c)
    assert diff.identical is False
    assert diff.first_divergence is not None
    assert diff.first_divergence.node_a is not None
    assert diff.first_divergence.node_a.name == "plan"
    assert diff.first_divergence.reason == "outputs_diverged"


def test_offline_contract_evaluation() -> None:
    g = CausalGraph(run_id="offline")
    with g.activate():
        record("slow", kind=NodeKind.TOOL_CALL, duration_ms=500.0)

    engine = ContractEngine([LatencyBudget(max_ms=100.0, applies_to=NodeKind.TOOL_CALL)])
    verdicts = engine.evaluate_graph(g)
    assert len(verdicts) == 1
    assert verdicts[0].passed is False
