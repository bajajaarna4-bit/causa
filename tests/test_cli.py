"""Tests for the `causa` CLI (`inspect` and `diff`)."""

import json
from pathlib import Path

from causa import CausalGraph, ContractEngine, JsonlSink, LatencyBudget, NodeKind, record
from causa.cli import main


def test_cli_inspect_and_diff(tmp_path: Path, capsys: object) -> None:
    p1 = tmp_path / "run_a.jsonl"
    p2 = tmp_path / "run_b.jsonl"
    p3 = tmp_path / "run_c.jsonl"

    engine = ContractEngine([LatencyBudget(max_ms=10.0, applies_to=NodeKind.TOOL_CALL)])

    g1 = CausalGraph("run-a")
    with g1.activate(contract_engine=engine, sink=JsonlSink(p1)):
        record("fetch", kind=NodeKind.TOOL_CALL, inputs={"q": "x"}, output="ok", duration_ms=1.0)

    g2 = CausalGraph("run-b")
    with g2.activate(contract_engine=engine, sink=JsonlSink(p2)):
        record("fetch", kind=NodeKind.TOOL_CALL, inputs={"q": "x"}, output="ok", duration_ms=1.0)

    g3 = CausalGraph("run-c")
    with g3.activate(contract_engine=engine, sink=JsonlSink(p3)):
        record(
            "fetch",
            kind=NodeKind.TOOL_CALL,
            inputs={"q": "x"},
            output="drifted",
            duration_ms=25.0,
        )

    assert main(["inspect", str(p1), "--strict"]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]
    assert main(["inspect", str(p3), "--strict", "--json"]) == 1
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    parsed = json.loads(captured.out)
    assert parsed["failed_verdicts"] == 1

    assert main(["diff", str(p1), str(p2)]) == 0
    assert main(["diff", str(p1), str(p3)]) == 1
