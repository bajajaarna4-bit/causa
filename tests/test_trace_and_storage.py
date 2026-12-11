"""Tests for context-aware tracing (`@trace`, `span`) and JSONL persistence."""

import asyncio
from pathlib import Path

import pytest

from causa import CausalGraph, JsonlSink, NodeKind, load_jsonl, span, trace


def test_nested_sync_tracing_and_jsonl_roundtrip(tmp_path: Path) -> None:
    trace_file = tmp_path / "run.jsonl"
    graph = CausalGraph(run_id="sync-run")

    @trace(kind=NodeKind.TOOL_CALL, name="double")
    def double(x: int) -> int:
        return x * 2

    @trace(kind=NodeKind.AGENT_STEP, name="pipeline")
    def pipeline(x: int) -> int:
        return double(x) + 1

    with graph.activate(sink=JsonlSink(trace_file)):
        out = pipeline(5)

    assert out == 11
    assert len(graph) == 2
    ordered = graph.topological_order()
    assert ordered[0].name == "pipeline"
    assert ordered[1].name == "double"
    assert ordered[1].parents == (ordered[0].node_id,)

    reloaded = load_jsonl(trace_file, run_id="sync-run")
    assert len(reloaded) == 2
    assert [n.name for n in reloaded.topological_order()] == ["pipeline", "double"]


def test_async_tracing() -> None:
    graph = CausalGraph(run_id="async-run")

    @trace(kind=NodeKind.MODEL_INFER, name="async_infer")
    async def async_infer(prompt: str) -> str:
        await asyncio.sleep(0)
        return prompt.upper()

    async def main() -> str:
        async with graph.activate():
            return await async_infer("hello")

    result = asyncio.run(main())
    assert result == "HELLO"
    assert len(graph) == 1
    assert graph.nodes[0].name == "async_infer"


def test_span_captures_error() -> None:
    graph = CausalGraph(run_id="err-run")

    with (
        graph.activate(),
        pytest.raises(ValueError, match="bad input"),
        span("failing_op", kind=NodeKind.CUSTOM, inputs={"x": -1}),
    ):
        raise ValueError("bad input")

    assert len(graph) == 1
    assert graph.nodes[0].failed
    assert graph.nodes[0].error == "ValueError: bad input"
