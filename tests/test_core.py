"""Tests for core causal graph, fingerprinting, and serialization."""

from dataclasses import dataclass

from causa.core import (
    CausalGraph,
    CausalNode,
    NodeKind,
    ResourceSnapshot,
    fingerprint,
)


@dataclass
class _DummyTensor:
    shape: tuple[int, ...]
    dtype: str
    _data: bytes

    def tobytes(self) -> bytes:
        return self._data


def test_fingerprint_determinism() -> None:
    a = {"z": [1, 2, 3], "a": {"k": "v"}}
    b = {"a": {"k": "v"}, "z": [1, 2, 3]}
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(b"hello") == fingerprint(bytearray(b"hello"))
    assert fingerprint(b"hello") != fingerprint(b"world")

    t1 = _DummyTensor((2, 2), "float32", b"\x00\x01\x02\x03")
    t2 = _DummyTensor((2, 2), "float32", b"\x00\x01\x02\x03")
    t3 = _DummyTensor((2, 2), "float32", b"\x00\x01\x02\x04")
    assert fingerprint(t1) == fingerprint(t2)
    assert fingerprint(t1) != fingerprint(t3)


def test_causal_graph_traversal_and_blame() -> None:
    g = CausalGraph(run_id="dag-test")
    n1 = g.add_node(
        CausalNode(
            node_id="n1",
            kind=NodeKind.AGENT_STEP,
            name="plan",
            started_at_ns=100,
            ended_at_ns=200,
        )
    )
    n2 = g.add_node(
        CausalNode(
            node_id="n2",
            kind=NodeKind.TOOL_CALL,
            name="fetch",
            parents=(n1.node_id,),
            started_at_ns=210,
            ended_at_ns=310,
        )
    )
    n3 = g.add_node(
        CausalNode(
            node_id="n3",
            kind=NodeKind.MODEL_INFER,
            name="decode",
            parents=(n2.node_id,),
            started_at_ns=320,
            ended_at_ns=420,
            error="RuntimeError: OOM",
        )
    )

    assert [n.node_id for n in g.roots()] == ["n1"]
    assert [n.node_id for n in g.leaves()] == ["n3"]
    assert [n.node_id for n in g.ancestors("n3")] == ["n1", "n2"]
    assert [n.node_id for n in g.descendants("n1")] == ["n2", "n3"]
    assert [n.node_id for n in g.blame("n3")] == ["n1", "n2", "n3"]
    assert [n.node_id for n in g.topological_order()] == ["n1", "n2", "n3"]


def test_node_roundtrip() -> None:
    node = CausalNode(
        node_id="abc",
        kind=NodeKind.TRAINING_STEP,
        name="step_1",
        parents=("p0",),
        inputs_fp="sha256:111",
        outputs_fp="sha256:222",
        started_at_ns=1_000_000,
        ended_at_ns=3_500_000,
        metadata={"step": 1},
        resources=ResourceSnapshot(gpu_temp_c=72.5, energy_joules=14.2, rank=0, rng_seed=42),
    )
    restored = CausalNode.from_dict(node.to_dict())
    assert restored == node
    assert restored.duration_ms == 2.5
