"""Large-scale distributed training & collective tracing helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from causa.core import NodeKind, ResourceSnapshot
from causa.trace import SpanHandle, span


@contextmanager
def training_step(
    step: int,
    *,
    rank: int = 0,
    rng_seed: int | None = None,
    batch_fingerprint_input: Any = None,
    resources: ResourceSnapshot | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace a distributed training step with rank, RNG seed, and hardware/energy context."""
    meta = dict(metadata or {})
    meta["step"] = step
    res = resources or ResourceSnapshot(rank=rank, rng_seed=rng_seed)
    with span(
        f"train_step:{step}",
        kind=NodeKind.TRAINING_STEP,
        inputs=batch_fingerprint_input,
        metadata=meta,
        resources=res,
    ) as handle:
        yield handle


@contextmanager
def collective_op(
    op_name: str,
    *,
    rank: int = 0,
    world_size: int = 1,
    tensor: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace a distributed collective (AllReduce, AllGather, ReduceScatter) for straggler analysis."""
    meta = dict(metadata or {})
    meta["world_size"] = world_size
    with span(
        f"collective:{op_name}",
        kind=NodeKind.COLLECTIVE,
        inputs=tensor,
        metadata=meta,
        resources=ResourceSnapshot(rank=rank),
    ) as handle:
        yield handle
