"""Agent & tool-use causal tracing helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from causa.core import NodeKind
from causa.trace import SpanHandle, span


@contextmanager
def agent_step(
    name: str,
    *,
    prompt: Any = None,
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace an AI agent reasoning/planning step."""
    meta = dict(metadata or {})
    if model is not None:
        meta["model"] = model
    with span(name, kind=NodeKind.AGENT_STEP, inputs=prompt, metadata=meta) as handle:
        yield handle


@contextmanager
def tool_call(
    tool_name: str,
    *,
    arguments: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace an external tool invocation by an agent."""
    with span(tool_name, kind=NodeKind.TOOL_CALL, inputs=arguments, metadata=metadata) as handle:
        yield handle
