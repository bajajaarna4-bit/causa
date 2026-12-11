"""Context-aware causal tracing primitives (`@trace`, `span`, `record`)."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any, TypeVar, cast

from causa.core import (
    CausalGraph,
    CausalNode,
    NodeKind,
    ResourceSnapshot,
    fingerprint,
    new_node_id,
)

if TYPE_CHECKING:
    from causa.contracts import ContractEngine
    from causa.storage import JsonlSink

F = TypeVar("F", bound=Callable[..., Any])

_ACTIVE_GRAPH: ContextVar[CausalGraph | None] = ContextVar("causa_active_graph", default=None)
_ACTIVE_ENGINE: ContextVar[ContractEngine | None] = ContextVar("causa_active_engine", default=None)
_ACTIVE_SINK: ContextVar[JsonlSink | None] = ContextVar("causa_active_sink", default=None)
_PARENT_STACK: ContextVar[tuple[str, ...]] = ContextVar("causa_parent_stack", default=())


def active_graph() -> CausalGraph | None:
    """Return the currently active CausalGraph in this execution context, if any."""
    return _ACTIVE_GRAPH.get()


def current_parent_id() -> str | None:
    """Return the innermost active node_id on the causal stack, if any."""
    stack = _PARENT_STACK.get()
    return stack[-1] if stack else None


class _GraphActivation:
    """Sync and async context manager binding a CausalGraph to the current context."""

    def __init__(
        self,
        graph: CausalGraph,
        contract_engine: ContractEngine | None = None,
        sink: JsonlSink | None = None,
    ) -> None:
        self.graph = graph
        self.contract_engine = contract_engine
        self.sink = sink
        self._graph_token: Token[CausalGraph | None] | None = None
        self._engine_token: Token[ContractEngine | None] | None = None
        self._sink_token: Token[JsonlSink | None] | None = None
        self._stack_token: Token[tuple[str, ...]] | None = None

    def __enter__(self) -> CausalGraph:
        self._graph_token = _ACTIVE_GRAPH.set(self.graph)
        self._engine_token = _ACTIVE_ENGINE.set(self.contract_engine)
        self._sink_token = _ACTIVE_SINK.set(self.sink)
        self._stack_token = _PARENT_STACK.set(())
        if self.sink is not None:
            self.sink.open()
        return self.graph

    def __exit__(self, *_: object) -> None:
        if self._stack_token is not None:
            _PARENT_STACK.reset(self._stack_token)
        if self._sink_token is not None:
            _ACTIVE_SINK.reset(self._sink_token)
        if self._engine_token is not None:
            _ACTIVE_ENGINE.reset(self._engine_token)
        if self._graph_token is not None:
            _ACTIVE_GRAPH.reset(self._graph_token)
        if self.sink is not None:
            self.sink.close()

    async def __aenter__(self) -> CausalGraph:
        return self.__enter__()

    async def __aexit__(self, *args: object) -> None:
        self.__exit__(*args)


def _emit_node(
    node: CausalNode,
    context: dict[str, Any] | None = None,
) -> CausalNode:
    """Persist a node to the active graph, optional JSONL sink, and evaluate contracts."""
    graph = _ACTIVE_GRAPH.get()
    if graph is not None:
        graph.add_node(node)
    sink = _ACTIVE_SINK.get()
    if sink is not None:
        sink.write_node(node)
    engine = _ACTIVE_ENGINE.get()
    if engine is not None:
        verdicts = engine.evaluate_node(node, context=context)
        for verdict in verdicts:
            if graph is not None:
                graph.add_verdict(verdict)
            if sink is not None:
                sink.write_verdict(verdict)
    return node


class SpanHandle:
    """Mutable handle passed into `with span(...) as s:` blocks to attach outputs/resources."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.output: Any = None
        self.metadata: dict[str, Any] = {}
        self.resources: ResourceSnapshot | None = None

    def set_output(self, value: Any) -> None:
        """Attach the span's logical output for fingerprinting and contract evaluation."""
        self.output = value

    def set_resources(self, resources: ResourceSnapshot) -> None:
        """Attach hardware/energy/RNG snapshot to the span."""
        self.resources = resources


@contextmanager
def span(
    name: str,
    *,
    kind: NodeKind | str = NodeKind.CUSTOM,
    inputs: Any = None,
    parents: tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
    resources: ResourceSnapshot | None = None,
) -> Iterator[SpanHandle]:
    """Context manager that records a CausalNode for a block of execution."""
    node_id = new_node_id()
    stack = _PARENT_STACK.get()
    resolved_parents = parents if parents is not None else ((stack[-1],) if stack else ())
    handle = SpanHandle(node_id)
    handle.metadata.update(metadata or {})
    handle.resources = resources

    token = _PARENT_STACK.set((*stack, node_id))
    started_at_ns = time.time_ns()
    err_msg: str | None = None
    try:
        yield handle
    except BaseException as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ended_at_ns = time.time_ns()
        _PARENT_STACK.reset(token)
        node = CausalNode(
            node_id=node_id,
            kind=NodeKind.coerce(kind),
            name=name,
            parents=resolved_parents,
            inputs_fp=fingerprint(inputs),
            outputs_fp=fingerprint(handle.output),
            started_at_ns=started_at_ns,
            ended_at_ns=ended_at_ns,
            metadata=handle.metadata,
            resources=handle.resources,
            error=err_msg,
        )
        _emit_node(node, context={"inputs": inputs, "output": handle.output})


def record(
    name: str,
    *,
    kind: NodeKind | str = NodeKind.CUSTOM,
    inputs: Any = None,
    output: Any = None,
    parents: tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
    resources: ResourceSnapshot | None = None,
    error: str | None = None,
    duration_ms: float = 0.0,
) -> CausalNode:
    """Directly record an instantaneous or pre-measured CausalNode."""
    stack = _PARENT_STACK.get()
    resolved_parents = parents if parents is not None else ((stack[-1],) if stack else ())
    ended_at_ns = time.time_ns()
    started_at_ns = ended_at_ns - int(duration_ms * 1_000_000)
    node = CausalNode(
        node_id=new_node_id(),
        kind=NodeKind.coerce(kind),
        name=name,
        parents=resolved_parents,
        inputs_fp=fingerprint(inputs),
        outputs_fp=fingerprint(output),
        started_at_ns=started_at_ns,
        ended_at_ns=ended_at_ns,
        metadata=dict(metadata or {}),
        resources=resources,
        error=error,
    )
    return _emit_node(node, context={"inputs": inputs, "output": output})


def trace(
    *,
    kind: NodeKind | str = NodeKind.CUSTOM,
    name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Callable[[F], F]:
    """Decorator that wraps sync or async functions in a causal `span`."""

    def decorator(fn: F) -> F:
        span_name = name or fn.__qualname__

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                inputs = {"args": args, "kwargs": kwargs}
                with span(span_name, kind=kind, inputs=inputs, metadata=metadata) as s:
                    result = await fn(*args, **kwargs)
                    s.set_output(result)
                    return result

            return cast(F, async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            inputs = {"args": args, "kwargs": kwargs}
            with span(span_name, kind=kind, inputs=inputs, metadata=metadata) as s:
                result = fn(*args, **kwargs)
                s.set_output(result)
                return result

        return cast(F, sync_wrapper)

    return decorator
