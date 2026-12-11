"""End-to-end quickstart demonstrating agent tracing, contracts, and run comparison."""

from causa import CausalGraph, ContractEngine, InsightEngine, LatencyBudget, trace
from causa.contracts import Invariant


def run_pipeline(run_id: str, query: str) -> CausalGraph:
    engine = ContractEngine(
        contracts=[
            LatencyBudget(max_ms=200.0, applies_to="tool_call"),
            Invariant(
                name="non_empty_output",
                predicate=lambda node, ctx: bool(ctx.get("output")),
                applies_to="agent_step",
            ),
        ],
        on_violation="record",
    )
    graph = CausalGraph(run_id=run_id)

    @trace(kind="tool_call", name="retrieve")
    def retrieve(q: str) -> list[str]:
        return [f"context:{q}"]

    @trace(kind="agent_step", name="synthesize")
    def synthesize(q: str) -> str:
        ctx = retrieve(q)
        return f"Response({ctx[0]})"

    with graph.activate(contract_engine=engine):
        synthesize(query)

    return graph


if __name__ == "__main__":
    g1 = run_pipeline("run-1", "causal-provenance")
    g2 = run_pipeline("run-2", "causal-provenance")
    print("Summary:", InsightEngine(g1).summary())
    print("Identical replay:", InsightEngine(g1).compare(g2).identical)
