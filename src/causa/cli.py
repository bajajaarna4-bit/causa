"""Command-line interface for inspecting and diffing `causa` JSONL traces."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from causa.core import Severity
from causa.insight import InsightEngine
from causa.storage import load_jsonl


def _cmd_inspect(args: argparse.Namespace) -> int:
    graph = load_jsonl(args.trace_file)
    insight = InsightEngine(graph)
    summary = insight.summary()
    violations = insight.violations(min_severity=Severity(args.min_severity))

    if args.json:
        payload = {
            "run_id": summary.run_id,
            "total_nodes": summary.total_nodes,
            "failed_nodes": summary.failed_nodes,
            "total_duration_ms": round(summary.total_duration_ms, 3),
            "total_verdicts": summary.total_verdicts,
            "failed_verdicts": summary.failed_verdicts,
            "total_energy_joules": summary.total_energy_joules,
            "max_gpu_temp_c": summary.max_gpu_temp_c,
            "kinds": summary.kinds,
            "violations": [v.to_dict() for v in violations],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Run: {summary.run_id}")
        print(
            f"Nodes: {summary.total_nodes} (failed: {summary.failed_nodes}) | "
            f"Duration: {summary.total_duration_ms:.2f}ms"
        )
        print(
            f"Verdicts: {summary.total_verdicts} (failed: {summary.failed_verdicts}) | "
            f"Energy: {summary.total_energy_joules:.2f}J"
        )
        if violations:
            print("\nContract Violations:")
            for v in violations:
                print(f"  - [{v.severity.value}] {v.contract_name} ({v.node_id}): {v.message}")
    return 1 if (summary.failed_nodes > 0 or violations) and args.strict else 0


def _cmd_diff(args: argparse.Namespace) -> int:
    graph_a = load_jsonl(args.run_a)
    graph_b = load_jsonl(args.run_b)
    diff = InsightEngine(graph_a).compare(graph_b)

    if args.json:
        payload = {
            "run_a": diff.run_a,
            "run_b": diff.run_b,
            "identical": diff.identical,
            "divergences": [
                {
                    "index": d.index,
                    "reason": d.reason,
                    "node_a": d.node_a.name if d.node_a else None,
                    "node_b": d.node_b.name if d.node_b else None,
                }
                for d in diff.divergences
            ],
        }
        print(json.dumps(payload, indent=2))
    elif diff.identical:
        print(f"IDENTICAL: {diff.run_a} == {diff.run_b}")
    else:
        first = diff.first_divergence
        assert first is not None
        name_a = first.node_a.name if first.node_a else "<none>"
        name_b = first.node_b.name if first.node_b else "<none>"
        print(
            f"DIVERGED ({len(diff.divergences)} total) at index {first.index}: "
            f"{first.reason} (a={name_a}, b={name_b})"
        )
    return 0 if diff.identical else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="causa",
        description="Inspect causal traces, verify contracts, and diff AI execution runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a JSONL causal trace file.")
    p_inspect.add_argument("trace_file", help="Path to .jsonl trace file")
    p_inspect.add_argument("--min-severity", default="info", choices=[s.value for s in Severity])
    p_inspect.add_argument("--strict", action="store_true", help="Exit 1 on failures/violations")
    p_inspect.add_argument("--json", action="store_true", help="Output JSON")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_diff = sub.add_parser("diff", help="Compare two JSONL traces for causal divergence.")
    p_diff.add_argument("run_a", help="Baseline .jsonl trace file")
    p_diff.add_argument("run_b", help="Candidate .jsonl trace file")
    p_diff.add_argument("--json", action="store_true", help="Output JSON")
    p_diff.set_defaults(func=_cmd_diff)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
