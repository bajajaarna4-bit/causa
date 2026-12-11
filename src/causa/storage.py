"""Append-only JSONL persistence for CausalGraph nodes and contract verdicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TextIO

from causa.core import CausalGraph, CausalNode, Verdict


class JsonlSink:
    """Streaming append-only JSONL writer for out-of-core causal trace persistence."""

    def __init__(self, path: str | Path) -> None:
        self.path: Path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: TextIO | None = None

    def open(self) -> JsonlSink:
        """Open the underlying file handle in append mode."""
        if self._fp is None:
            self._fp = self.path.open("a", encoding="utf-8")
        return self

    def write_node(self, node: CausalNode) -> None:
        """Append a serialized CausalNode record."""
        self._write_record({"type": "node", "payload": node.to_dict()})

    def write_verdict(self, verdict: Verdict) -> None:
        """Append a serialized Verdict record."""
        self._write_record({"type": "verdict", "payload": verdict.to_dict()})

    def _write_record(self, record: dict[str, object]) -> None:
        fp = self._fp if self._fp is not None else self.path.open("a", encoding="utf-8")
        should_close = self._fp is None
        try:
            fp.write(json.dumps(record, separators=(",", ":")) + "\n")
            fp.flush()
        finally:
            if should_close:
                fp.close()

    def close(self) -> None:
        """Close the file handle if open."""
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> JsonlSink:
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()


def load_jsonl(path: str | Path, run_id: str | None = None) -> CausalGraph:
    """Reconstruct a CausalGraph from an append-only JSONL trace file."""
    source = Path(path)
    graph = CausalGraph(run_id=run_id or source.stem)
    with source.open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            rec_type = record.get("type")
            payload = record["payload"]
            if rec_type == "node":
                graph.add_node(CausalNode.from_dict(payload))
            elif rec_type == "verdict":
                graph.add_verdict(Verdict.from_dict(payload))
    return graph
