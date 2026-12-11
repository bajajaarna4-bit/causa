"""Multimodal audio-visual pipeline tracing helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from causa.core import NodeKind
from causa.trace import SpanHandle, span


@contextmanager
def media_op(
    name: str,
    *,
    modality: str,
    media_input: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace a multimodal processing operation (video decode, audio resample, frame align)."""
    meta = dict(metadata or {})
    meta["modality"] = modality
    with span(name, kind=NodeKind.MEDIA_OP, inputs=media_input, metadata=meta) as handle:
        yield handle


@contextmanager
def av_sync_step(
    name: str,
    *,
    audio_pts_ms: float,
    video_pts_ms: float,
    media_input: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Trace an audio-video synchronization step and record `av_drift_ms` for DriftBound."""
    meta = dict(metadata or {})
    meta["audio_pts_ms"] = audio_pts_ms
    meta["video_pts_ms"] = video_pts_ms
    meta["av_drift_ms"] = audio_pts_ms - video_pts_ms
    with span(name, kind=NodeKind.MEDIA_OP, inputs=media_input, metadata=meta) as handle:
        yield handle
