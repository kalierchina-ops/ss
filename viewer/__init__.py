"""Viewer package.

Important:
- Some viewers (e.g., EmbeddedFEViewer) depend on optional GUI packages.
- We keep imports lazy/safe so that the Plotly HTML viewer can run even if
  optional dependencies are not installed.
"""

from __future__ import annotations

from typing import Optional


EmbeddedFEViewer: Optional[object]
try:
    from .embedded_fe_viewer import EmbeddedFEViewer  # type: ignore
except Exception:  # pragma: no cover
    EmbeddedFEViewer = None
