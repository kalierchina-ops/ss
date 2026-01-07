"""Lightweight schema helpers (no external deps).

This module also provides **backward-compatible key normalization** so that older
config layouts keep working.

Key migration handled here:
- connection.plate.* -> plate.* (copied/overrides)
"""


def normalize_params(params):
    """Return a normalized params dict.

    Notes
    -----
    The OpenSees builders expect the steel-plate dictionary at the root key: `plate`.
    Some older configs stored it under `connection.plate`. We merge/copy it here.
    """
    p = dict(params or {})
    p.setdefault("units", {"length": "mm", "force": "N", "stress": "MPa"})
    p.setdefault("analysis", {})
    p.setdefault("beam", {})
    p.setdefault("materials", {})
    p.setdefault("rebar", {"hogging": {}, "sagging": {}})
    p.setdefault("connection", {})
    p.setdefault("plate", {})

    # --- Backward-compat: allow beam span stored as span_L_mm
    beam = p.get("beam") if isinstance(p.get("beam"), dict) else {}
    if "span_L" not in beam and "span_L_mm" in beam:
        beam["span_L"] = beam["span_L_mm"]
        p["beam"] = beam

    # --- Backward-compat: allow plate settings under connection.plate
    conn = p.get("connection") if isinstance(p.get("connection"), dict) else {}
    cplate = conn.get("plate") if isinstance(conn.get("plate"), dict) else None
    if cplate:
        # Copy/override into root plate (builder reads root plate)
        merged = dict(p.get("plate") or {})
        merged.update(cplate)
        p["plate"] = merged

    return p
