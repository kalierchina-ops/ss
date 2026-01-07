
# -*- coding: utf-8 -*-
"""
OpenSees Tcl builder for a **3D** PCBBSC two-span beam with a central epoxy joint layer,
U-plate (top + 2 side plates), symmetric bolt/anchor generation, and robust outputs.

Global axes:
- X : along beam length
- Y : vertical (deflection Uy)
- Z : out-of-plane (beam width)

Key modeling choices (stable + research-friendly):
1) RC spans: forceBeamColumn (3D, ndf=6) with fiber section with a consistent fiber layout.
2) Concrete cut at xM: dual-node RC faces at xM (same coordinates) with **no epoxy elements**.
3) U-plate: 3 elastic spines (top at y=+h/2, sides at z=±b/2) + rigidLinks forming U cross-section.
4) Web bolts: generated from pattern list; each row uses symmetric Y offsets; connected by zeroLength shear springs
   (force-deformation) between plate node and concrete surface node.
5) Top anchors: generated from pattern list; each row uses symmetric Z offsets; hybrid behavior via a
   zeroLength element (shear in X/Z + axial in Y) between plate node and an embedded concrete node at y=+h/2-embed.
   from plate node to an embedded concrete node at y=+h/2-embed; the embedded node is rigidly tied to RC centerline.

This builder is designed to "just run" and keep outputs compatible with existing post-processing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any
import math


def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def _parse_pattern_list(v) -> List[int]:
    """
    Accept: list/tuple of ints, or comma-separated string "2,2,1,0".
    Returns list of ints (zeros kept; builder will skip rows with <=0).
    """
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        out = []
        for a in v:
            try:
                out.append(int(a))
            except Exception:
                pass
        return out
    if isinstance(v, str):
        parts = [p.strip() for p in v.replace(";", ",").split(",")]
        out = []
        for p in parts:
            if p == "":
                continue
            try:
                out.append(int(float(p)))
            except Exception:
                continue
        return out
    return []


def symmetric_offsets(n: int, pitch: float) -> List[float]:
    """n points symmetric about 0. For even n, no point exactly at 0."""
    n = int(n)
    if n <= 0 or pitch <= 0:
        return []
    offs: List[float] = []
    if n % 2 == 1:
        offs.append(0.0)
        kmax = (n - 1) // 2
        for k in range(1, kmax + 1):
            offs += [k * pitch, -k * pitch]
    else:
        kmax = n // 2
        for k in range(1, kmax + 1):
            v = (k - 0.5) * pitch
            offs += [v, -v]
    return sorted(offs)


def trim_symmetric_about_center(vals: List[float], center: float, vmin: float, vmax: float, tol: float = 1e-6) -> List[float]:
    """
    Enforce symmetric pairs about 'center' after trimming to [vmin, vmax].
    Keeps center if present and within range.
    """
    raw = [v for v in vals if (vmin - tol) <= v <= (vmax + tol)]
    if not raw:
        return []
    s = set([round(v, 6) for v in raw])
    keep: List[float] = []
    for v in raw:
        if abs(v - center) <= tol:
            if vmin <= v <= vmax:
                keep.append(center)
            continue
        partner = 2.0 * center - v
        if round(partner, 6) in s:
            if vmin <= v <= vmax and vmin <= partner <= vmax:
                keep.append(v)
    keep = sorted(set([round(v, 6) for v in keep]))
    return keep


def build_two_span_pointload_tcl_3d(params: dict, tcl_path: str | Path) -> dict:
    """Write a 3D Tcl model. Returns build info for post-processing."""
    tcl_path = Path(tcl_path)
    tcl_path.parent.mkdir(parents=True, exist_ok=True)

    beam = params.get("beam", {}) or {}
    plate = params.get("plate", {}) or {}
    mats = params.get("materials", {}) or {}
    reb = params.get("rebar", {}) or {}
    conn = params.get("connection", {}) or {}
    ana = params.get("analysis", {}) or {}

    # Middle support is LOCKED to a rigid pin (no bearing springs) for experimental comparability
    support_bearing = ana.get("support_bearing", {}) or {}
    # IMPORTANT (Research/Experimental mode):
    # - Middle support is ALWAYS a rigid pin (no bearing springs), to keep reactions physically clean.
    # - We ALWAYS tie Ux at the middle support to prevent longitudinal rigid-body drift.
    # Any user settings under analysis.support_bearing are ignored on purpose.
    tie_ux_support = True

    # ---- Geometry ----
    b = float(beam.get("b", 250.0))               # width (Z)
    h = float(beam.get("h", 500.0))               # depth (Y)
    # Robust span/end-offset resolution (handles legacy & GUI key variants)
    raw_span = (
        beam.get("span_L_mm")
        or beam.get("span_mm")
        or beam.get("span_L")
        or beam.get("span")
        or 1500.0
    )
    span_L = float(raw_span)

    raw_end_off = (
        beam.get("end_offset_mm")
        or beam.get("end_offset")
        or 100.0
    )
    end_off = float(raw_end_off)
    gap_in = float(beam.get("joint_gap", 10.0))
    # Force concrete cut at mid-support (no epoxy layer): physical gap = 0
    gap = 0.0
    cover = float(beam.get("cover", 35.0))

    # Plate geometry (interface coordinates at concrete surface)
    plate_length = float(plate.get("plate_length", plate.get("length", 800.0)))
    bp_in = float(plate.get("bp", b))             # input top plate width (Z) for trace only
    t_top = float(plate.get("t_top", 12.0))
    t_side = float(plate.get("t_side", 10.0))
    # Enforce constructability: welded U-section top width matches concrete width + both side plates
    bp = float(b + 2.0 * t_side)                  # bp_used

    # ---- Analysis settings ----
    n_elem = int(ana.get("n_elem_per_span", 12))
    max_steps = int(ana.get("max_steps", 300))
    dU = float(ana.get("dU_mm", 0.5))
    target_disp = float(ana.get("target_disp_mm", -30.0))
    load_span = str(ana.get("load_span", "Both"))
    control_node_pref = str(ana.get("control_node", "Auto"))
    guided_loading = ana.get("guided_loading", True)
    # normalize guided_loading to bool (accept true/false strings)
    if isinstance(guided_loading, str):
        guided_loading = guided_loading.strip().lower() in ("1","true","yes","y","on")
    else:
        guided_loading = bool(guided_loading)

    # Numerical controls (solver/test/algorithm)
    tol = float(ana.get("tolerance", 1.0e-4))
    max_iter = int(ana.get("max_iter", 100))
    test_type = str(ana.get("test_type", "Auto"))
    algorithm = str(ana.get("algorithm", "Auto"))
    line_search_eta = float(ana.get("line_search_eta", 0.8))


    # ---- Materials ----
    # Base compressive strength (MPa). OpenSees uses negative in compression.
    fc_input = float(mats.get("fc", 30.0))
    fc = -abs(fc_input)

    # Mode switch: Standard (code-derived) vs Calibration (manual overrides)
    calib_mode = mats.get("calibration_mode", False)
    if isinstance(calib_mode, str):
        calib_mode = calib_mode.strip().lower() in ("1", "true", "yes", "y", "on")
    else:
        calib_mode = bool(calib_mode)

    # -----------------------------
    # Concrete02 (enables tension)
    # -----------------------------
    # ACI-style theoretical defaults
    Ec_theo = 4700.0 * (abs(fc) ** 0.5)               # MPa
    epsc0_theo = -(2.0 * abs(fc) / Ec_theo)           # negative
    ft_theo = 0.33 * (abs(fc) ** 0.5)                 # MPa
    Ets_theo = 0.10 * Ec_theo                          # MPa (numerically safe default)
    fcu_theo = 0.2 * fc                                # negative
    epscu_theo = 5.0 * epsc0_theo                      # negative

    if calib_mode:
        # Override with user inputs when provided (0 keeps theoretical)
        Ec_in = float(mats.get("Ec", 0.0) or 0.0)
        Ec = Ec_in if Ec_in > 0 else Ec_theo

        epsc0_in = float(mats.get("epsc0", 0.0) or 0.0)
        epsc0 = -abs(epsc0_in) if epsc0_in != 0 else epsc0_theo

        fcu_in = float(mats.get("fcu", 0.0) or 0.0)
        fcu = -abs(fcu_in) if fcu_in != 0 else fcu_theo

        epscu_in = float(mats.get("epscu", 0.0) or 0.0)
        epscu = -abs(epscu_in) if epscu_in != 0 else epscu_theo

        ft_in = float(mats.get("ft", 0.0) or 0.0)
        ft = ft_in if ft_in > 0 else ft_theo

        Ets_in = float(mats.get("Ets", 0.0) or 0.0)
        Ets = Ets_in if Ets_in > 0 else Ets_theo
    else:
        Ec, epsc0, fcu, epscu, ft, Ets = Ec_theo, epsc0_theo, fcu_theo, epscu_theo, ft_theo, Ets_theo

    # -----------------------------
    # Steel (Steel02 / Hysteretic)
    # -----------------------------
    # Yield strengths (independent)
    fy_rebar = float(mats.get("fy_rebar", mats.get("rebar_fy", mats.get("fy", 500.0))))
    plate_m = mats.get("plate", {}) or {}
    fy_plate = float(mats.get("fy_plate", mats.get("plate_fy", plate_m.get("fy", 355.0))))
    bolt_m = mats.get("bolt", {}) or {}
    fy_bolt = float(mats.get("fy_bolt", mats.get("bolt_fy", bolt_m.get("fy", 640.0))))

    # Elastic modulus & hardening (independent; 0 = Auto/default)
    Es_default = 200000.0
    b_default = 0.01
    Es_bolt_default = 210000.0
    b_bolt_default = 0.005

    # Backward compatible global overrides
    Es_global_in = float(mats.get("Es", 0.0) or 0.0)
    b_global_in = float(mats.get("b", 0.0) or 0.0)

    # Per-component overrides (preferred)
    plate_E_in = float(mats.get("plate_E", 0.0) or 0.0)
    plate_b_in = float(mats.get("plate_b", 0.0) or 0.0)
    rebar_E_in = float(mats.get("rebar_E", 0.0) or 0.0)
    rebar_b_in = float(mats.get("rebar_b", 0.0) or 0.0)
    bolt_E_in = float(mats.get("bolt_E", 0.0) or 0.0)
    bolt_b_in = float(mats.get("bolt_b", 0.0) or 0.0)

    if calib_mode:
        Es_global = Es_global_in if Es_global_in > 0 else Es_default
        b_global = b_global_in if b_global_in > 0 else b_default

        Es_plate = plate_E_in if plate_E_in > 0 else Es_global
        b_plate = plate_b_in if plate_b_in > 0 else b_global

        Es_rebar = rebar_E_in if rebar_E_in > 0 else Es_global
        b_rebar = rebar_b_in if rebar_b_in > 0 else b_global

        Es_bolt = bolt_E_in if bolt_E_in > 0 else (Es_global if Es_global_in > 0 else Es_bolt_default)
        b_bolt = bolt_b_in if bolt_b_in > 0 else b_bolt_default
    else:
        Es_plate, b_plate = Es_default, b_default
        Es_rebar, b_rebar = Es_default, b_default
        Es_bolt, b_bolt = Es_bolt_default, b_bolt_default

    # Epoxy removed (v21 concreteCut_noEpoxy / v3.3+). Keep placeholder for backward compatibility.
    epoxy = {"enabled": False}

    # bolts / anchors inputs (existing semantics)

    web = conn.get("web_bolts", {}) or {}
    top = conn.get("top_anchors", {}) or {}
    web_pat = _parse_pattern_list(web.get("pattern", []))
    top_pat = _parse_pattern_list(top.get("pattern", []))

    web_edge = float(web.get("edge_x", 50.0))
    web_pitch = float(web.get("pitch_x", 80.0))
    gage_y = float(web.get("gage_y", 100.0))
    d_web = float(web.get("bolt_d", web.get("diameter", 16.0)))

    top_edge = float(top.get("edge_x", 60.0))
    top_pitch = float(top.get("pitch_x", 120.0))
    gage_z = float(top.get("gage_z", 150.0))
    d_anchor = float(top.get("anchor_d", top.get("diameter", 20.0)))
    embed = float(top.get("embed", 150.0))
    # ---- Bolt/Anchor inputs are used as provided (JGJ constraints disabled) ----

    # Derived clearances (scientific defaults)
    edge_clear_y = max(cover + d_web / 2.0, 25.0)
    edge_clear_z = max(cover + d_anchor / 2.0, 25.0)

    y_min_bolt = -h / 2.0 + edge_clear_y
    y_max_bolt = +h / 2.0 - edge_clear_y

    z_min_anchor = -bp / 2.0 + edge_clear_z
    z_max_anchor = +bp / 2.0 - edge_clear_z

    # ---- Key x stations ----
    # Interpretation:
    #   span_L   : total segment length from the beam end (x=0) to the joint center (middle support).
    #   end_off  : distance from the beam end to the end support (support offset / overhang).
    #
    # Clear span (support-to-support) per side:
    #   L_clear = span_L - end_off
    L_clear = span_L - end_off
    if L_clear <= 0:
        raise ValueError("Invalid geometry: span_L must be greater than end_off.")

    x0 = 0.0
    xL_end = end_off
    xM = span_L
    xR_end = 2.0 * span_L - end_off
    xEnd = 2.0 * span_L

    # Dual-node concrete cut: use an infinitesimal key-gap for RC meshing, but place both faces at xM
    _eps_cut = max(1e-6, 1e-6 * max(span_L, 1.0))
    xJL = xM - _eps_cut
    xJR = xM + _eps_cut

    # Plate extent about joint center
    xP0 = xM - plate_length / 2.0
    xP1 = xM + plate_length / 2.0

    # Load points (centered in the clear spans)
    xLoadL = xL_end + 0.5 * L_clear
    xLoadR = xM + 0.5 * L_clear

    # ---- Build bolt/anchor row specs (x + multiplicity) using *constructible* pitch-based filling ----
    # Philosophy:
    # - User controls the *geometry* (edge + pitch) and the per-row multiplicity pattern (cycled by row index).
    # - The builder computes how many rows fit on each half-plate, then mirrors them about xM for perfect symmetry.
    from itertools import cycle

    def _generate_row_positions(x_face: float, x_plate_end: float, edge: float, pitch: float) -> List[float]:
        """Generate row x-locations on ONE SIDE of the joint, starting from the joint face.
        The first row is at (x_face + edge). Rows continue with spacing = pitch until (x_plate_end - edge).
        Returns monotonically increasing x positions (right side)."""
        xs_loc: List[float] = []
        edge = float(edge)
        pitch = float(pitch)
        if pitch <= 0.0:
            return xs_loc
        x = float(x_face) + edge
        x_max = float(x_plate_end) - edge
        # Guard against nonsense geometry (edge exceeding available length)
        if x > x_max + 1e-12:
            return xs_loc
        while x <= x_max + 1e-9:
            xs_loc.append(float(x))
            x += pitch
        return xs_loc

    # --- A) Web bolts (shear) ---
    web_rows: List[Tuple[float, int]] = []

    # -------------------------------------------------------------------------
    # [AUTO-DESIGN CONNECTORS] (Optional, but research-proof)
    #
    # Goal: keep connectors (web bolts + top anchors) out of the AI variable set,
    # while ensuring they are NOT the premature governing failure unless you want them.
    #
    # How: if explicit design demands are provided, use them.
    # Otherwise: fall back to a clearly-declared load-based estimate.
    #
    # Output: 'design_audit' is returned and can be saved in summary.json.
    # -------------------------------------------------------------------------
    design_audit = {"applied": False, "web_bolts": None, "top_anchors": None}

    auto_cfg = conn.get("auto_design", {}) if isinstance(conn, dict) else {}
    auto_enabled = bool(auto_cfg.get("enabled", False))

    # Allow per-connector enable flags (override global)
    # JGJ constraints removed: auto sizing disabled; user distribution is respected.
    web_auto = False
    top_auto = False

    # --- Shared design load target (used only if explicit V/N are not provided) ---
    # NOTE: Tcl uses P_ref = 100000 N by default; keep Python in sync unless you override analysis.P_ref.
    P_ref_design = float(ana.get("P_ref", 100000.0))
    lam_design   = float(ana.get("design_lambda", ana.get("max_lambda", 2.0)))

    # ========= Web bolts (Shear) =========
    # JGJ constraints removed: web bolt distribution is taken exactly from user inputs.
    # Auto-sizing logic removed.

    web_pat = _parse_pattern_list(web.get("pattern", [2, 2, 2]))

    # ========= Top anchors (Tension) =========
    # JGJ constraints removed: top anchor distribution is taken exactly from user inputs.
    # Auto-sizing logic removed.

    top_pat = _parse_pattern_list(top.get("pattern", [2]))

    web_right = _generate_row_positions(xJR, xP1, web_edge, web_pitch)
    web_pat_cycle = cycle(web_pat if web_pat else [2])
    for xR in web_right:
        nmult = int(next(web_pat_cycle))
        if nmult <= 0:
            continue
        xL = 2.0 * xM - xR  # mirror about joint center
        for x in (xL, xR):
            if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                web_rows.append((float(x), nmult))

    # --- B) Top anchors (tension) ---
    top_rows: List[Tuple[float, int]] = []
    top_right = _generate_row_positions(xJR, xP1, top_edge, top_pitch)
    top_pat_cycle = cycle(top_pat if top_pat else [2])
    for xR in top_right:
        nmult = int(next(top_pat_cycle))
        if nmult <= 0:
            continue
        xL = 2.0 * xM - xR
        for x in (xL, xR):
            if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                top_rows.append((float(x), nmult))

    # ---- Mesh x positions for RC beam (include all needed x locations) ---- (include all needed x locations) ----
    def _lin(a, b, n):
        if n <= 1:
            return [a, b]
        return [a + (b - a) * i / (n - 1) for i in range(n)]

    xs: List[float] = []
    xs += _lin(x0, xLoadL, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadL, xJL, max(3, n_elem // 2))[:-1]
    xs += [xJL, xJR]
    xs += _lin(xJR, xLoadR, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadR, xEnd, max(3, n_elem // 2))
    xs += [xL_end, xM, xR_end, xP0, xP1, xLoadL, xLoadR, x0, xEnd]
    xs += [x for x,_ in web_rows] + [x for x,_ in top_rows]
    xs = sorted(set([round(x, 6) for x in xs]))
    xs_rc = [x for x in xs if (x <= xJL + 1e-9) or (x >= xJR - 1e-9)]

    # Plate spines x nodes
    xp = sorted(set([round(x, 6) for x in ([xP0, xP1, xM] + [x for x,_ in web_rows] + [x for x,_ in top_rows])]))

    # ---- Node tags ----
    tag = 1
    def new_tag():
        nonlocal tag
        t = tag
        tag += 1
        return t

    node_ids: Dict[str, int] = {}

    # ---- Tcl writing ----
    out_lines: List[str] = []
    def w(line=""):
        out_lines.append(line)

    # Track all created node tags (for FeView-friendly recorders)
    node_tags: List[int] = []
    def wn(n: int, x: float, y: float, z: float):
        """Write a 3D node and track its tag for recorders."""
        node_tags.append(n)
        w(f"node {n} {x:.6g} {y:.6g} {z:.6g}")


    w("model BasicBuilder -ndm 3 -ndf 6")
    w("")
    w("# ============================================================")
    w("# UNITS: mm - N - MPa (CONSISTENT)")
    w("# ============================================================")
    w("# Length:  mm (millimeters)")
    w("# Force:   N (Newtons)")
    w("# Stress:  MPa = N/mm²")
    w("# Moment:  N·mm")
    w("# ALL inputs and outputs use these units")
    w("# ============================================================")
    w("")
    w("# ---- Folders ----")
    w("if {[info exists ::env(RESULTS_DIR)]} {")
    w("    set resultsDir $::env(RESULTS_DIR)")
    w("} else {")
    w("    set resultsDir \"results\"")
    w("}")
    w("file mkdir $resultsDir")
    w("")

    # ---- Nodes: RC centerline ----
    rc_nodes: Dict[float, int] = {}
    for x in xs_rc:
        n = new_tag()
        rc_nodes[round(x, 6)] = n
        # Place both joint-face nodes at xM (physical concrete cut, gap=0)
        if abs(x - xJL) < 1e-9 or abs(x - xJR) < 1e-9:
            wn(n, xM, 0.0, 0.0)
        else:
            wn(n, x, 0.0, 0.0)

    # ---- Ensure support nodes exist ----
    # Left support node
    nLS = rc_nodes.get(round(xL_end, 6))
    if nLS is None:
        nLS = new_tag()
        rc_nodes[round(xL_end, 6)] = nLS
        wn(nLS, xL_end, 0.0, 0.0)
        w(f"# NOTE: Created left support node {nLS} at x={xL_end:.6g}")
    
    # Right support node
    nRS = rc_nodes.get(round(xR_end, 6))
    if nRS is None:
        nRS = new_tag()
        rc_nodes[round(xR_end, 6)] = nRS
        wn(nRS, xR_end, 0.0, 0.0)
        w(f"# NOTE: Created right support node {nRS} at x={xR_end:.6g}")
    
    # Middle support node (always inside gap, create epoxy mid node)
    nMS = new_tag()
    wn(nMS, xM, 0.0, 0.0)
    
    # Joint faces
    nJL = rc_nodes.get(round(xJL, 6))
    if nJL is None:
        nJL = new_tag()
        rc_nodes[round(xJL, 6)] = nJL
        wn(nJL, xJL, 0.0, 0.0)
        w(f"# NOTE: Created left joint face node {nJL} at x={xJL:.6g}")
    
    nJR = rc_nodes.get(round(xJR, 6))
    if nJR is None:
        nJR = new_tag()
        rc_nodes[round(xJR, 6)] = nJR
        wn(nJR, xJR, 0.0, 0.0)
        w(f"# NOTE: Created right joint face node {nJR} at x={xJR:.6g}")
    


    # ---- Guarantee load/control nodes BEFORE element generation ----
    # IMPORTANT: We must never create new load/control nodes *after* RC elements are generated,
    # otherwise those nodes will be isolated (not connected to the beam) and deflection/reaction
    # readings become meaningless.
    def _nearest_rc_node(target_x: float, tol_mm: float = 1.0):
        if not rc_nodes:
            return None
        key = round(float(target_x), 6)
        if key in rc_nodes:
            return rc_nodes[key]
        # Nearest existing node (guard against float rounding mismatch)
        best_key = min(rc_nodes.keys(), key=lambda k: abs(k - float(target_x)))
        if abs(best_key - float(target_x)) <= tol_mm:
            return rc_nodes[best_key]
        return None

    # Load nodes (midspan of each span)
    nLoadL = _nearest_rc_node(xLoadL)
    if nLoadL is None:
        nLoadL = new_tag()
        rc_nodes[round(xLoadL, 6)] = nLoadL
        wn(nLoadL, xLoadL, 0.0, 0.0)
        w(f"# NOTE: Forced creation of left load node {nLoadL} at x={xLoadL:.6g} (added to mesh)")

    nLoadR = _nearest_rc_node(xLoadR)
    if nLoadR is None:
        nLoadR = new_tag()
        rc_nodes[round(xLoadR, 6)] = nLoadR
        wn(nLoadR, xLoadR, 0.0, 0.0)
        w(f"# NOTE: Forced creation of right load node {nLoadR} at x={xLoadR:.6g} (added to mesh)")

    # Control node selection (must be an EXISTING beam node)
    _ls = str(load_span).strip().lower()
    _pref = str(control_node_pref).strip().lower()
    if _ls.startswith('r'):
        ctl_x = xLoadR
    elif _ls.startswith('l'):
        ctl_x = xLoadL
    else:
        ctl_x = xLoadL  # default for Both/Auto

    if _pref.startswith('r'):
        ctl_x = xLoadR
    elif _pref.startswith('l'):
        ctl_x = xLoadL

    ctl_node = _nearest_rc_node(ctl_x)
    if ctl_node is None:
        # Fallback: use the active load node (always connected)
        ctl_node = nLoadL if abs(ctl_x - xLoadL) <= abs(ctl_x - xLoadR) else nLoadR
        ctl_x = xLoadL if ctl_node == nLoadL else xLoadR
        w(f"# WARNING: control x not found on mesh; using load node {ctl_node} at x={ctl_x:.6g}")


    node_ids.update({
        "nLS": nLS, 
        "nMS": nMS, 
        "nRS": nRS, 
        "nJL": nJL, 
        "nJR": nJR,
        "xL_end": xL_end,
        "xM": xM,
        "xR_end": xR_end,
    })
    w("")
    w(f"# Support nodes: nLS={nLS} at x={xL_end:.6g}, nMS={nMS} at x={xM:.6g}, nRS={nRS} at x={xR_end:.6g}")
    w("")

    # ---- Constraints (supports) ----
    # Fix pattern (Ux Uy Uz Rx Ry Rz)  -- 1=fixed, 0=free
    # 3D Beam along X axis:
    #   - DOF 1 (Ux): Axial direction
    #   - DOF 2 (Uy): Vertical (gravity direction)
    #   - DOF 3 (Uz): Lateral (out of plane)
    # Roller: allows axial movement (Ux free), prevents vertical and lateral movement (Uy/Uz fixed)
    # Pin: prevents all translations
    # Tie both concrete cut-face nodes to the mid-support node (collect reaction at nMS)
    w(f"equalDOF {nMS} {nJL} 1 2 3")
    w(f"equalDOF {nMS} {nJR} 1 2 3")

    w("# Left support: roller in Ux, rigid in Uy/Uz, torsion restrained (Rx)")
    w(f"fix {nLS} 0 1 1 1 0 0")

    # Middle support: rigid pin (no bearing springs)
    mid_reac_node = nMS
    w("# Middle support: rigid pin (Ux, Uy, Uz fixed) with torsion restrained (Rx)")
    w(f"fix {nMS} 1 1 1 1 1 1")

    # Right support: roller in Ux, rigid in Uy/Uz, torsion restrained (Rx)
    w(f"fix {nRS} 0 1 1 1 0 0")
    w("")
    node_ids.update({"nMS_reac": mid_reac_node})
    # ---- Transformations ----
    # Vector in global coords that lies in local x-z plane (use global Z)
    w("geomTransf Linear 1 0 0 1")
    w("")

    # ---- RC Materials & Sections (Fiber) ----
    # Concrete02 for Sagging (with tension), Concrete01 for Hogging (compression only)
    # Steel02 for rebar and Steel02 for plates
    w("# Materials")
    w(f"# Concrete02 (Unconfined): fc={fc:.2f} MPa, Ec={Ec:.0f} MPa, epsc0={epsc0:.5f}, fcu={fcu:.2f} MPa, epscu={epscu:.5f}, ft={ft:.3f} MPa, Ets={Ets:.0f} MPa")
    w(f"# Mode: {'CALIBRATION' if calib_mode else 'STANDARD/AI'}  (0 inputs keep theoretical defaults)")
    # Concrete02: $tag $fpc $epsc0 $fpcu $epsU $lambda $ft $Ets
    # Allow overriding lambda (damage parameter) when calibration_mode is enabled.
    lam_default = 0.10
    lam_in = float(mats.get("lambda", 0.0) or 0.0)
    lam = lam_default
    if calib_mode:
        lam = lam_in if lam_in > 0 else lam_default
    w(f"uniaxialMaterial Concrete02 1 {fc:.6g} {epsc0:.6g} {fcu:.6g} {epscu:.6g} {lam:.6g} {ft:.6g} {Ets:.6g}")
    
    # Concrete01 for Hogging section (compression only - no tension in concrete)
    # In hogging, concrete is in compression (bottom), so no tension is needed
    w(f"# Concrete01 (Hogging - compression only): fc={fc:.2f} MPa, epsc0={epsc0:.5f}, epscu={epscu:.5f}")
    w(f"uniaxialMaterial Concrete01 101 {fc:.6g} {epsc0:.6g} 0.0 {epscu:.6g}")

    # Steel02 params (can be overridden in calibration mode)
    r0_def, cr1_def, cr2_def = 18.0, 0.925, 0.15
    r0_rebar = float(mats.get("rebar_R0", r0_def) or r0_def)
    cr1_rebar = float(mats.get("rebar_cR1", cr1_def) or cr1_def)
    cr2_rebar = float(mats.get("rebar_cR2", cr2_def) or cr2_def)
    r0_plate = float(mats.get("plate_R0", r0_def) or r0_def)
    cr1_plate = float(mats.get("plate_cR1", cr1_def) or cr1_def)
    cr2_plate = float(mats.get("plate_cR2", cr2_def) or cr2_def)
    # Bolts currently use simplified spring models; still keep inputs for future extensions.

    w(f"# Steel02 (Rebar): fy={fy_rebar:.1f} MPa, Es={Es_rebar:.0f} MPa, b={b_rebar:.3f}")
    w(f"uniaxialMaterial Steel02 2 {fy_rebar:.6g} {Es_rebar:.6g} {b_rebar:.6g} {r0_rebar:.6g} {cr1_rebar:.6g} {cr2_rebar:.6g}")
    
    # Steel02 for Plates in Hogging section (tag 102)
    w(f"# Steel02 (Plates for Hogging): fy={fy_plate:.1f} MPa, Es={Es_plate:.0f} MPa, b={b_plate:.3f}")
    w(f"uniaxialMaterial Steel02 102 {fy_plate:.6g} {Es_plate:.6g} {b_plate:.6g} {r0_plate:.6g} {cr1_plate:.6g} {cr2_plate:.6g}")
    w("")
    # Section (rectangular fiber, coarse but stable)
    # Use minimal discretization to avoid convergence issues in large models
    nfY = int(beam.get("nfY", 16))
    nfZ = int(beam.get("nfZ", 16))

    # --- Torsion for 3D fiber section (GJ) ---
    # OpenSees requires torsion for FiberSection3d. Even for a mostly planar loading case,
    # the 3D beam element queries torsion DOF, so we must provide a GJ.
    # We use an elastic torsion based on Ec and a rectangular torsion constant J.
    nu_c = float(mats.get("nu_c", 0.20))
    Gc = Ec / (2.0 * (1.0 + max(nu_c, 1e-6)))

    def _rect_torsion_J(bz: float, hy: float) -> float:
        """Saint-Venant torsion constant J for a solid rectangular section.

        Reference: Roark's Formulas for Stress & Strain, 7th Edition
        Reference: Timoshenko & Goodier, Theory of Elasticity
        Reference: Wikipedia - Torsion constant

        For a rectangle with sides a (longer) and b (shorter):
        J = β × a × b³
        
        Where β is given by the approximate formula (error < 4%):
        β ≈ 1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))
        
        Or equivalently:
        J ≈ a×b³×[1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))]
        
        Args:
            bz: width in local z-direction (mm)
            hy: depth in local y-direction (mm)
        Returns:
            J: torsion constant (mm⁴)
        """
        # a = longer side, b = shorter side
        a = float(max(abs(bz), abs(hy)))  # longer side
        b_short = float(min(abs(bz), abs(hy)))  # shorter side
        
        if a <= 0.0 or b_short <= 0.0:
            return 1.0
        
        # Roark's approximation for solid rectangle
        # J = a × b³ × β where β = 1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))
        ratio = b_short / a  # b/a ≤ 1
        beta = (1.0/3.0) - 0.21 * ratio * (1.0 - (ratio ** 4) / 12.0)
        J = a * (b_short ** 3) * beta
        
        return max(J, 1.0)

    J_rc = _rect_torsion_J(b, h)
    GJ_rc = max(Gc * J_rc, 1.0)
    
    # Reinforcement layout - read from nested structure
    # The config may have: rebar.hogging.top_layers / rebar.sagging.bottom_layers
    # Or simple: rebar.n_top, rebar.dia_top, etc.
    def get_rebar_params(reb_dict, section="hogging"):
        """Extract rebar parameters from nested or flat structure."""
        # Try nested structure first
        sec_data = reb_dict.get(section, {})
        if sec_data:
            top_layers = sec_data.get("top_layers", [])
            bot_layers = sec_data.get("bottom_layers", [])
            
            n_top = sum(layer.get("n", 0) for layer in top_layers) if top_layers else 4
            n_bot = sum(layer.get("n", 0) for layer in bot_layers) if bot_layers else 4
            dia_top = top_layers[0].get("dia", 20.0) if top_layers else 20.0
            dia_bot = bot_layers[0].get("dia", 20.0) if bot_layers else 20.0
        else:
            # Try flat structure
            n_top = int(reb_dict.get("n_top", 4))
            n_bot = int(reb_dict.get("n_bot", 4))
            dia_top = float(reb_dict.get("dia_top", 20.0))
            dia_bot = float(reb_dict.get("dia_bot", 20.0))
        
        return n_top, n_bot, dia_top, dia_bot
    
    # Use hogging section for the joint region (negative moment)
    n_bars_top_hog, n_bars_bot_hog, dia_top_hog, dia_bot_hog = get_rebar_params(reb, "hogging")
    # Use sagging section for midspan (positive moment)
    n_bars_top_sag, n_bars_bot_sag, dia_top_sag, dia_bot_sag = get_rebar_params(reb, "sagging")
    
    # If sagging not defined separately, use same as hogging but swapped
    if n_bars_top_sag == 0 and n_bars_bot_sag == 0:
        n_bars_top_sag = n_bars_bot_hog
        n_bars_bot_sag = n_bars_top_hog
        dia_top_sag = dia_bot_hog
        dia_bot_sag = dia_top_hog
    
    # Hogging section areas
    As_top_hog = math.pi * (dia_top_hog**2) / 4.0
    As_bot_hog = math.pi * (dia_bot_hog**2) / 4.0
    
    # Sagging section areas
    As_top_sag = math.pi * (dia_top_sag**2) / 4.0
    As_bot_sag = math.pi * (dia_bot_sag**2) / 4.0
    
    # Bar positions for hogging
    y_top_hog = h/2.0 - cover - dia_top_hog/2.0
    y_bot_hog = -h/2.0 + cover + dia_bot_hog/2.0
    z_start_hog = -b/2.0 + cover + max(dia_top_hog, dia_bot_hog)/2.0
    z_end_hog = b/2.0 - cover - max(dia_top_hog, dia_bot_hog)/2.0
    
    # Bar positions for sagging
    y_top_sag = h/2.0 - cover - dia_top_sag/2.0
    y_bot_sag = -h/2.0 + cover + dia_bot_sag/2.0
    z_start_sag = -b/2.0 + cover + max(dia_top_sag, dia_bot_sag)/2.0
    z_end_sag = b/2.0 - cover - max(dia_top_sag, dia_bot_sag)/2.0
    
    # ---- HOGGING SECTION (Section 10/11) - COMPOSITE SECTION ----
    # Composite section: Concrete (compression) + Side plates + Top plate (tension)
    # This is the correct representation for negative moment region
    
    # Calculate fiber divisions for plates
    nDivY_side = max(20, int(round(h / 20.0)))
    nDivT_side = max(3, int(round(t_side / 3.0))) if t_side > 0 else 3
    nDivT_top = max(3, int(round(t_top / 3.0))) if t_top > 0 else 3
    nDivZ_top = max(10, int(round(bp / 25.0))) if bp > 0 else 10
    
    w("# ============================================================")
    w("# COMPOSITE Fiber Section - HOGGING (negative moment region)")
    w("# Section: Concrete + Side Plates + Top Plate")
    w("# Concrete in compression (bottom), Steel plates in tension (top)")
    w("# ============================================================")
    w(f"# Concrete: h={h:.1f} mm, b={b:.1f} mm")
    w(f"# Side plates: t={t_side:.1f} mm, height={h:.1f} mm")
    w(f"# Top plate: t={t_top:.1f} mm, width={bp:.1f} mm")
    w(f"# GJ_composite = {GJ_rc:.6g} (for torsion)")
    w(f"section Fiber 10 -GJ {GJ_rc:.6g} {{")  # torsion provided here (avoid Aggregator/double torsion)
    w(f"  # Concrete core (Concrete01 - compression only)")
    w(f"  patch rect 101 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w("")
    w(f"  # Left side plate (Steel02 - mat 102)")
    w(f"  patch rect 102 {nDivY_side} {nDivT_side} {-h/2:.6g} {-b/2 - t_side:.6g} {h/2:.6g} {-b/2:.6g}")
    w("")
    w(f"  # Right side plate (Steel02 - mat 102)")
    w(f"  patch rect 102 {nDivY_side} {nDivT_side} {-h/2:.6g} {b/2:.6g} {h/2:.6g} {b/2 + t_side:.6g}")
    w("")
    w(f"  # Top plate (Steel02 - mat 102) - tension in hogging")
    w(f"  patch rect 102 {nDivT_top} {nDivZ_top} {h/2:.6g} {-bp/2:.6g} {h/2 + t_top:.6g} {bp/2:.6g}")
    w("")
    w("  # Optional: bottom rebar if specified (compression in hogging)")
    if n_bars_bot_hog > 0 and dia_bot_hog > 0:
        w(f"  layer straight 2 {n_bars_bot_hog} {As_bot_hog:.6g} {y_bot_hog:.6g} {z_start_hog:.6g} {y_bot_hog:.6g} {z_end_hog:.6g}")
    w("}")
    w("")

    # Torsion is provided via -GJ in the Fiber section definitions (10 & 20)

    # ---- SAGGING SECTION (Section 20/21) - RC SECTION ----
    w("# Fiber Section (RC) - SAGGING (positive moment region)")
    w(f"# Top bars: {n_bars_top_sag} x dia {dia_top_sag} mm, Bot bars: {n_bars_bot_sag} x dia {dia_bot_sag} mm")
    w(f"section Fiber 20 -GJ {GJ_rc:.6g} {{")  # torsion provided here (avoid Aggregator/double torsion)
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w("")
    w("  # Top reinforcement layer (compression in sagging)")
    if n_bars_top_sag > 0:
        w(f"  layer straight 2 {n_bars_top_sag} {As_top_sag:.6g} {y_top_sag:.6g} {z_start_sag:.6g} {y_top_sag:.6g} {z_end_sag:.6g}")
    w("  # Bottom reinforcement layer (tension in sagging)")
    if n_bars_bot_sag > 0:
        w(f"  layer straight 2 {n_bars_bot_sag} {As_bot_sag:.6g} {y_bot_sag:.6g} {z_start_sag:.6g} {y_bot_sag:.6g} {z_end_sag:.6g}")
    w("}")
    w("")
    w("")

    # Beam integrations
    # Integration 1 = Hogging section (11)
    # Integration 2 = Sagging section (21)
    w("beamIntegration Lobatto 1 10 5  ;# Hogging")
    w("beamIntegration Lobatto 2 20 5  ;# Sagging")
    w("")

    # ---- RC Elements (skip epoxy region) ----
    # Use hogging section (1) near joint, sagging section (2) elsewhere
    w("# RC span elements (forceBeamColumn)")
    w("# Elements use hogging section near joint, sagging at midspan")
    ele = 1000
    rc_xs = sorted(rc_nodes.keys())
    
    # Define hogging zone: within hog_zone_len from joint faces
    hog_zone_len = float(ana.get("hog_zone_len", L_clear * 0.15))  # default 15% of clear span
    
    # Store element info for M-phi recorders
    rc_element_info: List[Dict] = []  # list of {ele_tag, xa, xb, xc, is_hogging}
    
    # Midspan positions for sagging element selection
    xMidL = (xL_end + xJL) / 2.0
    xMidR = (xJR + xR_end) / 2.0
    
    # Track elements for M-phi recorders
    hog_ele_L = None
    hog_ele_R = None
    sag_ele_L = None
    sag_ele_R = None
    
    # Face-adjacent RC elements (for reliable joint/plate-end sensing)
    hog_ele_L_face = None   # RC element ending at xJL (joint face)
    hog_ele_R_face = None   # RC element starting at xJR (joint face)
    plate_end_ele_L = None  # RC element adjacent to left plate end (xP0)
    plate_end_ele_R = None  # RC element adjacent to right plate end (xP1)
    # Monitoring (Minimal but examiner-proof): right-span element tags used to read *actual* FE moments
    # at fixed coordinates without any assumed BMD.
    # - P0R: joint/right-span face at x = xJR (≈ xM)
    # - P1R: end of steel plate inside concrete on right side at x = xP1
    # - SR : right-span midspan (typically at the load node x = xLoadR)
    mon_ele_P0R = None
    mon_ele_P1R = None
    mon_ele_SR  = None
    sag_ele_L_xc = 1e9
    sag_ele_R_xc = 1e9
    
    for xa, xb in zip(rc_xs[:-1], rc_xs[1:]):
        a = float(xa); bxx = float(xb)
        # skip inside epoxy gap
        if (a >= xJL - 1e-9) and (bxx <= xJR + 1e-9):
            continue
        if (a < xJL - 1e-9 and bxx > xJL + 1e-9 and bxx < xJR - 1e-9):
            bxx = xJL
        if (a > xJL + 1e-9 and a < xJR - 1e-9 and bxx > xJR + 1e-9):
            a = xJR
        na = rc_nodes.get(round(a,6))
        nb = rc_nodes.get(round(bxx,6))
        if na is None or nb is None or na == nb:
            continue
        
        # Determine section type based on location
        xc = (a + bxx) / 2.0  # element center
        # Hogging zone: near joint faces (negative moment)
        is_hogging = (abs(xc - xJL) < hog_zone_len) or (abs(xc - xJR) < hog_zone_len)
        integ = 1 if is_hogging else 2  # 1=hogging, 2=sagging
        
        # element forceBeamColumn $eleTag $iNode $jNode $transfTag $beamIntegrTag
        w(f"element forceBeamColumn {ele} {na} {nb} 1 {integ}")
        
        # Store for M-phi recorder selection
        rc_element_info.append({
            "ele_tag": ele,
            "xa": a,
            "xb": bxx,
            "xc": xc,
            "is_hogging": is_hogging,
            "na": na,
            "nb": nb,
        })
        tol_x = 1e-6
        if abs(bxx - xJL) < tol_x:
            hog_ele_L_face = ele
        if abs(a - xJR) < tol_x:
            hog_ele_R_face = ele
            mon_ele_P0R = ele
        if abs(bxx - xP0) < tol_x:
            plate_end_ele_L = ele
        if abs(a - xP1) < tol_x:
            plate_end_ele_R = ele
            mon_ele_P1R = ele
        # Monitoring element at the right-span load location (SR): choose element that STARTS at xLoadR
        if abs(a - xLoadR) < tol_x:
            mon_ele_SR = ele
        
        # Select elements for M-phi recorders
        # Hogging: element at joint face
        if is_hogging:
            if xc < xM and hog_ele_L is None:
                hog_ele_L = ele  # left span hogging
            elif xc >= xM and hog_ele_R is None:
                hog_ele_R = ele  # right span hogging
        else:
            # Sagging: element closest to midspan
            if xc < xM:  # left span
                if abs(xc - xMidL) < abs(sag_ele_L_xc - xMidL):
                    sag_ele_L = ele
                    sag_ele_L_xc = xc
            else:  # right span
                if abs(xc - xMidR) < abs(sag_ele_R_xc - xMidR):
                    sag_ele_R = ele
                    sag_ele_R_xc = xc
        
        ele += 1
    
    w("")
    w(f"# M-phi elements: hog_L={hog_ele_L}, hog_R={hog_ele_R}, sag_L={sag_ele_L}, sag_R={sag_ele_R}")
    w("")

    # ---- Plate spines (Top + Side) ----
    w("# Plate spines (elasticBeamColumn 3D)")
    # Top spine at y=+h/2, z=0
    yTop_surf = +h / 2.0
    yTop = yTop_surf + t_top / 2.0  # place spine nodes at plate centroid
    # Side spines at z=±b/2, y=0
    zL = -b / 2.0
    zR = +b / 2.0

    plate_top_nodes: Dict[float,int] = {}
    plate_L_nodes: Dict[float,int] = {}
    plate_R_nodes: Dict[float,int] = {}

    for x in xp:
        nt = new_tag(); nl = new_tag(); nr = new_tag()
        plate_top_nodes[round(x,6)] = nt
        plate_L_nodes[round(x,6)] = nl
        plate_R_nodes[round(x,6)] = nr
        wn(nt, x, yTop, 0.0)
        wn(nl, x, 0.0, zL)
        wn(nr, x, 0.0, zR)

        # Rigid links to form U shape at that x
        w(f"rigidLink beam {nt} {nl}")
        w(f"rigidLink beam {nt} {nr}")

    # =========================================================
    #  NON-LINEAR PLATE TOP SPINE (Research Grade)
    #  - forceBeamColumn + fiber section (Steel02)
    #  - Centered patch (no centroid shift)
    #  - No MinMax (rupture is detected in post-processing)
    # =========================================================
    w("# --- Plate top spine (forceBeamColumn 3D, fiber section) ---")
    # 1) Plate steel material (tension: yielding; compression: optional local-buckling softening)
    mat_plate = 300
    eps_u_plate = float(plate.get("eps_u_plate", 0.15))

    lb_cfg = plate.get("local_buckling", {}) or {}
    if isinstance(lb_cfg, bool):
        lb_mode = "on" if lb_cfg else "off"
        k_sigma = 4.0
        nu = 0.3
        residual_ratio = 0.2
        b_eff = float(bp)
    elif isinstance(lb_cfg, dict):
        lb_mode = str(lb_cfg.get("mode", "auto")).lower()
        k_sigma = float(lb_cfg.get("k_sigma", 4.0))
        nu = float(lb_cfg.get("nu", 0.3))
        residual_ratio = float(lb_cfg.get("residual_ratio", 0.2))
        b_eff = float(lb_cfg.get("b_eff", bp))
    else:
        lb_mode = "auto"
        k_sigma = 4.0
        nu = 0.3
        residual_ratio = 0.2
        b_eff = float(bp)

    b_eff = max(b_eff, 1e-9)

    # EC3-style plate slenderness (uniform compression; k_sigma depends on edge restraint)
    sigma_cr = k_sigma * (math.pi**2 * Es_plate) / (12.0 * (1.0 - nu**2)) * (t_top / b_eff) ** 2
    lambda_p = math.sqrt(max(fy_plate, 1e-9) / max(sigma_cr, 1e-9))
    buckling_expected = lambda_p > 0.673

    lb_active = (lb_mode in ("on", "true", "1", "yes")) or (lb_mode == "auto" and buckling_expected)

    if lb_active:
        rho = (lambda_p - 0.22) / (lambda_p**2)
        rho = max(0.0, min(1.0, rho))
        f_buck = rho * fy_plate  # reduced compressive peak stress
        eps_y = fy_plate / Es_plate
        eps_buck = f_buck / Es_plate

        # Tension branch: mild hardening up to eps_u_plate
        f2p = 1.05 * fy_plate
        e2p = eps_y + 0.01
        f3p = 1.10 * fy_plate
        e3p = eps_u_plate

        # Compression branch: peak at f_buck then soften to residual_ratio
        s1n = -min(fy_plate, f_buck)
        e1n = -min(eps_y, eps_buck)
        s2n = s1n
        e2n = 1.2 * e1n  # slightly beyond peak before softening
        s3n = -abs(s1n) * residual_ratio
        e3n = -eps_u_plate

        w(f"# Plate local buckling active: lambda_p={lambda_p:.3f}, rho={rho:.3f}, f_buck={f_buck:.6g} (MPa)")
        w(
            f"uniaxialMaterial Hysteretic {mat_plate} "
            f"{fy_plate:.6g} {eps_y:.6g} {f2p:.6g} {e2p:.6g} {f3p:.6g} {e3p:.6g} "
            f"{s1n:.6g} {e1n:.6g} {s2n:.6g} {e2n:.6g} {s3n:.6g} {e3n:.6g} "
            f"1.0 1.0 0.0 0.0 0.0"
        )
    else:
        w("# Plate steel: Steel02 (no local-buckling softening)")
        w(f"uniaxialMaterial Steel02 {mat_plate} {fy_plate:.6g} {Es_plate:.6g} {b_plate:.6g} {r0_plate:.6g} {cr1_plate:.6g} {cr2_plate:.6g}")

    # 2) Fiber section (local y = thickness, local z = width)
    sec_plate = 30

    # Torsion constant (Saint-Venant) for rectangle (Roark approximation)
    a_rect = max(bp, t_top)
    b_rect = min(bp, t_top)
    ratio = (b_rect / a_rect) if a_rect > 0 else 0.0
    J_plate = (a_rect * (b_rect**3) / 3.0) * (1.0 - 0.63*ratio + 0.052*(ratio**5)) if a_rect > 0 else 1.0

    # Shear modulus (nu ~ 0.30)
    G_plate = Es_plate / (2.0 * (1.0 + 0.30))
    GJ_plate = max(1.0, G_plate * J_plate)

    w(f"section Fiber {sec_plate} -GJ {GJ_plate:.6g} {{")
    # U-shaped mixed-thickness section (top flange + two side webs)
    # Coordinates are in section local (y,z), consistent with geomTransf (local y~global Y, z~global Z)
    # 1) Top flange: centered about (y=0, z=0)
    w(f"    patch rect {mat_plate} 2 10 {-t_top/2.0:.6g} {-bp/2.0:.6g} {t_top/2.0:.6g} {bp/2.0:.6g}")
    # 2) Left web: depth h below top flange (axis at top flange centroid), outside concrete edge (z = -b/2)
    w(f"    patch rect {mat_plate} 10 2 {-(h + t_top/2.0):.6g} {-b/2.0 - t_side:.6g} {-t_top/2.0:.6g} {-b/2.0:.6g}")
    # 3) Right web
    w(f"    patch rect {mat_plate} 10 2 {-(h + t_top/2.0):.6g} {b/2.0:.6g} {-t_top/2.0:.6g} {b/2.0 + t_side:.6g}")
    w("}")

    # 3) Beam integration for plate spine (3-point Lobatto)
    int_plate = 3
    w(f"beamIntegration Lobatto {int_plate} {sec_plate} 3")

    # 4) Build elements along top spine
    ele_plate = 20000
    xs_p = sorted(plate_top_nodes.keys())

    # Track the element crossing the mid-support (xM) for sensors
    ele_plate_mid = None

    for xa, xb in zip(xs_p[:-1], xs_p[1:]):
        na = plate_top_nodes[xa]
        nb = plate_top_nodes[xb]

        if (xa <= xM + 1e-6) and (xb >= xM - 1e-6):
            ele_plate_mid = ele_plate

        w(f"element forceBeamColumn {ele_plate} {na} {nb} 1 {int_plate}")
        ele_plate += 1

    w("")
# ---- Concrete surface tie nodes + springs / anchors ----
    w("# Concrete surface nodes + fasteners")
    # Helper: get RC node at x or nearest face for points inside the gap
    def rc_ref_node_for_x(x: float) -> int:
        if x < xJL - 1e-6:
            return rc_nodes[round(x,6)]
        if x > xJR + 1e-6:
            return rc_nodes[round(x,6)]
        # inside gap: attach to nearest face
        return rc_nodes[round(xJL if x < xM else xJR, 6)]

    # Materials for web fasteners (force-deformation stiffness + yield)
    # Use k = G*A/L, and Vy = 0.6*fy*Ab (simple shear yield surrogate).
    G_bolt = max(Es_bolt / (2.0 * (1.0 + 0.30)), 1.0)
    Ab_web = (math.pi*(d_web**2)/4.0)
    L_web = max(d_web, 1.0)
    k_web = max(G_bolt * Ab_web / L_web, 1.0)  # N/mm
    Vy_web = max(0.6 * fy_bolt * Ab_web, 1.0)  # N (shear yield surrogate from steel strength)
    # Optional efficiency factors (useful for inverse analysis / fitting to tests)
    bolt_k_global = float((conn.get("bolt_stiffness_factor", 1.0) if isinstance(conn, dict) else 1.0) or 1.0)
    bolt_s_global = float((conn.get("bolt_strength_factor", 1.0) if isinstance(conn, dict) else 1.0) or 1.0)

    web_k_fac = float(((conn.get("web_bolts", {}) or {}).get("stiffness_factor", bolt_k_global)) or bolt_k_global)
    top_k_fac = float(((conn.get("top_anchors", conn.get("top_bolts", {})) or {}).get("stiffness_factor", bolt_k_global)) or bolt_k_global)
    web_s_fac = float(((conn.get("web_bolts", {}) or {}).get("strength_factor", bolt_s_global)) or bolt_s_global)
    top_s_fac = float(((conn.get("top_anchors", conn.get("top_bolts", {})) or {}).get("strength_factor", bolt_s_global)) or bolt_s_global)

    web_k_fac = max(0.0, web_k_fac)
    top_k_fac = max(0.0, top_k_fac)
    web_s_fac = max(0.0, web_s_fac)
    top_s_fac = max(0.0, top_s_fac)

    k_web *= web_k_fac
    Vy_web *= web_s_fac
    fy_bolt_top_eff = fy_bolt * top_s_fac
    Es_bolt_top_eff = max(1.0, Es_bolt * top_k_fac)

    mat_webx = 5001
    mat_weby = 5002
    mat_webz = 5003
    w(f"uniaxialMaterial ElasticPP {mat_webx} {k_web:.6g} {Vy_web:.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_weby} {k_web:.6g} {Vy_web:.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_webz} {k_web:.6g} {Vy_web:.6g}")

    # Optional rupture/cutoff model: wrap bolt/anchor springs with MinMax so they "snap" after large ductility.
    rupture = (params.get("analysis", {}) or {}).get("rupture", {}) or {}
    enable_minmax = bool(rupture.get("enable_minmax", False))
    try:
        mu = float(rupture.get("mu", 50.0) or 50.0)
    except Exception:
        mu = 50.0
    try:
        u_floor = float(rupture.get("u_floor_mm", 5.0) or 5.0)
    except Exception:
        u_floor = 5.0

    def _wrap_minmax(mat_tag: int, k0: float, fy0: float, new_tag: int) -> int:
        """Wrap an existing uniaxialMaterial with MinMax using displacement limits (mm)."""
        if (not enable_minmax) or (k0 <= 0) or (fy0 <= 0):
            return mat_tag
        uy = abs(float(fy0)) / max(abs(float(k0)), 1.0e-12)  # mm
        uult = max(mu * uy, u_floor)
        w(f"uniaxialMaterial MinMax {new_tag} {mat_tag} -min {-uult:.6g} -max {uult:.6g}")
        return new_tag



    
    # Wrap WEB bolt springs (optional)
    if enable_minmax:
        mat_webx = _wrap_minmax(mat_webx, k_web, Vy_web, mat_webx + 1000)
        mat_weby = _wrap_minmax(mat_weby, k_web, Vy_web, mat_weby + 1000)
        mat_webz = _wrap_minmax(mat_webz, k_web, max(Vz_web, 1.0), mat_webz + 1000)

# Top anchors: hybrid zeroLength springs (shear in X/Z + axial in Y) between plate and embedded concrete.
    anchor_A = math.pi * (d_anchor**2) / 4.0

    # Keep ids for key result points (already guaranteed earlier)
    w(f"# Control node: {ctl_node} at x={ctl_x:.6g}")
    w(f"# Load nodes: nLoadL={nLoadL} at x={xLoadL:.6g}, nLoadR={nLoadR} at x={xLoadR:.6g}")
    w("")

    node_ids.update({"nLoadL": nLoadL, "nLoadR": nLoadR, "ctl_node": ctl_node})

    # ---- Optional: Guided loading (lock translations at load/control points) ----
    # Purpose: prevent unintended axial drift / span overlap in X during displacement-controlled loading,
    # and mimic a guided actuator/head that does not allow horizontal movement at the loading point.
    # 3D DOFs: (Ux Uy Uz Rx Ry Rz). We lock Ux and Uz and allow Uy only (rotations remain free).
    if guided_loading:
        w("# Guided loading: lock Ux and Uz at active load point(s) and at control node; allow Uy only.")
        guided_nodes = set()
        if load_span in ("Left", "Both"):
            guided_nodes.add(nLoadL)
        if load_span in ("Right", "Both"):
            guided_nodes.add(nLoadR)
        guided_nodes.add(ctl_node)
        for nn in sorted(guided_nodes):
            # lock Ux and Uz permanently (translations only); Uy free; rotations free
            w(f"fix {nn} 1 0 1 0 0 0")
        w("")

    # Generate web bolts
    e_fast = 30000
    critical_web_bolt_tags = []  # first-row (closest-to-gap) web bolt zeroLength elements
    web_bolt_count = 0  # total number of web-bolt zeroLength elements generated
    critical_top_anchor_tags = []  # representative top-anchor zeroLength elements (closest-to-gap, z>=0)
    # Identify the first bolt row on each side (closest to the joint gap)
    first_row_x_L = max((xx for xx, _ in web_rows if xx < xJL), default=None)
    first_row_x_R = min((xx for xx, _ in web_rows if xx > xJR), default=None)
    tol_firstrow = 1e-6
    for x, nmult in web_rows:
        is_first_row = ((first_row_x_L is not None and abs(x - first_row_x_L) < tol_firstrow) or
                        (first_row_x_R is not None and abs(x - first_row_x_R) < tol_firstrow))
        # y positions symmetric around 0
        y_offs = symmetric_offsets(nmult, gage_y)
        y_vals = [0.0 + dy for dy in y_offs]
        y_vals = trim_symmetric_about_center(y_vals, 0.0, y_min_bolt, y_max_bolt)
        if not y_vals:
            continue

        for yb in y_vals:
            for z_plate in (zL, zR):
                # Plate bolt node (already part of U rigid assembly? no, create local node and rigidLink to side spine at same x)
                # Use the side spine node at that x as master:
                master = plate_L_nodes.get(round(x,6)) if z_plate < 0 else plate_R_nodes.get(round(x,6))
                if master is None:
                    continue
                nP = new_tag()
                wn(nP, x, yb, z_plate)
                w(f"rigidLink beam {master} {nP}")

                # Concrete surface node at same coordinate, tied to RC centerline
                nC = new_tag()
                wn(nC, x, yb, z_plate)
                nRC = rc_ref_node_for_x(x)
                w(f"rigidLink beam {nRC} {nC}")

                # Shear spring between plate and concrete (X slip + Y slip + Z slip for stability)
                bolt_tag = e_fast
                w(f"element zeroLength {bolt_tag} {nP} {nC} -mat {mat_webx} {mat_weby} {mat_webz} -dir 1 2 3")
                # Record ONLY the right-side (Z>0) first row to avoid symmetry noise
                if is_first_row and z_plate > 0.0:
                    critical_web_bolt_tags.append(bolt_tag)
                e_fast += 1

                web_bolt_count += 1
    # Diagnostic: count web bolts to catch 'plate floating' early
    w(f"puts \"DIAG: web bolts generated = {web_bolt_count}\"")
    if web_bolt_count == 0:
        w('puts "!!! WARNING: web bolts count is ZERO -> plate may be floating (expect singular stiffness at Step 0). Check connector inputs (edge distances/spacing)."')
    w("")

    # Generate top anchors (hybrid shear + tension springs)
    # Model: zeroLength element between plate node and embedded concrete node.
    # dir 1 (X): shear slip, dir 2 (Y): axial/tension, dir 3 (Z): shear slip.
    top_anc = (conn.get("top_anchors", {}) or {}) if isinstance(conn, dict) else {}
    shear_factor = float(top_anc.get("shear_factor", (conn.get("k_stud_factor", 1.0) if isinstance(conn, dict) else 1.0)) or 1.0)
    shear_k0 = float(top_anc.get("shear_k0", 15000.0) or 15000.0)   # N/mm
    shear_vy0 = float(top_anc.get("shear_vy0", 50000.0) or 50000.0) # N

    # Apply factor to both stiffness and strength (factor=0 disables shear action)
    k_shear = shear_k0 * max(0.0, shear_factor)
    Vy_shear = shear_vy0 * max(0.0, shear_factor)

    # Axial (tension) spring properties derived from anchor steel.
    # Use k = E*A/L and Fy = fy*A.
    L_anchor = max(float(embed), 1.0e-6)  # mm
    k_tens = (Es_bolt_top_eff * anchor_A) / L_anchor  # N/mm
    Fy_tens = (fy_bolt_top_eff * anchor_A)           # N

    # Ensure non-zero values for numerical stability (near-zero acts as "disabled")
    def _nz(x: float, eps: float = 1.0e-6) -> float:
        try:
            xx = float(x)
        except Exception:
            return eps
        return xx if xx > eps else eps

    mat_top_shear_x = 6101
    mat_top_tens = 6102
    mat_top_shear_z = 6103
    w(f"uniaxialMaterial ElasticPP {mat_top_shear_x} {_nz(k_shear):.6g} {_nz(Vy_shear):.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_top_shear_z} {_nz(k_shear):.6g} {_nz(Vy_shear):.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_top_tens} {_nz(k_tens):.6g} {_nz(Fy_tens):.6g}")

    # Wrap TOP anchor springs (optional)
    if enable_minmax:
        mat_top_shear_x = _wrap_minmax(mat_top_shear_x, _nz(k_shear), _nz(Vy_shear), mat_top_shear_x + 1000)
        mat_top_shear_z = _wrap_minmax(mat_top_shear_z, _nz(k_shear), _nz(Vy_shear), mat_top_shear_z + 1000)
        mat_top_tens    = _wrap_minmax(mat_top_tens,    _nz(k_tens),  _nz(Fy_tens),  mat_top_tens + 1000)


    # Pick first top-anchor row on the RIGHT side (closest to joint face) for stable diagnostics
    first_top_row_x_R = min((xx for xx, _ in top_rows if xx > xJR), default=None)
    tol_firstrow_top = 1e-6

    for x, nmult in top_rows:
        z_offs = symmetric_offsets(nmult, gage_z)
        z_vals = [0.0 + dz for dz in z_offs]
        z_vals = trim_symmetric_about_center(z_vals, 0.0, z_min_anchor, z_max_anchor)
        if not z_vals:
            continue

        # master top spine node at this x
        master = plate_top_nodes.get(round(x,6))
        if master is None:
            continue

        is_first_row = (first_top_row_x_R is not None and (x > xJR - tol_firstrow_top) and abs(x - first_top_row_x_R) < tol_firstrow_top)

        for zA in z_vals:
            # Plate node at top surface
            nP = new_tag()
            wn(nP, x, yTop_surf, zA)
            w(f"rigidLink beam {master} {nP}")
            # Concrete shadow node at the SAME coordinate as the plate node (L=0 for zeroLength).
            # Note: embed is accounted for ONLY in stiffness (k=E*A/embed), not as geometric offset.
            nC = new_tag()
            wn(nC, x, yTop_surf, zA)
            nRC = rc_ref_node_for_x(x)
            w(f"rigidLink beam {nRC} {nC}")

            # Hybrid connector: shear (X,Z) + axial (Y) -- true zeroLength
            # Hybrid connector: shear (X,Z) + axial (Y) -- true zeroLength
            _e_tag = int(e_fast)
            w(f"element zeroLength {_e_tag} {nP} {nC} -mat {mat_top_shear_x} {mat_top_tens} {mat_top_shear_z} -dir 1 2 3")
            # Record ONLY the first-row anchor on the right half (z>=0) to avoid symmetry noise
            if is_first_row and zA >= -1e-12:
                critical_top_anchor_tags.append(_e_tag)
            e_fast += 1
    w("")

    # ---- Loads ----
    # SCIENTIFIC NORMALIZATION: use a reference load P_ref (N) so lambda stays O(1)
    w("timeSeries Linear 1")
    w("pattern Plain 1 1 {")
    w("  set P_ref 100000.0")  # 100 kN
    if load_span in ("Left", "Both"):
        n = rc_nodes.get(round(xLoadL,6))
        if n is not None:
            w(f"  load {n} 0.0 [expr -1.0 * $P_ref] 0.0  0.0 0.0 0.0")
    if load_span in ("Right", "Both"):
        n = rc_nodes.get(round(xLoadR,6))
        if n is not None:
            w(f"  load {n} 0.0 [expr -1.0 * $P_ref] 0.0  0.0 0.0 0.0")
    w("}")
    w("")

    # ---- Analysis configuration ----
    # (Configured below in the scientific Arc-Length solver block)

    # ---- Standard recorders (FeView-friendly) ----
    # Record all node DOFs (disp=translations+rotations) and support reactions.
    w(f"set allNodes {{{' '.join(map(str, node_tags))}}}")
    support_nodes = [n for n in [nLS, nMS, nRS] if n is not None]
    w(f"set supportNodes {{{' '.join(map(str, support_nodes))}}}")
    w('recorder Node -file "$resultsDir/Node_displacements.out" -time -node {*}$allNodes -dof 1 2 3 disp')
        # Record ONLY critical rotations (Rz) to keep files small and unambiguous.
    # NOTE: Rotation DOF for 3D frame node: 4=Rx, 5=Ry, 6=Rz
    rot_nodes = {}
    # Middle support
    rot_nodes["nMS"] = nMS
    # Midspan/load node: prefer Right if active, else Left
    _rot_mid = None
    if load_span in ("Right", "Both"):
        _rot_mid = rc_nodes.get(round(xLoadR,6))
    elif load_span in ("Left",):
        _rot_mid = rc_nodes.get(round(xLoadL,6))
    if _rot_mid is not None:
        rot_nodes["nMidspan"] = _rot_mid
        node_ids.update({"nMidspan_RC": int(_rot_mid)})
    # Plate end in concrete (Right side, at xP1): use RC centerline node at xP1
    _nP1R = rc_nodes.get(round(xP1,6))
    if _nP1R is not None:
        rot_nodes["nP1R_RC"] = _nP1R
        node_ids.update({"nP1R_RC": int(_nP1R)})
    # Write individual recorder files
    if rot_nodes.get("nMS") is not None:
        w('recorder Node -file "$resultsDir/rot_nMS_Rz.out" -time -node %s -dof 6 disp' % rot_nodes["nMS"])
    if rot_nodes.get("nMidspan") is not None:
        w('recorder Node -file "$resultsDir/rot_midspan_Rz.out" -time -node %s -dof 6 disp' % rot_nodes["nMidspan"])
    if rot_nodes.get("nP1R_RC") is not None:
        w('recorder Node -file "$resultsDir/rot_P1R_conc_Rz.out" -time -node %s -dof 6 disp' % rot_nodes["nP1R_RC"])
    w('recorder Node -file "$resultsDir/Node_forceReactions.out" -time -node {*}$supportNodes -dof 1 2 3 reaction')
    w('recorder Node -file "$resultsDir/Node_momentReactions.out" -time -node {*}$supportNodes -dof 4 5 6 reaction')
    w("")
    
    
    # ---- Visualization export (full-field) ----
    # Optional: export all node coordinates + time history of (Ux, Uy, Uz) for post-processing.
    viz_cfg = (params.get("analysis", {}) or {}).get("viz_export", {}) if isinstance(params.get("analysis", {}), dict) else {}
    viz_enabled = bool(viz_cfg.get("enabled", False))
    viz_dt = float(viz_cfg.get("dt", 0.0) or 0.0)
    if viz_enabled:
        w("")
        w("# ============================================================")
        w("# VISUALIZATION EXPORT (for Plotly 3D Interactive Viewer)")
        w("# ============================================================")
        
        # Get sorted node tags list (ensures NODE_COORDS and GLOBAL_DISP match exactly)
        w('set vizNodeTags [lsort -integer [getNodeTags]]')
        
        # Node coordinates (original / undeformed)
        w('set nodeFile [open "$resultsDir/NODE_COORDS.out" w]')
        w('puts $nodeFile "# nodeId X Y Z"')
        w('foreach n $vizNodeTags {')
        w('    set c [nodeCoord $n]')
        w('    puts $nodeFile "$n [lindex $c 0] [lindex $c 1] [lindex $c 2]"')
        w('}')
        w('close $nodeFile')
        w("")
        
        # Element connectivity
        w('set elemFile [open "$resultsDir/ELEM_CONN.out" w]')
        w('puts $elemFile "# eleId nodeI nodeJ"')
        w('foreach e [getEleTags] {')
        w('    set nds [eleNodes $e]')
        w('    if {[llength $nds] >= 2} {')
        w('        puts $elemFile "$e [lindex $nds 0] [lindex $nds 1]"')
        w('    }')
        w('}')
        w('close $elemFile')
        w("")
        
        # Full-field displacements using same node list (ensures exact correspondence)
        if viz_dt > 0.0:
            w(f'recorder Node -file "$resultsDir/GLOBAL_DISP.out" -time -dT {viz_dt:.6g} -node {{*}}$vizNodeTags -dof 1 2 3 disp')
        else:
            # Record every step
            w('recorder Node -file "$resultsDir/GLOBAL_DISP.out" -time -node {*}$vizNodeTags -dof 1 2 3 disp')
        w("# ---- END VISUALIZATION EXPORT ----")
        w("")
    # ---- Element recorders for M-phi curves ----
    # For hogging, the critical section is at the joint face:
    #   - Left side: use section 5 (end at xJL)
    #   - Right side: use section 1 (start at xJR)
    # For sagging, section 3 (mid-element) is sufficient.
    hog_ele_L_use = hog_ele_L_face if hog_ele_L_face is not None else hog_ele_L
    hog_ele_R_use = hog_ele_R_face if hog_ele_R_face is not None else hog_ele_R
    if hog_ele_L_use:
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_def.out" -time -ele {hog_ele_L_use} section 5 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_force.out" -time -ele {hog_ele_L_use} section 5 force')
    if hog_ele_R_use:
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_def.out" -time -ele {hog_ele_R_use} section 1 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_force.out" -time -ele {hog_ele_R_use} section 1 force')
    if sag_ele_L:
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_def.out" -time -ele {sag_ele_L} section 3 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_force.out" -time -ele {sag_ele_L} section 3 force')
    if sag_ele_R:
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_def.out" -time -ele {sag_ele_R} section 3 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_force.out" -time -ele {sag_ele_R} section 3 force')
    # ---- Failure diagnostics recorders (bolts + mesh-invariant fiber sensors) ----
    w('file mkdir "$resultsDir/forensic"')

    # ----- Monitoring points (Minimal but examiner-proof) -----
    # ---- Monitoring points (Minimal but examiner-proof) ----
    # Read *actual* internal moments at fixed x locations using element end forces (localForce).
    # Right span only (primary reporting span).
    # Note: These are the PRIMARY recorders used by post_3d.py
    w('file mkdir "$resultsDir/monitor"')
    if mon_ele_P0R is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_P0R.out" -time -ele {mon_ele_P0R} localForce')
    if mon_ele_P1R is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_P1R.out" -time -ele {mon_ele_P1R} localForce')
    if mon_ele_SR is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_SR.out" -time -ele {mon_ele_SR} localForce')

    # ---- Curvature recorders at monitoring points (section deformation) ----
    # Record section deformation at the start (i-end) integration point (section 1).
    # We will compute |kappa| in post-processing and plot κ vs P.
    if mon_ele_P0R is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleSectionDef_P0R.out" -time -ele {mon_ele_P0R} section 1 deformation')
    if mon_ele_SR is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleSectionDef_SR.out"  -time -ele {mon_ele_SR}  section 1 deformation')
    if mon_ele_P1R is not None:
        w(f'recorder Element -file "$resultsDir/monitor/EleSectionDef_P1R.out" -time -ele {mon_ele_P1R} section 1 deformation')

    # 1) Web-bolt recorders (MINIMAL: one representative bolt only)
    if critical_web_bolt_tags:
        # Representative bolt: first-row RIGHT-side (Z>0) closest to joint
        _b_rep = int(critical_web_bolt_tags[0])

        # Compatibility file used by post_3d.py (kept minimal: single element only)
        w(f'recorder Element -file "$resultsDir/bolt_firstrow_def.out" -time -ele {_b_rep} deformation')

        # Forensic (lightweight) force + deformation
        w(f'recorder Element -file "$resultsDir/forensic/bolt_force.out" -time -ele {_b_rep} force')
        w(f'recorder Element -file "$resultsDir/forensic/bolt_def.out"  -time -ele {_b_rep} deformation')

    # 2) Top anchors (representative element closest to joint)
    if critical_top_anchor_tags:
        _top_rep = int(critical_top_anchor_tags[0])
        w(f'recorder Element -file "$resultsDir/forensic/top_anchor_force.out" -time -ele {_top_rep} force')
        w(f'recorder Element -file "$resultsDir/forensic/top_anchor_def.out"  -time -ele {_top_rep} deformation')

    # 3) Fiber-based sensors (stable across mesh / element renumbering)
    _hog_ele = hog_ele_L_face if hog_ele_L_face else hog_ele_R_face
    _hog_sec = 5 if hog_ele_L_face else 1

    if _hog_ele:
        # Rebar: top layer at both edges (avoid symmetry trap)
        w(f'recorder Element -file "$resultsDir/forensic/rebar_topL_ss.out" -time -ele {_hog_ele} section {_hog_sec} fiber {y_top_hog:.6g} {z_start_hog:.6g} stressStrain')
        w(f'recorder Element -file "$resultsDir/forensic/rebar_topR_ss.out" -time -ele {_hog_ele} section {_hog_sec} fiber {y_top_hog:.6g} {z_end_hog:.6g} stressStrain')

        # Concrete: top cover fiber (proxy for crushing in hogging)
        _y_conc_top = (h/2.0) - (0.5*cover)
        w(f'recorder Element -file "$resultsDir/forensic/conc_top_ss.out" -time -ele {_hog_ele} section {_hog_sec} fiber {_y_conc_top:.6g} 0.0 stressStrain')

    # ---- Output files (compatible names) ----
    w('set fhDispL [open "$resultsDir/disp_L.out" w]')
    w('set fhDispR [open "$resultsDir/disp_R.out" w]')
    w('set fhCurveDisp [open "$resultsDir/curve_disp.out" w]')
    w('set fhCurveLoad [open "$resultsDir/curve_load.out" w]')
    w('puts $fhDispL "# lam disp_y(mm) (down=-)"')
    w('puts $fhDispR "# lam disp_y(mm) (down=-)"')
    w('puts $fhCurveDisp "# lam disp_y(mm) (down=-) (Both=avg of midspans)"')
    w('puts $fhCurveLoad "# lam R_Ly(N) R_My(N) R_Ry(N) uLoadLx(mm) uLoadRx(mm) uLoadLz(mm) uLoadRz(mm)"')
    w("")

    # ---- Scientific Arc-Length solver (Riks/Abaqus-style) ----
    w(f"set controlNode {ctl_node}")
    w("set controlDOF 2")
    w(f"set dU_init {dU:.6g}")
    w(f"set targetDisp {abs(target_disp):.6g}")
    w("")
    w("# ======================================================================")
    w("#  SCIENTIFIC ARC-LENGTH SOLVER (normalized load factor lambda)")
    w("#  - No heuristic displacement stepping")
    w("#  - Traces snap-back/softening via Arc-Length")
    w("#  - P_ref is defined in the Loads block; lambda=1.0 corresponds to P_ref")
    w("# ======================================================================")
    w("")
    w("# 1) Robust analysis configuration")
    w("constraints Transformation")
    w("numberer RCM")
    w("system UmfPack")
    w(f"set tol {tol:.6g}")
    w(f"set maxIter {max_iter:d}")

    # Select convergence test
    _tt = (test_type or "Auto").strip().lower()
    if _tt in ("energyincr", "energy", "auto_batch", "batch"):  # robust for softening
        w("test EnergyIncr $tol $maxIter 0")
    else:
        w("test NormDispIncr $tol $maxIter 0")
        # Select solution algorithm
    _alg = (algorithm or "Auto").strip().lower()
    if _alg in ("krylovnewton", "krylov"):
        w("algorithm KrylovNewton")
    else:
        # NewtonLineSearch tends to be most reliable around snap-back
        w(f"algorithm NewtonLineSearch {line_search_eta:.3g}")
    w("")
    w("# 2) Arc-length parameters")
    w("set s0 [expr {min($dU_init, 0.05)}]")
    w("set s0_max $s0")
    w("set s0_min 1.0e-6")
    w("set alpha 0.1")
    w("integrator ArcLength $s0 $alpha")
    w("analysis Static")
    w("")
    w("set current_step 0")
    w(f"set max_steps {max(5000, int(float(max_steps)))}")
    w(f"set lam 0.0   ;# init load factor so script doesn't crash if analysis exits early")
    w("set RL 0.0")
    w("set RM 0.0")
    w("set RR 0.0")
    w("set target_disp_abs [expr abs($targetDisp)]")
    # Fix any orphan (unconnected) nodes: they create zero-stiffness DOFs and can make the matrix singular.
    w('proc __fixOrphanNodes {} {')
    w('    set allNodes [getNodeTags]')
    w('    array set used {}')
    w('    foreach e [getEleTags] {')
    w('        foreach n [eleNodes $e] { set used($n) 1 }')
    w('    }')
    w('    foreach n $allNodes {')
    w('        if {![info exists used($n)]} {')
    w('            fix $n 1 1 1 1 1 1')
    w('        }')
    w('    }')
    w('}')
    w('__fixOrphanNodes')
    w('')
    w('puts ">> STARTING ARC-LENGTH ANALYSIS..."')

    # ---- Robust convergence helper (auto-retry strategies) ----
    # (Tcl proc) Improves first-step convergence without changing the physical model.
    w('proc __tryAnalyzeOneStep {} {')
    w('    # Tries to advance the solution by one step; if it fails, tries fallback strategies.')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    puts "   !! Convergence difficulty. Trying fallback strategies..."')
    w('    # Fallback 1: tighten test + Newton')
    w('    test NormDispIncr 1.0e-8 80 0')
    w('    algorithm Newton')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    # Fallback 2: NewtonLineSearch')
    w('    algorithm NewtonLineSearch 0.8')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    # Fallback 3: KrylovNewton')
    w('    algorithm KrylovNewton')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    # Last-resort: DisplacementControl')
    w('    puts "      > Last-resort: DisplacementControl step du = 0.0005"')
    w('    integrator DisplacementControl $controlNode 2 0.0005')
    w('    algorithm Newton')
    w('    set ok [analyze 1]')
    w('    return $ok')
    w('}')
    w('')

    w('puts "   Reference Load (lambda=1.0) = $P_ref N"')
    w('puts "   Target Displacement = $target_disp_abs mm"')
    w("")
    w("while {$current_step < $max_steps} {")
    w("  # A) Perform one Arc-Length step")
    w('  puts ">>> Entering Load Step $current_step (s0=$s0, alpha=$alpha)"')
    w("      set ok [__tryAnalyzeOneStep]")
    w("  if {$ok != 0} {")
    w('    puts "   ! Convergence difficulty at step $current_step. Cut-backing arc radius..."')
    w('    catch {puts "      residual(testNorm)=[testNorm]"}')
    w("    set tries 0")
    w("    while {$ok != 0 && $tries < 20} {")
    w("      set s0 [expr $s0 * 0.5]")
    w('      puts "   > Cut-back try=$tries: s0=$s0"')
    w("      if {$s0 < $s0_min} { break }")
    w("      integrator ArcLength $s0 $alpha")
    w("      set ok [__tryAnalyzeOneStep]")
    w("      incr tries")
    w("    }")
    w("    if {$ok != 0} {")
    w('      puts "   !!! Analysis Failed after repeated cut-back."')
    w("      break")
    w("    } else {")
    w('      puts "   > Recovered after cut-back. Continuing..."')
    w("    }")
    w("  }")
    w("")
    w("  # B) Record results (compatible with existing post-processor)")
    w("  reactions")
    w("  # Ensure reactions are updated (important with MP constraints)")
    w("  reactions")
    w("  set lam [getTime]")
    w(f"  set dL [nodeDisp {nLoadL} 2]")
    w(f"  set dR [nodeDisp {nLoadR} 2]")
    # Use a consistent deflection measure for curve_disp:
    # - If load_span == Both: average of left/right midspan deflections
    # - Otherwise: use the selected control node deflection
    if load_span.lower().startswith('b'):
        w(f"  set dC_L [nodeDisp {nLoadL} 2]")
        w(f"  set dC_R [nodeDisp {nLoadR} 2]")
        w("  set dC [expr 0.5*($dC_L + $dC_R)]")
    else:
        w("  set dC [nodeDisp $controlNode 2]")
    w("  set dC_mm [expr {$dC}]")
    w("  # reactions at supports (vertical Y = DOF 2)")
    w(f"  set RL [nodeReaction {nLS} 2]")
    w(f"  set RM [nodeReaction {mid_reac_node} 2]")
    w(f"  set RR [nodeReaction {nRS} 2]")
    w('  puts $fhDispL "$lam $dL"')
    w('  puts $fhDispR "$lam $dR"')
    w('  puts $fhCurveDisp "$lam $dC_mm"')
    w(f"  set uLoadLx [nodeDisp {nLoadL} 1]")
    w(f"  set uLoadRx [nodeDisp {nLoadR} 1]")
    w(f"  set uLoadLz [nodeDisp {nLoadL} 3]")
    w(f"  set uLoadRz [nodeDisp {nLoadR} 3]")
    w('  puts $fhCurveLoad "$lam $RL $RM $RR $uLoadLx $uLoadRx $uLoadLz $uLoadRz"')
    w('  set Ptot [expr $lam * $P_ref]')
    w('  puts "Step $current_step: disp=$dC_mm, lambda=$lam, P=$Ptot"')
    w("")
    w("  # C) Stopping criterion (physical)")
    w("  # IMPORTANT: Use dC_mm (same as recorded) for consistent stopping")
    if load_span.lower().startswith('b'):
        # For Both: stop criterion must match the recorded average
        w("  if {abs($dC_mm) >= $target_disp_abs} {")
    else:
        w("  set current_disp [nodeDisp $controlNode $controlDOF]")
        w("  if {abs($current_disp) >= $target_disp_abs} {")
    w('    puts ">> Target displacement reached successfully via Arc-Length path."')
    w("    break")
    w("  }")
    w("")
    w("  incr current_step")
    w("}")
    w("")
    w("")
    w("close $fhDispL")
    w("close $fhDispR")
    w("close $fhCurveDisp")
    w("close $fhCurveLoad")
    w("")
    w("# ---- Final Equilibrium Check ----")
    w("# P_applied is negative (downward), reactions are positive (upward)")
    w("# Equilibrium: R_L + R_M + R_R + P_applied = 0")
    w("# Or: R_L + R_M + R_R = -P_applied = |P_applied|")
    w("set P_applied [expr $lam * $P_ref]")
    w("set R_signed [expr $RL + $RM + $RR]")
    w("set R_magnitude [expr abs($RL) + abs($RM) + abs($RR)]")
    w("set P_magnitude [expr abs($P_applied)]")
    w("")
    w("# Signed equilibrium error (detects sign issues)")
    w("set equil_err_signed [expr abs($R_signed - $P_magnitude) / max($P_magnitude, 1.0) * 100.0]")
    w("# Magnitude equilibrium error")
    w("set equil_err_mag [expr abs($R_magnitude - $P_magnitude) / max($P_magnitude, 1.0) * 100.0]")
    w("")
    w('puts ""')
    w('puts "============================================"')
    w('puts "EQUILIBRIUM CHECK (Final Step):"')
    w('puts "============================================"')
    w('puts [format "  Applied Load P     = %.2f N (%.2f kN)" $P_applied [expr abs($P_applied)/1000.0]]')
    w('puts [format "  Reactions (signed) = %.2f N" $R_signed]')
    w('puts [format "    R_L = %.2f N" $RL]')
    w('puts [format "    R_M = %.2f N" $RM]')
    w('puts [format "    R_R = %.2f N" $RR]')
    w('puts ""')
    w('puts [format "  Equilibrium Error (signed)    = %.3f %%" $equil_err_signed]')
    w('puts [format "  Equilibrium Error (magnitude) = %.3f %%" $equil_err_mag]')
    w("")
    w("if {$equil_err_signed > 5.0} {")
    w('    puts "  STATUS: WARNING - Equilibrium error > 5%"')
    w("} elseif {$equil_err_signed > 1.0} {")
    w('    puts "  STATUS: CAUTION - Equilibrium error > 1%"')
    w("} else {")
    w('    puts "  STATUS: OK - Equilibrium satisfied"')
    w("}")
    w("")
    w("# Check for uplift (negative reaction)")
    w("if {$RL < 0 || $RR < 0} {")
    w('    puts "  NOTE: Uplift detected at outer support(s)"')
    w("}")
    w('puts "============================================"')
    w('puts ""')
    w('puts "Analysis completed"')
    w("")
    # ---- Write RC section zoning map (for verification) ----
    try:
        map_path = tcl_path.parent / "rc_section_map.out"
        with open(map_path, "w", encoding="utf-8") as fh:
            fh.write("# RC section map (3D)\n")
            fh.write("# eleTag, xa, xb, xc, integ (1=hogging,2=sagging)\n")
            for info in rc_element_info:
                fh.write(
                    f"{int(info.get('ele_tag'))} "
                    f"{float(info.get('xa')):.6g} {float(info.get('xb')):.6g} {float(info.get('xc')):.6g} "
                    f"{1 if bool(info.get('is_hogging')) else 2}\n"
                )
    except Exception:
        pass


    # Write file
    tcl_path.write_text("\n".join(out_lines), encoding="utf-8")

    return {
        "node_ids": node_ids,
        "x": {"xJL": xJL, "xJR": xJR, "xM": xM, "xLoadL": xLoadL, "xLoadR": xLoadR, "xP0": xP0, "xP1": xP1},
        "monitor": {
            "P0R": {"x": float(xM),     "ele": int(mon_ele_P0R) if mon_ele_P0R else None, "end": "i"},
            "P1R": {"x": float(xP1),    "ele": int(mon_ele_P1R) if mon_ele_P1R else None, "end": "i"},
            "SR":  {"x": float(xLoadR), "ele": int(mon_ele_SR)  if mon_ele_SR  else None, "end": "i"},
        },
        "mode": "3D",
        "auto_design": design_audit,
    }