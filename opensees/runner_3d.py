# -*- coding: utf-8 -*-
"""
Runner for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Uses tcl_builder_3d.py for model generation
- Uses post_3d.py for results processing
"""
from __future__ import annotations

import json
import os
import subprocess
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from .tcl_builder_3d import build_two_span_pointload_tcl_3d
from .schema import normalize_params
from .post_3d import (
    read_p_delta_3d,
    read_reactions_3d,
    read_mphi_3d,
    read_mphi_3d_series,
    summarize_3d,
    read_force_reactions_3d,
    read_moment_reactions_3d,
    read_node_displacements_3d,
    read_node_rotations_3d,
    read_bolt_firstrow_slip_3d,
    extract_failure_sequence_3d,
    calculate_jgj_utilization,
)

from .post import calculate_moment_redistribution


def _read_disp_times_3d(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from displacement output safely (3D).

    Returns a list of pseudo-time values (lambda for Arc-Length) from:
    - results/curve_disp.out (preferred), or
    - results/disp_<which>.out
    """
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / f"disp_{which}.out"
    if not disp_file.exists():
        return []

    times: list[float] = []
    try:
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                times.append(float(parts[0]))
            except (ValueError, TypeError):
                # Ignore malformed rows but don't kill the run
                continue
    except Exception as e:
        print(f"   [Warning] Could not read displacement times from {disp_file.name}: {e}")
        return []

    return times

def _summarize_mphi(phi_list: list, M_list: list) -> dict:
    """Summarize M-phi curve."""
    if not phi_list or not M_list:
        return {"phi_max": 0.0, "M_max": 0.0, "n_points": 0}
    return {
        "phi_max": max(abs(p) for p in phi_list) if phi_list else 0.0,
        "M_max": max(abs(m) for m in M_list) if M_list else 0.0,
        "n_points": len(phi_list)
    }


def _read_matrix_txt(path: Path):
    """Read whitespace-delimited numeric text file into a list of float rows."""
    try:
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                try:
                    rows.append([float(x) for x in ln.split()])
                except Exception:
                    continue
        return rows
    except Exception:
        return []


def harvest_forensic_metrics(run_dir: Path, params: dict | None = None) -> dict:
    """Harvest max/min metrics from results/forensic recorders.

    Returns a flat dict (JSON-friendly scalars).
    """
    params = params or {}
    beam = params.get("beam", {}) if isinstance(params, dict) else {}
    try:
        h = float(beam.get("h", 0.0))
    except Exception:
        h = 0.0
    try:
        t_slab = float(beam.get("t_slab", 0.0))
    except Exception:
        t_slab = 0.0
    h_total = h + (t_slab if t_slab > 0 else 0.0)

    forensic_dir = Path(run_dir) / "results" / "forensic"

    metrics = {
        "Rebar_Max_Stress_MPa": 0.0,
        "Rebar_Max_Strain": 0.0,
        "Bolt_Max_Shear_kN": 0.0,
        "Bolt_Max_Slip_mm": 0.0,
        "Bolt_Max_Tension_kN": 0.0,
        "Top_Anchor_Max_Force_kN": 0.0,
        "Top_Anchor_Max_Shear_kN": 0.0,
        "Top_Anchor_Max_Slip_mm": 0.0,
        "Top_Anchor_Max_ShearSlip_mm": 0.0,
        "Conc_Min_Strain": 0.0,
        "Conc_Max_Comp_Disp_mm": 0.0,  # computed proxy: |eps_c,min| * h_total
    }

    # --- Rebar (top fibers) ---
    for fn in ("rebar_topL_ss.out", "rebar_topR_ss.out"):
        rows = _read_matrix_txt(forensic_dir / fn)
        for r in rows:
            if len(r) >= 3:
                stress, strain = r[-2], r[-1]
                metrics["Rebar_Max_Stress_MPa"] = max(metrics["Rebar_Max_Stress_MPa"], abs(stress))
                metrics["Rebar_Max_Strain"] = max(metrics["Rebar_Max_Strain"], abs(strain))

    # --- Concrete (top cover fiber) ---
    rows = _read_matrix_txt(forensic_dir / "conc_top_ss.out")
    conc_min_strain = None
    for r in rows:
        if len(r) >= 3:
            strain = r[-1]
            if conc_min_strain is None or strain < conc_min_strain:
                conc_min_strain = strain
    if conc_min_strain is not None:
        metrics["Conc_Min_Strain"] = float(conc_min_strain)
        if h_total > 0:
            metrics["Conc_Max_Comp_Disp_mm"] = abs(float(conc_min_strain)) * float(h_total)

    # --- Representative bolt force/deformation ---
    force_rows = _read_matrix_txt(forensic_dir / "bolt_force.out")
    for r in force_rows:
        # Expect: time Fx Fy Fz (may include more columns)
        if len(r) >= 4:
            fx, fy, fz = r[1], r[2], r[3]
            # Web bolts: shear in X-Y plane, axial in Z
            shear = (fx**2 + fy**2) ** 0.5
            metrics["Bolt_Max_Shear_kN"] = max(metrics["Bolt_Max_Shear_kN"], abs(shear) / 1000.0)
            metrics["Bolt_Max_Tension_kN"] = max(metrics["Bolt_Max_Tension_kN"], abs(fz) / 1000.0)

    def_rows = _read_matrix_txt(forensic_dir / "bolt_def.out")
    for r in def_rows:
        # Expect: time dx dy dz (may include more)
        if len(r) >= 4:
            dx, dy, dz = r[1], r[2], r[3]
            # Web bolts: slip in X-Y plane, gap/tension in Z
            slip = (dx**2 + dy**2) ** 0.5
            metrics["Bolt_Max_Slip_mm"] = max(metrics["Bolt_Max_Slip_mm"], abs(slip))
        elif len(r) == 3:
            dx, dy = r[1], r[2]
            slip = (dx**2 + dy**2) ** 0.5
            metrics["Bolt_Max_Slip_mm"] = max(metrics["Bolt_Max_Slip_mm"], abs(slip))


    # --- Representative top anchor force/deformation (tension + pull-out) ---
    # Files may be absent if recorders are disabled; _read_matrix_txt returns [].
    anc_force_rows = _read_matrix_txt(forensic_dir / "top_anchor_force.out")
    for r in anc_force_rows:
        # Expect: time Fx Fy Fz (or more columns)
        if len(r) >= 4:
            fx, fy, fz = r[1], r[2], r[3]
            # Top anchors: dir 2 (Y) is axial/tension; dir 1/3 (X/Z) are shear components
            metrics["Top_Anchor_Max_Force_kN"] = max(metrics["Top_Anchor_Max_Force_kN"], abs(fy) / 1000.0)
            shear = (fx**2 + fz**2) ** 0.5
            metrics["Top_Anchor_Max_Shear_kN"] = max(metrics["Top_Anchor_Max_Shear_kN"], abs(shear) / 1000.0)

    anc_def_rows = _read_matrix_txt(forensic_dir / "top_anchor_def.out")
    for r in anc_def_rows:
        # Expect: time dx dy dz (or more)
        if len(r) >= 4:
            dx, dy, dz = r[1], r[2], r[3]
            # dir 2 (Y): pull-out/elongation proxy
            metrics["Top_Anchor_Max_Slip_mm"] = max(metrics["Top_Anchor_Max_Slip_mm"], abs(dy))
            shear_slip = (dx**2 + dz**2) ** 0.5
            metrics["Top_Anchor_Max_ShearSlip_mm"] = max(metrics["Top_Anchor_Max_ShearSlip_mm"], abs(shear_slip))
        elif len(r) == 3:
            # Fallback: time, d1, d2 -> treat last column as the governing axial deformation proxy
            dy = r[-1]
            metrics["Top_Anchor_Max_Slip_mm"] = max(metrics["Top_Anchor_Max_Slip_mm"], abs(dy))

    return metrics

def run_opensees_3d(
    params: Dict[str, Any],
    exe_path: str | Path,
    results_root: str | Path = "results",
    tcl_library: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run 3D OpenSees analysis.
    
    This function:
    1. Creates run directory
    2. Builds 3D TCL model using tcl_builder_3d.py
    3. Runs OpenSees
    4. Reads results using post_3d.py
    
    Parameters:
    -----------
    params : dict
        Analysis parameters (geometry, materials, loads, etc.)
    exe_path : str or Path
        Path to OpenSees executable
    results_root : str or Path
        Root directory for results
    tcl_library : Path, optional
        Path to TCL library
        
    Returns:
    --------
    dict : Analysis results including:
        - delta_mm: displacement history (vertical Y)
        - P_kN: load history
        - Rleft_kN, Rmid_kN, Rright_kN: vertical reactions
        - mphi: moment-curvature data
        - force_reactions: 3D force reactions at supports
        - moment_reactions: 3D moment reactions at supports
        - model_dim: "3D"
    """
    build_info = {}
    # SANITIZE_PARAMS_V4
    # بعض النسخ القديمة كانت تمرّر params كـ tuple (مثلاً: (params, build_info)).
    # لتفادي خطأ: 'tuple' object has no attribute 'get'، نحولها إلى dict هنا.
    if params is None:
        params = {}
    elif not isinstance(params, dict) and isinstance(params, (tuple, list)) and len(params) > 0 and isinstance(params[0], dict):
        params = params[0]

