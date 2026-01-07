# -*- coding: utf-8 -*-
"""
Post-processing utilities for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Section deformation: [eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy]
- Section force: [N, My, Mz, Vyz, Vxz, T]
- Node reactions: [Rx, Ry, Rz, Mx, My, Mz]

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
- mphi_*_def.out : columns (time, eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy)
- mphi_*_force.out : columns (time, N, My, Mz, Vyz, Vxz, T)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict


def _read_cols(path: Path) -> List[List[float]]:
    """Read whitespace-separated numeric columns, skipping non-numeric lines."""
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except Exception:
            continue
    return rows


def _extract_end_moments_from_localforce(vec: List[float], end: str = "i") -> Tuple[float, float]:
    """Extract (My, Mz) from an OpenSees Element localForce response row.

    For 3D beam-column elements, localForce typically returns 12 components:
      [P, Vy, Vz, T, My, Mz,  P, Vy, Vz, T, My, Mz]  (end i, end j)
    For 2D beam elements, it may return 6 components:
      [P, V, M,  P, V, M] (end i, end j)

    Returns (My, Mz) in model units (N*m). For 2D vectors, My is set to 0 and Mz holds M.
    """
    # vec is the numeric vector AFTER the time column
    n = len(vec)
    ei = 0 if end.lower().startswith("i") else 1
    if n >= 12:
        # 3D: take My/Mz at the requested end
        if ei == 0:
            return float(vec[4]), float(vec[5])
        return float(vec[10]), float(vec[11])
    if n == 6:
        # 2D: treat M as bending about local z
        M = float(vec[2]) if ei == 0 else float(vec[5])
        return 0.0, M
    # Fallback: unknown format; return zeros
    return 0.0, 0.0


def read_monitor_points_3d(run_dir: str | Path, beta_ref_ratio: float = 0.1) -> dict:
    """Read examiner-proof monitoring point moments from results/monitor/*.out.

    Minimal set (right span):
      - P0R: support/joint face
      - P1R: end of steel plate
      - SR : midspan / load point

    Returns a dict with series and peak values. If files are missing, fields are omitted.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    mon_dir = results_dir / "monitor"

    # ---- Unit handling (code-based) ----
    # Element end moments from OpenSees come out in model units (Force*Length).
    # We convert to kN·m for reporting. The project geometry is typically in mm,
    # but we attempt to infer the length unit robustly from run_dir/meta.json.
    moment_to_kNm = 1.0 / 1e6  # default: N·mm -> kN·m
    try:
        meta_path = run_dir / "meta.json"
        if meta_path.exists():
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore"))
            analysis = (meta.get("analysis") or {})
            # Optional explicit scale: multiply model length by this factor to get mm.
            # If unit_scale_to_mm==1000, model length unit is meters.
            unit_scale_to_mm = analysis.get("unit_scale_to_mm")
            if unit_scale_to_mm is not None:
                try:
                    unit_scale_to_mm = float(unit_scale_to_mm)
                    if unit_scale_to_mm >= 999.0:
                        # N·m -> kN·m
                        moment_to_kNm = 1.0 / 1000.0
                    else:
                        # N·mm -> kN·m
                        moment_to_kNm = 1.0 / 1e6
                except Exception:
                    pass
            else:
                # Heuristic inference from a characteristic length
                beam = (meta.get("beam") or {})
                span_L = beam.get("span_L") or beam.get("span_L_mm")
                if span_L is not None:
                    try:
                        span_L = float(span_L)
                        # span_L ~ 1-10 => meters; span_L ~ 1000-10000 => millimeters
                        moment_to_kNm = (1.0 / 1000.0) if span_L < 50.0 else (1.0 / 1e6)
                    except Exception:
                        pass
    except Exception:
        # If meta.json is missing or malformed, keep the safe default (mm)
        pass

    # Load + deflection series (already validated elsewhere)
    pdelta = read_p_delta_3d(run_dir)
    P_kN = pdelta.get("P_kN", [])
    delta_mm = pdelta.get("delta_mm", [])
    n_steps = min(len(P_kN), len(delta_mm))
    if n_steps == 0:
        return {"ok": False, "reason": "no p-delta data"}
    P_kN = P_kN[:n_steps]
    delta_mm = delta_mm[:n_steps]

    peak_idx = int(max(range(n_steps), key=lambda i: abs(P_kN[i])))
    P_peak = float(P_kN[peak_idx])
    P_abs_peak = abs(P_peak)
    # Choose a reference index in the near-linear region
    ref_idx = 0
    if P_abs_peak > 0:
        target = beta_ref_ratio * P_abs_peak
        for i in range(n_steps):
            if abs(P_kN[i]) >= target:
                ref_idx = i
                break

    def _read_one(name: str, end: str = "i"):
        path = mon_dir / f"EleLocalForce_{name}.out"
        rows = _read_cols(path)
        if not rows:
            return None
        # Each row: time + response vector
        My = []
        Mz = []
        for r in rows:
            if len(r) < 2:
                continue
            vec = r[1:]
            my, mz = _extract_end_moments_from_localforce(vec, end=end)
            My.append(my)
            Mz.append(mz)
        n = min(len(My), len(Mz), n_steps)
        My = My[:n]
        Mz = Mz[:n]
        # Select major bending axis (examiner-friendly): the axis with larger peak absolute value
        peak_my = max((abs(v) for v in My), default=0.0)
        peak_mz = max((abs(v) for v in Mz), default=0.0)
        axis = "My" if peak_my >= peak_mz else "Mz"
        M_major = My if axis == "My" else Mz
        # Convert to kN·m using inferred unit scaling
        My_kNm = [v * moment_to_kNm for v in My]
        Mz_kNm = [v * moment_to_kNm for v in Mz]
        Mmaj_kNm = [v * moment_to_kNm for v in M_major]
        Mres_kNm = [((my * my + mz * mz) ** 0.5) * moment_to_kNm for my, mz in zip(My, Mz)]
        return {
            "file": str(path),
            "axis_major": axis,
            "end": end,
            "My_kNm": My_kNm,
            "Mz_kNm": Mz_kNm,
            "M_major_kNm": Mmaj_kNm,
            "M_res_kNm": Mres_kNm,
        }

    def _read_kappa(name: str):
        """Read section curvature at a monitoring point and return positive |kappa| in 1/mm.

        Input file: results/monitor/EleSectionDef_{name}.out
        Each row: time + section deformation vector.
        We take kappa_y and kappa_z (if present) and compute magnitude sqrt(k_y^2 + k_z^2),
        then convert to 1/mm based on inferred model length unit.
        """
        path = mon_dir / f"EleSectionDef_{name}.out"
        rows = _read_cols(path)
        if not rows:
            return None
        ky = []
        kz = []
        for r in rows:
            if len(r) < 4:
                continue
            vec = r[1:]
            try:
                ky.append(float(vec[1]))
                kz.append(float(vec[2]))
            except Exception:
                continue
        n = min(len(ky), len(kz), n_steps)
        ky = ky[:n]
        kz = kz[:n]
        import math
        kmag = [abs(math.hypot(a, b)) for a, b in zip(ky, kz)]
        # Convert curvature to 1/mm
        curv_to_per_mm = 1.0
        try:
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                import json
                meta = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore"))
                analysis = (meta.get("analysis") or {})
                unit_scale_to_mm = analysis.get("unit_scale_to_mm")
                if unit_scale_to_mm is not None:
                    unit_scale_to_mm = float(unit_scale_to_mm)
                    curv_to_per_mm = (1.0 / 1000.0) if unit_scale_to_mm >= 999.0 else 1.0
                else:
                    beam = (meta.get("beam") or {})
                    span_L = beam.get("span_L") or beam.get("span_L_mm")
                    if span_L is not None:
                        span_L = float(span_L)
                        curv_to_per_mm = (1.0 / 1000.0) if span_L < 50.0 else 1.0
        except Exception:
            pass
        kmag = [v * curv_to_per_mm for v in kmag]
        return {"file": str(path), "kappa_mag_1_per_mm": kmag}

    out: Dict[str, object] = {"ok": True, "peak_idx": peak_idx, "ref_idx": ref_idx, "beta_ref_ratio": beta_ref_ratio}
    out["P_kN"] = P_kN
    out["delta_mm"] = delta_mm

    # Convention used in builder: all three monitor elements start at the target x location (use end i)
    p0 = _read_one("P0R", end="i")
    p1 = _read_one("P1R", end="i")
    sr = _read_one("SR", end="i")
    # Curvature (|kappa|) at monitoring points, always positive
    k_p0 = _read_kappa("P0R")
    k_sr = _read_kappa("SR")
    k_p1 = _read_kappa("P1R")
    if k_p0:
        out["Kappa_P0R_1_per_mm"] = k_p0["kappa_mag_1_per_mm"]
    if k_sr:
        out["Kappa_SR_1_per_mm"] = k_sr["kappa_mag_1_per_mm"]
    if k_p1:
        out["Kappa_P1R_1_per_mm"] = k_p1["kappa_mag_1_per_mm"]

    if p0:
        out["P0R"] = p0
    if p1:
        out["P1R"] = p1
    if sr:
        out["SR"] = sr

    # Beta at P1R based on measured elastic reference at ref_idx
    if p1 and p1.get("M_major_kNm"):
        M = p1["M_major_kNm"]
        n = min(len(M), n_steps)
        M = M[:n]
        P = P_kN[:n]
        M_ref = float(M[ref_idx]) if 0 <= ref_idx < n else 0.0
        P_ref = float(P[ref_idx]) if 0 <= ref_idx < n else 0.0
        beta = []
        if abs(P_ref) > 1e-12 and abs(M_ref) > 1e-12:
            for mi, pi in zip(M, P):
                M_el = (pi / P_ref) * M_ref
                beta.append(mi / M_el if abs(M_el) > 1e-12 else 0.0)
        out["Beta_P1R"] = beta
        if beta and peak_idx < len(beta):
            out["Beta_P1R_peak"] = float(beta[peak_idx])

    # Peak summary values (if available)
    peak: Dict[str, float] = {"P_peak_kN": P_peak, "delta_peak_mm": float(delta_mm[peak_idx])}
    if p0 and peak_idx < len(p0.get("M_major_kNm", [])):
        peak["M_P0R_kNm"] = float(p0["M_major_kNm"][peak_idx])
    if p1 and peak_idx < len(p1.get("M_major_kNm", [])):
        peak["M_P1R_kNm"] = float(p1["M_major_kNm"][peak_idx])
    if sr and peak_idx < len(sr.get("M_major_kNm", [])):
        peak["M_SR_kNm"] = float(sr["M_major_kNm"][peak_idx])
    if out.get("Beta_P1R_peak") is not None:
        peak["Beta_P1R"] = float(out["Beta_P1R_peak"])  # type: ignore[arg-type]

    # Rotations (Rz) at critical nodes (saved as separate small files by builder)
    def _read_rot(path: Path):
        rows = _read_cols(path)
        if not rows:
            return None
        vals = []
        for r in rows:
            if len(r) >= 2:
                vals.append(float(r[1]))
        return vals[:n_steps]

    rot_nMS = _read_rot(results_dir / "rot_nMS_Rz.out")
    rot_mid = _read_rot(results_dir / "rot_midspan_Rz.out")
    rot_p1  = _read_rot(results_dir / "rot_P1R_conc_Rz.out")
    if rot_nMS is not None:
        out["Rot_nMS_Rz_rad"] = rot_nMS
    if rot_mid is not None:
        out["Rot_midspan_Rz_rad"] = rot_mid
    if rot_p1 is not None:
        out["Rot_P1R_conc_Rz_rad"] = rot_p1

    out["peak"] = peak
    return out



def read_bolt_firstrow_slip_3d(run_dir: str | Path) -> dict:
    """Reads first-row bolt zeroLength deformations (shear slip) from results/bolt_firstrow_def.out."""
    run_dir = Path(run_dir)
    fpath = run_dir / 'results' / 'bolt_firstrow_def.out'
    rows = _read_cols(fpath)
    if not rows:
        # Fallback: minimal forensic bolt_def recorder (single representative bolt)
        rows = _read_cols(run_dir / 'results' / 'forensic' / 'bolt_def.out')
    t = []
    slip_mm = []
    tension_mm = []
    max_slip = 0.0
    max_tension = 0.0
    n_elems = 0
    if rows:
        # Columns: time, (dx, dy, dz) per element, repeated.
        # We treat shear slip magnitude as sqrt(dx^2 + dz^2).
        ncols = max(len(r) for r in rows)
        if ncols >= 4:
            n_elems = (ncols - 1) // 3
        for i, r in enumerate(rows):
            # time / load factor
            try:
                t_i = float(r[0]) if r else float(i)
            except Exception:
                t_i = float(i)

            step_max_slip = 0.0
            step_max_tension = 0.0
            for k in range(1, len(r), 3):
                if k + 2 >= len(r):
                    continue
                dx, dy, dz = float(r[k]), float(r[k + 1]), float(r[k + 2])
                # Web bolts: axial along Z, shear in X-Y plane
                slip = (dx * dx + dy * dy) ** 0.5
                tension = dz
                if slip > step_max_slip:
                    step_max_slip = slip
                if abs(tension) > step_max_tension:
                    step_max_tension = abs(tension)

            t.append(t_i)
            slip_mm.append(step_max_slip)
            tension_mm.append(step_max_tension)

            if step_max_slip > max_slip:
                max_slip = step_max_slip
            if step_max_tension > max_tension:
                max_tension = step_max_tension

    return {
        "time": t,
        "slip_mm": slip_mm,
        "tension_mm": tension_mm,
        "max_slip_mm": max_slip,
        "max_tension_mm": max_tension,
        "n_elems": n_elems,
    }


def read_bolt_slip_3d(run_dir: str | Path) -> list[float]:
    """Return a per-step maximum bolt slip series (mm).

    For 3D runs we record the first-row web-bolt deformations in
    `results/bolt_firstrow_def.out`. This helper reduces those triplets
    into a single "max slip per step" list.
    """
    diag = read_bolt_firstrow_slip_3d(run_dir)
    if isinstance(diag, dict):
        s = diag.get("slip_mm")
        if isinstance(s, list):
            return [float(v) for v in s]
    return []

# (stress/strain point-gauge readers removed; use global curves + bolt slip)


def read_p_delta_3d(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    3D specific: reads vertical displacement (DOF 2 = Y) and vertical reactions.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    P_from_lambda_kN: List[float] = []
    P_from_reac_kN: List[float] = []

    can_use_lambda = pref_total_N is not None and float(pref_total_N) > 0.0
    use_reactions = bool(reac)
    used = "reactions" if use_reactions else ("lambda" if can_use_lambda else "none")

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))  # positive magnitude

        if use_reactions:
            rrow = reac[i]
            if len(rrow) >= 4:
                # 3D: reactions are vertical (Y direction)
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                P_N = RL + RM + RR
            elif len(rrow) >= 2:
                P_N = float(rrow[1])
            else:
                P_N = 0.0
            P_from_reac_kN.append(abs(P_N) / 1000.0)
            P_kN.append(P_from_reac_kN[-1])
        else:
            if can_use_lambda:
                P_from_lambda_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
                P_kN.append(P_from_lambda_kN[-1])
            else:
                P_kN.append(0.0)

    diag: Dict = {
        "disp_file": str(disp_file),
        "reac_file": str(reac_file),
        "n_steps": len(P_kN),
        "used": used,
        "mode": "3D",
    }

    # Additional diagnostics (signed reactions + optional guided-loading drift)
    try:
        if reac:
            RL_s = [float(r[1]) for r in reac if len(r) >= 4]
            RR_s = [float(r[3]) for r in reac if len(r) >= 4]
            diag["has_uplift"] = any((rl < 0.0) or (rr < 0.0) for rl, rr in zip(RL_s, RR_s))
            if RL_s:
                diag["R_L_min_kN"] = min(RL_s) / 1000.0
                diag["R_L_last_kN"] = RL_s[-1] / 1000.0
            if RR_s:
                diag["R_R_min_kN"] = min(RR_s) / 1000.0
                diag["R_R_last_kN"] = RR_s[-1] / 1000.0
            # If the Tcl curve_load file has extra columns (uLoadLx, uLoadRx, uLoadLz, uLoadRz), store max abs values
            if len(reac[0]) >= 8:
                uLx = [float(r[4]) for r in reac]
                uRx = [float(r[5]) for r in reac]
                uLz = [float(r[6]) for r in reac]
                uRz = [float(r[7]) for r in reac]
                diag["uLoadLx_maxAbs_mm"] = max(abs(v) for v in uLx) if uLx else 0.0
                diag["uLoadRx_maxAbs_mm"] = max(abs(v) for v in uRx) if uRx else 0.0
                diag["uLoadLz_maxAbs_mm"] = max(abs(v) for v in uLz) if uLz else 0.0
                diag["uLoadRz_maxAbs_mm"] = max(abs(v) for v in uRz) if uRz else 0.0
    except Exception:
        pass
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_p_delta_3d_dict(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Dict:
    """Return P-δ data as dictionary with comprehensive diagnostics.
    
    This is an alternative to read_p_delta_3d() that returns a dictionary
    for easier access to individual components and warnings.
    
    Returns a dictionary with:
    - delta_mm: List of deflections (mm)
    - P_kN: List of total loads (kN)
    - R_Ly_kN, R_My_kN, R_Ry_kN: Individual reactions (kN)
    - equilibrium_error_pct: Max equilibrium error (%)
    - warnings: List of any data quality warnings
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    R_Ly_kN: List[float] = []
    R_My_kN: List[float] = []
    R_Ry_kN: List[float] = []
    lam_list: List[float] = []
    warnings: List[str] = []

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))
        lam_list.append(lam)

        if reac and i < len(reac):
            rrow = reac[i]
            if len(rrow) >= 4:
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                R_Ly_kN.append(abs(RL) / 1000.0)
                R_My_kN.append(abs(RM) / 1000.0)
                R_Ry_kN.append(abs(RR) / 1000.0)
                P_kN.append((abs(RL) + abs(RM) + abs(RR)) / 1000.0)
            else:
                R_Ly_kN.append(0.0)
                R_My_kN.append(0.0)
                R_Ry_kN.append(0.0)
                P_kN.append(0.0)
        else:
            if pref_total_N and pref_total_N > 0:
                P_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
            else:
                P_kN.append(0.0)
            R_Ly_kN.append(0.0)
            R_My_kN.append(0.0)
            R_Ry_kN.append(0.0)

    # Data quality checks
    if len(P_kN) < 5:
        warnings.append(f"Very few steps ({len(P_kN)})")
    
    if len(P_kN) > 0:
        P_max = max(P_kN)
        if P_max < 1e-6:
            warnings.append("Peak load ≈ 0")
        
        # Check for NaN
        import math
        if any(math.isnan(p) for p in P_kN):
            warnings.append("NaN in load data")
        if any(math.isnan(d) for d in delta_mm):
            warnings.append("NaN in displacement data")

    # Equilibrium check (using lambda * P_ref vs sum of reactions)
    equil_err_pct = 0.0
    if pref_total_N and pref_total_N > 0 and lam_list and P_kN:
        P_applied = abs(lam_list[-1]) * float(pref_total_N) / 1000.0
        P_reactions = P_kN[-1] if P_kN else 0.0
        if P_applied > 1e-6:
            equil_err_pct = abs(P_reactions - P_applied) / P_applied * 100.0
            if equil_err_pct > 5.0:
                warnings.append(f"Equilibrium error {equil_err_pct:.1f}%")

    return {
        "delta_mm": delta_mm,
        "P_kN": P_kN,
        "R_Ly_kN": R_Ly_kN,
        "R_My_kN": R_My_kN,
        "R_Ry_kN": R_Ry_kN,
        "equilibrium_error_pct": equil_err_pct,
        "warnings": warnings,
        "n_steps": len(P_kN),
    }


def read_reactions_3d(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Read support reactions from curve_load.out.

    Returns reaction magnitudes (kN) for plotting/diagnostics. This avoids sign-convention
    confusion in the GUI and makes capacity comparisons easier.

    If you need signed values, use diag information returned by read_p_delta_3d().
    """
    reac_file = Path(run_dir) / "results" / "curve_load.out"
    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0
    RL_kN, RM_kN, RR_kN = [], [], []
    for i in range(n):
        r = reac[i]
        if len(r) >= 4:
            RL_kN.append(abs(float(r[1])) / 1000.0)
            RM_kN.append(abs(float(r[2])) / 1000.0)
            RR_kN.append(abs(float(r[3])) / 1000.0)
    return RL_kN, RM_kN, RR_kN



def _mphi_from_files_3d(def_path: Path, force_path: Path) -> dict:
    """Read a 3D moment-curvature curve from OpenSees recorder files.

    The exact column order of `section deformation` / `section force` can vary with element
    formulation and OpenSees builds. We therefore:
      1) parse deformation into (kappaY, kappaZ) using common conventions,
      2) parse force into (My, Mz) using common conventions,
      3) pick the dominant bending axis automatically (largest max |M|).

    Units:
      - curvature is returned in 1/mm
      - moment is returned in kN-m (assuming model uses N and mm, so moment is N-mm)
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": [], "axis": None}

    n = min(len(drows), len(frows))

    t = []
    kY, kZ = [], []
    My, Mz = [], []

    for i in range(n):
        d = drows[i]
        f = frows[i]
        if len(d) < 2 or len(f) < 2:
            continue

        # time / load factor (column 0)
        try:
            t.append(float(d[0]))
        except Exception:
            t.append(float(i))

        dvec = d[1:]  # exclude time
        fvec = f[1:]  # exclude time

        # --- Deformation vector (common for 3D fiber+torsion):
        # [eps_axial, kappaY, kappaZ] or [eps_axial, kappaY, kappaZ, gammaT]
        if len(dvec) >= 3:
            ky = float(dvec[1])
            kz = float(dvec[2])
        else:
            # fallback: take last two as curvatures (best effort)
            ky = float(dvec[-2]) if len(dvec) >= 2 else 0.0
            kz = float(dvec[-1]) if len(dvec) >= 1 else 0.0

        # --- Force vector:
        # Often for 3D beam sections: [P, Vy, Vz, T, My, Mz] (moments are last two)
        # Sometimes: [P, My, Mz, T] or [P, My, Mz]
        if len(fvec) >= 6:
            my = float(fvec[-2])
            mz = float(fvec[-1])
        elif len(fvec) >= 3:
            my = float(fvec[1])
            mz = float(fvec[2])
        else:
            my = 0.0
            mz = 0.0

        kY.append(ky)
        kZ.append(kz)
        # Convert N-mm -> kN-m
        My.append(my / 1.0e6)
        Mz.append(mz / 1.0e6)

    if not My and not Mz:
        return {"t": [], "phi_1_per_mm": [], "M_kNm": [], "axis": None}

    maxMy = max(abs(m) for m in My) if My else 0.0
    maxMz = max(abs(m) for m in Mz) if Mz else 0.0

    if maxMz >= maxMy:
        return {"t": t, "phi_1_per_mm": kZ, "M_kNm": Mz, "axis": "Z", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}
    else:
        return {"t": t, "phi_1_per_mm": kY, "M_kNm": My, "axis": "Y", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}



def read_mphi_3d(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read hogging and sagging M-phi curves for the 3D model.

    If make_positive=True, both hogging and sagging are returned in the positive quadrant
    (absolute values) to simplify comparison in the GUI.

    The chosen bending axis is detected automatically for each curve.
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        # Prefer the curve with more points; tie-break by larger max |M|
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}


def read_mphi_3d_series(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read step-synchronized M-phi series for 3D runs.

    This is similar to :func:`read_mphi_3d` but keeps the *step/time* column
    (load factor) so that other scripts can align M-phi with P-Δ and strain gauges.

    Returns:
        {
          "hogging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "sagging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "mode": "3D",
          "positive": True/False
        }
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        t = curve.get("t", []) or []
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"t": t, "phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}



def read_node_displacements_3d(run_dir: str | Path) -> dict:
    """Read all node displacements (3D: Ux, Uy, Uz)."""
    run_dir = Path(run_dir)
    disp_file = run_dir / "results" / "Node_displacements.out"
    
    if not disp_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(disp_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    # First column is time, then 3 DOFs per node (Ux, Uy, Uz)
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Ux": [r[base] for r in rows],
                "Uy": [r[base + 1] for r in rows],
                "Uz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_node_rotations_3d(run_dir: str | Path) -> dict:
    """Read all node rotations (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    rot_file = run_dir / "results" / "Node_rotations.out"
    
    if not rot_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(rot_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Rx": [r[base] for r in rows],
                "Ry": [r[base + 1] for r in rows],
                "Rz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_force_reactions_3d(run_dir: str | Path) -> dict:
    """Read support force reactions (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_forceReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Rx_N": [r[base] for r in rows],
                "Ry_N": [r[base + 1] for r in rows],
                "Rz_N": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def read_moment_reactions_3d(run_dir: str | Path) -> dict:
    """Read support moment reactions (3D: Mx, My, Mz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_momentReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Mx_Nmm": [r[base] for r in rows],
                "My_Nmm": [r[base + 1] for r in rows],
                "Mz_Nmm": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def summarize_3d(run_dir: str | Path) -> dict:
    """Return a summary dict of analysis results (3D)."""
    run_dir = Path(run_dir)
    
    delta, P, diag = read_p_delta_3d(run_dir)
    
    peak_delta = max(delta) if delta else 0.0
    peak_P = max(P) if P else 0.0
    
    summary = {
        "run_dir": str(run_dir),
        "n_steps": len(delta),
        "delta_max_mm": peak_delta,
        "P_max_kN": peak_P,
        "peak_delta_mm": peak_delta,  # kept for GUI compatibility
        "peak_P_kN": peak_P,          # kept for GUI compatibility
        "mode": "3D",
    }
    
    # Reactions at max load
    if delta and P:
        idx_max = P.index(max(P))
        times = list(range(len(delta)))
        RL, RM, RR = read_reactions_3d(run_dir, times)
        if idx_max < len(RL):
            summary["R_L_kN"] = RL[idx_max]
            summary["R_M_kN"] = RM[idx_max]
            summary["R_R_kN"] = RR[idx_max]
    
    # 3D specific: read force and moment reactions
    force_reac = read_force_reactions_3d(run_dir)
    moment_reac = read_moment_reactions_3d(run_dir)
    
    if force_reac.get("supports"):
        summary["force_reactions"] = force_reac["supports"]
    if moment_reac.get("supports"):
        summary["moment_reactions"] = moment_reac["supports"]

    # ------------------------------------------------------------
    # Monitoring points (Minimal but examiner-proof)
    # ------------------------------------------------------------
    # Read *actual* FE moments at fixed x-coordinates from element local end forces
    # and export a compact table for thesis use.
    mp = read_monitor_points_3d(run_dir)
    if mp.get("ok"):
        summary["monitor_points"] = {
            "axis_used": {
                "P0R": mp.get("P0R", {}).get("axis_used"),
                "P1R": mp.get("P1R", {}).get("axis_used"),
                "SR":  mp.get("SR",  {}).get("axis_used"),
            },
            "peak": mp.get("peak", {}),
            "Beta_P1R_peak": mp.get("Beta_P1R_peak"),
            "Beta_ref_ratio": mp.get("Beta_ref_ratio"),
            "Beta_ref_idx": mp.get("Beta_ref_idx"),
        }

        # Convenience top-level keys (helps downstream CSV/DOE summarizers)
        if mp.get("peak"):
            peak = mp["peak"]
            summary["Peak_M_P0R_kNm"] = peak.get("M_P0R_kNm")
            summary["Peak_M_P1R_kNm"] = peak.get("M_P1R_kNm")
            summary["Peak_M_SR_kNm"]  = peak.get("M_SR_kNm")

        # Write monitor_points.csv
        try:
            results_dir = Path(run_dir) / "results"
            csv_path = results_dir / "monitor_points.csv"
            results_dir.mkdir(parents=True, exist_ok=True)
            import csv
            PkN = mp.get("P_kN", [])
            dmm = mp.get("delta_mm", [])
            M0 = (mp.get("P0R", {}) or {}).get("M_major_kNm", [])
            M1 = (mp.get("P1R", {}) or {}).get("M_major_kNm", [])
            MS = (mp.get("SR", {})  or {}).get("M_major_kNm", [])
            B1 = mp.get("Beta_P1R_series", [])
            n = min(len(PkN), len(dmm), len(M0), len(M1), len(MS), len(B1))
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["step", "P_kN", "delta_mm", "M_P0R_kNm", "M_P1R_kNm", "M_SR_kNm", "Beta_P1R"])
                for i in range(n):
                    w.writerow([i, PkN[i], dmm[i], M0[i], M1[i], MS[i], B1[i]])
        except Exception:
            # Post-processing should never hard-fail the whole run
            pass
    
    return summary


def _first_idx_abs_ge(values: list[float], limit: float) -> int | None:
    """Return first index where abs(values[i]) >= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if abs(float(v)) >= limit:
                return i
        except Exception:
            continue
    return None


def _first_idx_le(values: list[float], limit: float) -> int | None:
    """Return first index where values[i] <= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if float(v) <= limit:
                return i
        except Exception:
            continue
    return None




def extract_failure_sequence_3d(run_dir, params=None):
    """    Mesh-insensitive forensic timeline (3D).

    This implementation intentionally **does not** rely on point stress/strain gauges
    inside the plate or concrete (those recorders were removed).

    It uses only:
      1) Global P–Δ curve (curve_disp.out / curve_load.out)
      2) First-row bolt slip envelope (bolt_firstrow_def.out)

    Returns a small JSON-safe dict with key events (yield estimate / peak / slip limit / drop).
    """
    from pathlib import Path
    import numpy as np

    run_path = Path(run_dir)
    params = params or {}
    analysis = params.get('analysis') or {}

    # User-tunable (safe defaults)
    slip_limit_mm = float(
        analysis.get('bolt_slip_limit_mm')
        or analysis.get('bolt_shear_slip_limit_mm')
        or 5.0
    )
    drop_ratio = float(analysis.get('post_peak_drop_ratio') or 0.80)  # 0.80 => 20% drop

    # --- Global curve ---
    try:
        delta_mm, P_kN, _diag = read_p_delta_3d(
            run_path,
            which='L',
            make_positive=True,
            pref_total_N=analysis.get('pref_total_N'),
        )
    except Exception as e:
        return {
            'version': 'global_v1',
            'failure_mode': 'NO_DATA',
            'events': [],
            'note': f'Failed to read P-Δ curve: {e}',
        }

    # Convert to plain python lists (JSON-safe)
    try:
        delta = [float(x) for x in (delta_mm.tolist() if hasattr(delta_mm, 'tolist') else list(delta_mm))]
        P = [float(x) for x in (P_kN.tolist() if hasattr(P_kN, 'tolist') else list(P_kN))]
    except Exception:
        delta = list(map(float, delta_mm))
        P = list(map(float, P_kN))

    n = min(len(delta), len(P))
    delta = delta[:n]
    P = P[:n]

    if n < 2:
        return {
            'version': 'global_v1',
            'failure_mode': 'NO_DATA',
            'events': [],
            'note': 'Insufficient curve data',
        }

    # --- Bolt slip envelope (optional) ---
    bolt = read_bolt_firstrow_slip_3d(run_path)
    slip_series = bolt.get('slip_mm_series') or []
    slip = [float(x) for x in slip_series[:n]] if slip_series else []

    # --- Peak ---
    i_peak = max(range(n), key=lambda i: P[i])
    P_peak = float(P[i_peak])
    d_peak = float(delta[i_peak])

    # --- Initial stiffness (median of first few slopes) ---
    slopes = []
    for i in range(1, min(n, 6)):
        dd = delta[i] - delta[i - 1]
        if abs(dd) > 1e-12:
            slopes.append((P[i] - P[i - 1]) / dd)
    k0 = float(np.median(slopes)) if slopes else 0.0

    # --- Yield estimate: first notable stiffness drop after a meaningful load level ---
    i_yield = None
    if k0 > 0 and P_peak > 0:
        for i in range(1, n):
            dd = delta[i] - delta[i - 1]
            if abs(dd) <= 1e-12:
                continue
            k_i = (P[i] - P[i - 1]) / dd
            if (P[i] >= 0.15 * P_peak) and (k_i <= 0.70 * k0):
                i_yield = i
                break

    # --- Slip limit event (optional) ---
    i_slip = None
    if slip:
        for i in range(n):
            if slip[i] >= slip_limit_mm:
                i_slip = i
                break

    # --- Post-peak drop event ---
    i_drop = None
    if P_peak > 0:
        for i in range(i_peak + 1, n):
            if (P[i] <= drop_ratio * P_peak) and (delta[i] >= d_peak + 0.1):
                i_drop = i
                break

    events = []

    def _add(name, idx):
        if idx is None:
            return
        ev = {
            'name': name,
            'i': int(idx),
            'delta_mm': float(delta[idx]),
            'P_kN': float(P[idx]),
        }
        if slip:
            ev['bolt_slip_mm'] = float(slip[idx])
        events.append(ev)

    _add('yield_est', i_yield)
    _add('peak', i_peak)
    _add('bolt_slip_limit', i_slip)
    _add('post_peak_drop', i_drop)
    _add('end', n - 1)
    events.sort(key=lambda e: e['i'])

    # --- Suggested failure mode ---
    failure_mode = 'UNDETERMINED'
    if i_slip is not None and (i_drop is None or i_slip <= i_drop):
        failure_mode = 'BOLT_SLIP'
    elif i_drop is not None:
        failure_mode = 'POST_PEAK_SOFTENING'

    return {
        'version': 'global_v1',
        'failure_mode': failure_mode,
        'slip_limit_mm': slip_limit_mm,
        'post_peak_drop_ratio': drop_ratio,
        'peak_P_kN': P_peak,
        'peak_delta_mm': d_peak,
        'n_points': int(n),
        'events': events,
    }




def summarize_3d_advanced(run_dir: str | Path, params: dict | None = None) -> dict:
    """Summary for AI / research export.

    NOTE: Point stress/strain gauges (plate/concrete fibers) were removed on purpose
    because they are mesh-sensitive and easy to misinterpret.

    This advanced summary keeps a robust set of quantities:
    - Global P-Δ series + peaks
    - First-row bolt slip envelope
    - A mesh-insensitive event timeline (yield estimate / peak / slip limit / post-peak drop)

    For backward compatibility with older pipelines, strain-related extrema keys are
    kept but set to None.
    """
    run_dir = Path(run_dir)
    params = params or {}

    base = summarize_3d(run_dir)

    # Global curve
    delta_mm, P_kN, _ = read_p_delta_3d(run_dir)

    # Bolt slip envelope (first-row max)
    bolt = read_bolt_firstrow_slip_3d(run_dir)

    # Timeline (global + bolt)
    seq = extract_failure_sequence_3d(run_dir, params=params)

    advanced = dict(base)
    advanced.update({
        "timeline_data": seq,

        # ---- Robust bolt metrics ----
        "bolt_slip_max_mm": float(bolt.get("max_slip_mm", 0.0) or 0.0),
        "bolt_slip_at_peak_mm": float(bolt.get("slip_at_peak_mm", 0.0) or 0.0),

        # ---- Keep series for AI/batch consumers ----
        "P_series_kN": [float(x) for x in (P_kN.tolist() if hasattr(P_kN, "tolist") else list(P_kN))],
        "delta_series_mm": [float(x) for x in (delta_mm.tolist() if hasattr(delta_mm, "tolist") else list(delta_mm))],

        # ---- Backward-compat keys (no longer computed) ----
        "max_plate_strain": None,
        "max_rebar_strain": None,
        "min_conc_strain": None,
    })

    return advanced


def calculate_jgj_utilization(run_dir, params, forensic_metrics):
    """Compute utilization ratios (Demand/Capacity) per JGJ 145-2004.

    This is a **post-check** layer (independent of the model) that reports:
    - capacities from JGJ145 formulas
    - utilization ratios using forensic demands harvested from recorders
    - interaction index for combined tension + shear on the *top anchor* (optional but recommended)

    Notes:
        - Demands are taken from runner_3d.harvest_forensic_metrics().
        - Capacities are characteristic resistances (no partial safety factors).
        - Interaction is computed as: (N/Ncap)^p + (V/Vcap)^p, with p default=2.
          You can override p via params["analysis"]["jgj_interaction_exp"].

    Returns:
        Flat dict of scalars/strings (JSON-friendly).
    """
    from .jgj145 import JGJ145

    params = params or {}
    mats = params.get("materials", {}) or {}
    conn = params.get("connection", {}) or {}
    top = conn.get("top_anchors", {}) or {}
    web = conn.get("web_bolts", {}) or {}
    analysis = params.get("analysis", {}) or {}

    # Demands (kN)
    N_anchor_kN = float(forensic_metrics.get("Top_Anchor_Max_Force_kN", 0.0) or 0.0)
    V_anchor_kN = float(forensic_metrics.get("Top_Anchor_Max_Shear_kN", 0.0) or 0.0)
    V_web_kN = float(forensic_metrics.get("Bolt_Max_Shear_kN", 0.0) or 0.0)

    # Inputs (mm, MPa)
    d_anchor = float(top.get("anchor_d", top.get("diameter", 20.0)))
    embed = float(top.get("embed", 150.0))
    d_web = float(web.get("bolt_d", web.get("diameter", 16.0)))

    # Concrete cube strength preferred (MPa)
    f_cu = abs(float(mats.get("fcu", mats.get("fc", 30.0))))
    # Bolt ultimate strength preferred (MPa), fallback to yield if missing
    f_stk = float(mats.get("fu_bolt", mats.get("fy_bolt", 640.0)))

    top_type = JGJ145._norm_type(top.get("anchor_type") or top.get("type") or "expansion")
    web_type = JGJ145._norm_type(web.get("bolt_type") or web.get("type") or "expansion")

    # --- Capacities (kN) ---
    top_comp = JGJ145.calc_tension_components(d_anchor, f_stk, f_cu, embed, anchor_type=top_type)
    N_cap_kN = min(float(top_comp["N_Rk_s"]), float(top_comp["N_Rk_c"])) / 1000.0

    # Shear capacities:
    # - Top anchor: steel shear resistance (basic) — used for interaction
    V_anchor_cap_kN = JGJ145.calc_shear_capacity(d_anchor, f_stk) / 1000.0
    # - Web bolt: steel shear resistance (basic)
    V_web_cap_kN = JGJ145.calc_shear_capacity(d_web, f_stk) / 1000.0

    # --- Utilizations (scalar) ---
    util_N = (N_anchor_kN / N_cap_kN) if N_cap_kN > 0 else 0.0
    util_V_anchor = (V_anchor_kN / V_anchor_cap_kN) if V_anchor_cap_kN > 0 else 0.0
    util_V_web = (V_web_kN / V_web_cap_kN) if V_web_cap_kN > 0 else 0.0

    # --- Interaction (combined tension + shear on top anchor) ---
    try:
        p = float(analysis.get("jgj_interaction_exp", 2.0) or 2.0)
        if p <= 0:
            p = 2.0
    except Exception:
        p = 2.0

    if N_cap_kN > 0 and V_anchor_cap_kN > 0:
        interaction = (abs(N_anchor_kN) / N_cap_kN) ** p + (abs(V_anchor_kN) / V_anchor_cap_kN) ** p
    else:
        interaction = 0.0

    # Governing mode (post-check verdict)
    governing = "SAFE"
    if interaction >= 1.0:
        governing = f"JGJ_FAILURE_TOP_ANCHOR_INTERACTION_{str(top_comp.get('Governing','')).upper()}"
    elif util_N >= 1.0:
        governing = f"JGJ_FAILURE_TOP_ANCHOR_TENSION_{str(top_comp.get('Governing','')).upper()}"
    elif util_V_web >= 1.0:
        governing = "JGJ_FAILURE_WEB_BOLT_SHEAR_STEEL"

    return {
        "JGJ_TopAnchor_Type": str(top_type),
        "JGJ_WebBolt_Type": str(web_type),

        "JGJ_TopAnchor_TensionCap_kN": float(N_cap_kN),
        "JGJ_TopAnchor_TensionUtilization": float(util_N),
        "JGJ_TopAnchor_Governing_Component": str(top_comp.get("Governing", "")),

        "JGJ_TopAnchor_ShearCap_kN": float(V_anchor_cap_kN),
        "JGJ_TopAnchor_ShearUtilization": float(util_V_anchor),

        "JGJ_TopAnchor_InteractionExp": float(p),
        "JGJ_TopAnchor_InteractionIndex": float(interaction),

        "JGJ_WebBolt_ShearCap_kN": float(V_web_cap_kN),
        "JGJ_WebBolt_Utilization": float(util_V_web),

        "JGJ_Governing_Failure_Mode": str(governing),
    }
