# -*- coding: utf-8 -*-
"""Post-processing utilities for OpenSees PCBBSC runs.

Important:
- For displacement-controlled analyses, the most robust way to recover the *actual*
  applied load is to use the recorded support reactions (sum of vertical reactions),
  not the integrator 'time'/load-factor alone.

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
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


def read_p_delta(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    Prefer reactions if available (curve_load.out). Fall back to lambda * pref_total_N
    only if reactions file is missing or empty.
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
    }
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_reactions_aligned(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Return (R_L_kN, R_M_kN, R_R_kN) aligned to displacement step order."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "curve_load.out"
    if not reac_file.exists():
        reac_file = run_dir / "results" / "reactions.out"

    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0

    Rl_kN: List[float] = []
    Rm_kN: List[float] = []
    Rr_kN: List[float] = []

    for i in range(n):
        row = reac[i]
        if len(row) >= 4:
            Rl_kN.append(float(row[1]) / 1000.0)
            Rm_kN.append(float(row[2]) / 1000.0)
            Rr_kN.append(float(row[3]) / 1000.0)
        elif len(row) >= 2:
            Rl_kN.append(float(row[1]) / 1000.0)
            Rm_kN.append(0.0)
            Rr_kN.append(0.0)
        else:
            Rl_kN.append(0.0)
            Rm_kN.append(0.0)
            Rr_kN.append(0.0)

    return Rl_kN, Rm_kN, Rr_kN


def read_stress_strain(run_dir: Path) -> dict:
    """Read stress–strain curves from selected fiber recorders.

    Files are written by tcl_builder as:
      ss_plateTop_mid.out
      ss_rebarTop_hogPost.out
      ss_concTop_hogPost.out
      ss_concBot_hogPost.out
      ss_rebarBot_sagMid.out

    Output format:
      {key: {"stress": [...], "strain": [...]}, ...}
    """
    results_dir = run_dir / 'results'
    mapping = {
        "plateTop_mid": "ss_plateTop_mid.out",
        "rebarTop_hogPost": "ss_rebarTop_hogPost.out",
        "concTop_hogPost": "ss_concTop_hogPost.out",
        "concBot_hogPost": "ss_concBot_hogPost.out",
        "rebarBot_sagMid": "ss_rebarBot_sagMid.out",
    }
    out = {}
    for key, fname in mapping.items():
        p = results_dir / fname
        if not p.exists():
            continue
        rows = _read_cols(p)
        if not rows:
            continue
        stress = []
        strain = []
        for r in rows:
            if len(r) >= 3:
                s = float(r[-2]); e = float(r[-1])
            elif len(r) == 2:
                s = float(r[0]); e = float(r[1])
            else:
                continue
            stress.append(s)
            strain.append(e)

        # If it looks like (strain, stress) accidentally, swap.
        # Typical strains are small (<~0.1), typical stresses are larger (MPa).
        if stress and strain:
            if max(abs(x) for x in stress) < 0.2 and max(abs(x) for x in strain) > 1.0:
                stress, strain = strain, stress

        out[key] = {"stress": stress, "strain": strain}
    return out

def _read_time_map(path: Path) -> dict:
    """Read a recorder file (time value1 value2 ...) into a dict time -> [values]."""
    rows = _read_cols(path)
    out = {}
    for row in rows:
        if len(row) < 2:
            continue
        t = row[0]
        out[t] = row[1:]
    return out

def _mphi_from_files(def_path: Path, force_path: Path) -> dict:
    """Return a moment–curvature curve from section deformation & force recorder files.

    Supported recorder layouts:

    1) Fiber-section layout:
       deformation: time  eps  kappa_y  kappa_z  ...
       force:       time  N    My       Mz       ...
       Uses kappa_z and Mz (index 3).

    2) Compact layout:
       deformation: time  eps  kappa
       force:       time  P    M
       Uses kappa and M (index 2).

    Curvature is returned in 1/mm and moment in kN·m.
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": []}

    n = min(len(drows), len(frows))
    phi = []
    M = []
    for i in range(n):
        d = drows[i]
        f = frows[i]

        if len(d) >= 4 and len(f) >= 4:
            kappa = float(d[3])  # kappa_z (1/mm)
            mom = float(f[3])    # Mz (N·mm)
        elif len(d) >= 3 and len(f) >= 3:
            kappa = float(d[2])  # kappa (1/mm)
            mom = float(f[2])    # M (N·mm)
        else:
            continue

        phi.append(kappa)
        M.append(mom / 1.0e6)  # -> kN·m

    return {"phi_1_per_mm": phi, "M_kNm": M}

def read_mphi(run_dir: str | Path) -> dict:
    """Read M-φ curves for hogging and sagging sections recorded by Tcl."""
    run_dir = Path(run_dir)
    rdir = run_dir / "results"


    # Preferred: standalone section analysis curves (if present)
    sec_sag = _mphi_from_files(rdir / "mphi_section_sag_def.out", rdir / "mphi_section_sag_force.out")
    sec_hog = _mphi_from_files(rdir / "mphi_section_hog_def.out", rdir / "mphi_section_hog_force.out")
    has_sec_sag = len(sec_sag.get("phi_1_per_mm", [])) >= 5
    has_sec_hog = len(sec_hog.get("phi_1_per_mm", [])) >= 5

    # Per-side curves (may or may not exist)
    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        defp = rdir / f"mphi_{key}_def.out"
        forp = rdir / f"mphi_{key}_force.out"
        curves[key] = _mphi_from_files(defp, forp)


    # If section curves exist, use them as the default hog/sag curves (apply to both sides)
    if has_sec_sag:
        curves["sag_L"] = sec_sag
        curves["sag_R"] = sec_sag
    if has_sec_hog:
        curves["hog_L"] = sec_hog
        curves["hog_R"] = sec_hog

    def _envelope_abs(a: dict, b: dict) -> dict:
        # Envelope by absolute moment. Assumes same length; if not, truncate to min.
        pa, Ma = a.get("phi_1_per_mm", []), a.get("M_kNm", [])
        pb, Mb = b.get("phi_1_per_mm", []), b.get("M_kNm", [])
        n = min(len(Ma), len(Mb))
        if n == 0:
            # Return non-empty if one side exists
            if len(Ma) > 0:
                return {"phi_1_per_mm": pa, "M_kNm": Ma}
            if len(Mb) > 0:
                return {"phi_1_per_mm": pb, "M_kNm": Mb}
            return {"phi_1_per_mm": [], "M_kNm": []}
        phi = []
        M = []
        for i in range(n):
            if abs(Ma[i]) >= abs(Mb[i]):
                phi.append(pa[i]); M.append(Ma[i])
            else:
                phi.append(pb[i]); M.append(Mb[i])
        return {"phi_1_per_mm": phi, "M_kNm": M}

    def _envelope_pos(a: dict, b: dict) -> dict:
        # Envelope by max positive moment magnitude (use abs as fallback)
        pa, Ma = a.get("phi_1_per_mm", []), a.get("M_kNm", [])
        pb, Mb = b.get("phi_1_per_mm", []), b.get("M_kNm", [])
        n = min(len(Ma), len(Mb))
        if n == 0:
            if len(Ma) > 0:
                return {"phi_1_per_mm": pa, "M_kNm": [abs(x) for x in Ma]}
            if len(Mb) > 0:
                return {"phi_1_per_mm": pb, "M_kNm": [abs(x) for x in Mb]}
            return {"phi_1_per_mm": [], "M_kNm": []}
        phi = []
        M = []
        for i in range(n):
            # choose larger abs, then make it positive (sagging)
            if abs(Ma[i]) >= abs(Mb[i]):
                phi.append(pa[i]); M.append(abs(Ma[i]))
            else:
                phi.append(pb[i]); M.append(abs(Mb[i]))
        return {"phi_1_per_mm": phi, "M_kNm": M}

    hog = _envelope_abs(curves.get("hog_L", {}), curves.get("hog_R", {}))
    sag = _envelope_pos(curves.get("sag_L", {}), curves.get("sag_R", {}))

    return {
        "hogging": hog,
        "sagging": sag,
        "by_side": curves,
    }

def summarize_mphi(phi_1_per_mm: List[float], M_kNm: List[float]) -> dict:
    if not phi_1_per_mm or not M_kNm:
        return {"Mmax_kNm": 0.0, "phi_at_Mmax_1_per_mm": 0.0, "K0_kNm_per_1permm": 0.0}
    # Peak by absolute moment
    idx = max(range(len(M_kNm)), key=lambda i: abs(M_kNm[i]))
    Mmax = float(M_kNm[idx])
    phi_at = float(phi_1_per_mm[idx])
    # Initial stiffness using first non-zero phi increment
    K0 = 0.0
    for i in range(1, len(M_kNm)):
        dphi = phi_1_per_mm[i] - phi_1_per_mm[0]
        if abs(dphi) > 1e-12:
            K0 = (M_kNm[i] - M_kNm[0]) / dphi
            break
    return {"Mmax_kNm": Mmax, "phi_at_Mmax_1_per_mm": phi_at, "K0_kNm_per_1permm": float(K0)}

def summarize(delta_mm: List[float], P_kN: List[float]) -> dict:
    if not delta_mm or not P_kN:
        return {'peak_P_kN': 0.0, 'peak_delta_mm': 0.0}
    peak_P = max(P_kN)
    peak_d = max(delta_mm)
    return {'peak_P_kN': float(peak_P), 'peak_delta_mm': float(peak_d)}


def calculate_moment_redistribution(run_dir: str | Path, span_L_mm: float, load_span: str = "Both") -> dict:
    """Compute moment redistribution indicator β based on support reactions.

    Assumptions (matches this program's default test setup):
    - Two equal spans of length L = span_L_mm.
    - Point load(s) at midspan of one span or both spans.
    - Total vertical load is inferred from recorded support reactions in curve_load.out.

    Outputs (arrays aligned to analysis steps):
      - P_total_kN: magnitude of total applied load (from RL+RM+RR)
      - beta_left_pct / beta_right_pct: (1 - M_actual/M_elastic)*100
      - beta_avg_pct: average of left/right (for symmetric loading)
      - M_elastic_kNm: elastic hogging moment magnitude at middle support
      - M_actual_left_kNm / M_actual_right_kNm

    Notes:
    - Uses signed reactions (no abs) to detect uplift; then uses magnitudes for plotting.
    - For load_span != "Both", the elastic reference moment is not well-defined here;
      the function will still compute M_actual and set beta_* to None.
    """
    run_dir = Path(run_dir)
    f = run_dir / "results" / "curve_load.out"
    if not f.exists():
        f = run_dir / "results" / "reactions.out"
    if not f.exists():
        return {"ok": False, "reason": "no reaction file"}

    rows = []
    for line in f.read_text(encoding='utf-8', errors='ignore').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        parts = s.split()
        try:
            vals = [float(p) for p in parts]
        except Exception:
            continue
        if len(vals) >= 4:
            rows.append(vals)

    if not rows:
        return {"ok": False, "reason": "empty reaction rows"}

    L = float(span_L_mm)
    load_span_l = str(load_span).strip().lower()

    P_total_kN = []
    M_elastic_kNm = []
    M_act_L_kNm = []
    M_act_R_kNm = []
    beta_L = []
    beta_R = []
    beta_avg = []

    for r in rows:
        RL, RM, RR = float(r[1]), float(r[2]), float(r[3])  # N (positive up)
        Ptot_N = RL + RM + RR
        Ptot_kN = abs(Ptot_N) / 1000.0
        P_total_kN.append(Ptot_kN)

        # Per-span point load magnitude (assuming symmetric two-load case)
        if load_span_l.startswith('b'):
            Pspan_N = abs(Ptot_N) / 2.0
            # Elastic hogging moment at middle support (two equal spans, midspan point loads):
            # M_elastic = 3/16 * Pspan * L
            Mel_Nmm = (3.0 / 16.0) * Pspan_N * L
            Mel_kNm = abs(Mel_Nmm) / 1.0e6
            M_elastic_kNm.append(Mel_kNm)

            # Actual hogging moment from left and right free-body (cut at middle support)
            MactL_Nmm = RL * L - Pspan_N * (L / 2.0)
            MactR_Nmm = RR * L - Pspan_N * (L / 2.0)
            MactL_kNm = abs(MactL_Nmm) / 1.0e6
            MactR_kNm = abs(MactR_Nmm) / 1.0e6
            M_act_L_kNm.append(MactL_kNm)
            M_act_R_kNm.append(MactR_kNm)

            if Mel_kNm > 1.0e-12:
                bL = (1.0 - (MactL_kNm / Mel_kNm)) * 100.0
                bR = (1.0 - (MactR_kNm / Mel_kNm)) * 100.0
            else:
                bL = 0.0
                bR = 0.0
            beta_L.append(bL)
            beta_R.append(bR)
            beta_avg.append(0.5 * (bL + bR))
        else:
            # For one-span loading, we still provide actual moment estimates but no β reference.
            # Use total load as the single point load magnitude.
            Pspan_N = abs(Ptot_N)
            MactL_Nmm = RL * L - Pspan_N * (L / 2.0)
            MactR_Nmm = RR * L - Pspan_N * (L / 2.0)
            M_act_L_kNm.append(abs(MactL_Nmm) / 1.0e6)
            M_act_R_kNm.append(abs(MactR_Nmm) / 1.0e6)
            M_elastic_kNm.append(None)
            beta_L.append(None)
            beta_R.append(None)
            beta_avg.append(None)

    return {
        "ok": True,
        "P_total_kN": P_total_kN,
        "M_elastic_kNm": M_elastic_kNm,
        "M_actual_left_kNm": M_act_L_kNm,
        "M_actual_right_kNm": M_act_R_kNm,
        "beta_left_pct": beta_L,
        "beta_right_pct": beta_R,
        "beta_avg_pct": beta_avg,
        "load_span": load_span,
        "file": str(f),
    }
