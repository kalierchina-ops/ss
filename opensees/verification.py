# -*- coding: utf-8 -*-
"""
Verification Module for BridgeJointSuite
=========================================

Automated comparison between 3D analysis results and Section Analysis results.
Provides quantitative metrics to verify the accuracy of the moment-curvature behavior.

Author: Code Review Module
Version: 1.0
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


def _find_yield_point(M: List[float], kappa: List[float], 
                      yield_ratio: float = 0.7) -> Tuple[Optional[float], Optional[float]]:
    """
    Find yield point using the 0.7 EI method (secant stiffness drop to 70% of initial).
    
    Returns:
        (M_yield, kappa_yield) or (None, None) if not found
    """
    if len(M) < 5 or len(kappa) < 5:
        return None, None
    
    # Calculate initial stiffness from first few points
    valid_pairs = [(m, k) for m, k in zip(M[:10], kappa[:10]) if abs(k) > 1e-12]
    if len(valid_pairs) < 3:
        return None, None
    
    EI_0 = np.mean([abs(m/k) for m, k in valid_pairs])
    
    # Find where secant stiffness drops to yield_ratio * EI_0
    for i in range(5, len(M)):
        if abs(kappa[i]) < 1e-12:
            continue
        EI_sec = abs(M[i] / kappa[i])
        if EI_sec <= yield_ratio * EI_0:
            return M[i], kappa[i]
    
    return None, None


def _compute_initial_stiffness(M: List[float], kappa: List[float], 
                                n_points: int = 5) -> float:
    """
    Compute initial elastic stiffness EI from first n_points.
    
    Returns:
        EI in consistent units (moment/curvature)
    """
    valid_pairs = []
    for m, k in zip(M[:n_points], kappa[:n_points]):
        if abs(k) > 1e-12:
            valid_pairs.append(abs(m / k))
    
    if not valid_pairs:
        return 0.0
    
    return float(np.mean(valid_pairs))


def compute_verification_metrics(
    mphi_3d: Dict[str, Any],
    section_results: Dict[str, Any],
    region: str = "hogging"
) -> Dict[str, Any]:
    """
    Compute verification metrics comparing 3D results with Section Analysis.
    
    Args:
        mphi_3d: Result from read_mphi_3d() - should contain 'hogging' and/or 'sagging'
        section_results: Result from compute_composite_mk() or compute_rc_mk()
        region: Either 'hogging' or 'sagging'
    
    Returns:
        Dictionary with verification metrics:
        - EI_match_pct: Percentage match of initial stiffness
        - My_diff_pct: Percentage difference in yield moment
        - Mu_diff_pct: Percentage difference in ultimate moment
        - status: 'OK', 'WARNING', or 'CHECK_REQUIRED'
        - details: Additional diagnostic information
    """
    result = {
        "region": region,
        "status": "UNKNOWN",
        "warnings": [],
        "details": {},
    }
    
    # Extract 3D data
    data_3d = mphi_3d.get(region, {})
    kappa_3d = data_3d.get("phi_1_per_mm", [])
    M_3d = data_3d.get("M_kNm", [])
    axis_3d = data_3d.get("axis", "Unknown")
    
    if not kappa_3d or not M_3d:
        result["status"] = "ERROR"
        result["error"] = f"No 3D data available for {region}"
        return result
    
    # Extract Section data
    kappa_sec = section_results.get("kappa", [])
    M_sec_raw = section_results.get("moment", [])
    
    if not isinstance(kappa_sec, np.ndarray):
        kappa_sec = np.array(kappa_sec) if kappa_sec else np.array([])
    if not isinstance(M_sec_raw, np.ndarray):
        M_sec_raw = np.array(M_sec_raw) if M_sec_raw else np.array([])
    
    if len(kappa_sec) == 0 or len(M_sec_raw) == 0:
        result["status"] = "ERROR"
        result["error"] = f"No Section Analysis data available for {region}"
        return result
    
    # Convert Section moment to kN·m (from N·mm)
    M_sec = [abs(m) / 1e6 for m in M_sec_raw]
    kappa_sec = [abs(k) for k in kappa_sec]
    
    # Make 3D values positive for comparison
    kappa_3d = [abs(k) for k in kappa_3d]
    M_3d = [abs(m) for m in M_3d]
    
    # ====== 1. ELASTIC STIFFNESS CHECK ======
    EI_3d = _compute_initial_stiffness(M_3d, kappa_3d, n_points=5)
    EI_sec = _compute_initial_stiffness(M_sec, kappa_sec, n_points=5)
    
    if EI_3d > 0 and EI_sec > 0:
        EI_match_pct = 100.0 * min(EI_3d, EI_sec) / max(EI_3d, EI_sec)
    else:
        EI_match_pct = 0.0
    
    result["EI_3D_kNm2"] = EI_3d
    result["EI_Section_kNm2"] = EI_sec
    result["EI_match_pct"] = EI_match_pct
    
    if EI_match_pct < 75:
        result["warnings"].append(f"EI mismatch: {EI_match_pct:.1f}% (check dimensions/units)")
    
    # ====== 2. YIELD MOMENT CHECK ======
    My_3d, ky_3d = _find_yield_point(M_3d, kappa_3d)
    My_sec, ky_sec = _find_yield_point(M_sec, kappa_sec)
    
    result["My_3D_kNm"] = My_3d
    result["My_Section_kNm"] = My_sec
    
    if My_3d is not None and My_sec is not None and My_sec > 0:
        My_diff_pct = 100.0 * abs(My_3d - My_sec) / My_sec
        result["My_diff_pct"] = My_diff_pct
        if My_diff_pct > 20:
            result["warnings"].append(f"My diff: {My_diff_pct:.1f}% (check fy or rebar/plate location)")
    else:
        result["My_diff_pct"] = None
    
    # ====== 3. ULTIMATE MOMENT CHECK ======
    Mu_3d = max(M_3d) if M_3d else 0.0
    Mu_sec = max(M_sec) if M_sec else 0.0
    
    result["Mu_3D_kNm"] = Mu_3d
    result["Mu_Section_kNm"] = Mu_sec
    
    if Mu_sec > 0:
        Mu_diff_pct = 100.0 * abs(Mu_3d - Mu_sec) / Mu_sec
        result["Mu_diff_pct"] = Mu_diff_pct
        if Mu_diff_pct > 15:
            result["warnings"].append(f"Mu diff: {Mu_diff_pct:.1f}% (may be due to P-effect in 3D)")
    else:
        result["Mu_diff_pct"] = None
    
    # ====== 4. AXIS CHECK ======
    result["axis_3D"] = axis_3d
    result["details"]["n_points_3D"] = len(M_3d)
    result["details"]["n_points_Section"] = len(M_sec)
    
    # Expected axis for vertical bending
    expected_axis = "Z"  # Bending in X-Y plane → rotation about Z
    if axis_3d != expected_axis:
        result["warnings"].append(f"Axis is {axis_3d}, expected {expected_axis} for vertical bending")
    
    # ====== 5. DETERMINE OVERALL STATUS ======
    if EI_match_pct >= 85 and len(result["warnings"]) == 0:
        result["status"] = "OK"
    elif EI_match_pct >= 75 and len(result["warnings"]) <= 1:
        result["status"] = "WARNING"
    else:
        result["status"] = "CHECK_REQUIRED"
    
    return result


def verify_sign_convention(mphi_3d_signed: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verify that hogging and sagging have correct sign conventions.
    
    Args:
        mphi_3d_signed: Result from read_mphi_3d(make_positive=False)
    
    Returns:
        Sign convention analysis
    """
    result = {
        "hogging_sign": None,
        "sagging_sign": None,
        "consistent": False,
        "notes": [],
    }
    
    # Check hogging
    hog = mphi_3d_signed.get("hogging", {})
    M_hog = hog.get("M_kNm", [])
    if M_hog:
        # Find dominant sign
        pos_count = sum(1 for m in M_hog if m > 0)
        neg_count = sum(1 for m in M_hog if m < 0)
        result["hogging_sign"] = "positive" if pos_count > neg_count else "negative"
    
    # Check sagging
    sag = mphi_3d_signed.get("sagging", {})
    M_sag = sag.get("M_kNm", [])
    if M_sag:
        pos_count = sum(1 for m in M_sag if m > 0)
        neg_count = sum(1 for m in M_sag if m < 0)
        result["sagging_sign"] = "positive" if pos_count > neg_count else "negative"
    
    # Check consistency
    if result["hogging_sign"] and result["sagging_sign"]:
        # Typically hogging and sagging should have opposite signs
        if result["hogging_sign"] != result["sagging_sign"]:
            result["consistent"] = True
            result["notes"].append("Signs are opposite (expected for hogging vs sagging)")
        else:
            result["consistent"] = False
            result["notes"].append("WARNING: Same sign for hogging and sagging - check loading direction")
    
    return result


def generate_verification_report(
    run_dir: Path,
    section_hog: Dict[str, Any],
    section_sag: Dict[str, Any],
) -> str:
    """
    Generate a text-based verification report.
    
    Args:
        run_dir: Path to the 3D analysis results
        section_hog: Results from composite section analysis (hogging)
        section_sag: Results from RC section analysis (sagging)
    
    Returns:
        Formatted report string
    """
    from .post_3d import read_mphi_3d
    
    lines = []
    lines.append("=" * 60)
    lines.append("VERIFICATION REPORT: 3D Model vs Section Analysis")
    lines.append("=" * 60)
    lines.append("")
    
    try:
        mphi_3d = read_mphi_3d(run_dir, make_positive=True)
    except Exception as e:
        lines.append(f"ERROR: Could not read 3D results: {e}")
        return "\n".join(lines)
    
    # Hogging verification
    lines.append("─" * 60)
    lines.append("HOGGING REGION (Composite Section)")
    lines.append("─" * 60)
    
    hog_metrics = compute_verification_metrics(mphi_3d, section_hog, "hogging")
    lines.append(f"Status: {hog_metrics['status']}")
    lines.append(f"Axis (3D): {hog_metrics.get('axis_3D', 'N/A')}")
    lines.append("")
    lines.append(f"EI Match: {hog_metrics.get('EI_match_pct', 0):.1f}%")
    lines.append(f"  - EI (3D):      {hog_metrics.get('EI_3D_kNm2', 0):.2f} kN·m²")
    lines.append(f"  - EI (Section): {hog_metrics.get('EI_Section_kNm2', 0):.2f} kN·m²")
    lines.append("")
    
    if hog_metrics.get("My_3D_kNm") is not None:
        lines.append(f"Yield Moment:")
        lines.append(f"  - My (3D):      {hog_metrics.get('My_3D_kNm', 0):.2f} kN·m")
        lines.append(f"  - My (Section): {hog_metrics.get('My_Section_kNm', 0):.2f} kN·m")
        if hog_metrics.get("My_diff_pct") is not None:
            lines.append(f"  - Difference:   {hog_metrics.get('My_diff_pct', 0):.1f}%")
    
    lines.append("")
    lines.append(f"Ultimate Moment:")
    lines.append(f"  - Mu (3D):      {hog_metrics.get('Mu_3D_kNm', 0):.2f} kN·m")
    lines.append(f"  - Mu (Section): {hog_metrics.get('Mu_Section_kNm', 0):.2f} kN·m")
    if hog_metrics.get("Mu_diff_pct") is not None:
        lines.append(f"  - Difference:   {hog_metrics.get('Mu_diff_pct', 0):.1f}%")
    
    if hog_metrics.get("warnings"):
        lines.append("")
        lines.append("⚠️ Warnings:")
        for w in hog_metrics["warnings"]:
            lines.append(f"   - {w}")
    
    # Sagging verification
    lines.append("")
    lines.append("─" * 60)
    lines.append("SAGGING REGION (RC Section)")
    lines.append("─" * 60)
    
    sag_metrics = compute_verification_metrics(mphi_3d, section_sag, "sagging")
    lines.append(f"Status: {sag_metrics['status']}")
    lines.append(f"Axis (3D): {sag_metrics.get('axis_3D', 'N/A')}")
    lines.append("")
    lines.append(f"EI Match: {sag_metrics.get('EI_match_pct', 0):.1f}%")
    lines.append(f"  - EI (3D):      {sag_metrics.get('EI_3D_kNm2', 0):.2f} kN·m²")
    lines.append(f"  - EI (Section): {sag_metrics.get('EI_Section_kNm2', 0):.2f} kN·m²")
    lines.append("")
    
    if sag_metrics.get("My_3D_kNm") is not None:
        lines.append(f"Yield Moment:")
        lines.append(f"  - My (3D):      {sag_metrics.get('My_3D_kNm', 0):.2f} kN·m")
        lines.append(f"  - My (Section): {sag_metrics.get('My_Section_kNm', 0):.2f} kN·m")
        if sag_metrics.get("My_diff_pct") is not None:
            lines.append(f"  - Difference:   {sag_metrics.get('My_diff_pct', 0):.1f}%")
    
    lines.append("")
    lines.append(f"Ultimate Moment:")
    lines.append(f"  - Mu (3D):      {sag_metrics.get('Mu_3D_kNm', 0):.2f} kN·m")
    lines.append(f"  - Mu (Section): {sag_metrics.get('Mu_Section_kNm', 0):.2f} kN·m")
    if sag_metrics.get("Mu_diff_pct") is not None:
        lines.append(f"  - Difference:   {sag_metrics.get('Mu_diff_pct', 0):.1f}%")
    
    if sag_metrics.get("warnings"):
        lines.append("")
        lines.append("⚠️ Warnings:")
        for w in sag_metrics["warnings"]:
            lines.append(f"   - {w}")
    
    # Overall assessment
    lines.append("")
    lines.append("=" * 60)
    lines.append("OVERALL ASSESSMENT")
    lines.append("=" * 60)
    
    all_ok = (hog_metrics["status"] == "OK" and sag_metrics["status"] == "OK")
    has_warnings = (hog_metrics["status"] == "WARNING" or sag_metrics["status"] == "WARNING")
    
    if all_ok:
        lines.append("✅ VERIFICATION PASSED")
        lines.append("   3D model results are consistent with Section Analysis.")
    elif has_warnings:
        lines.append("⚠️ VERIFICATION PASSED WITH WARNINGS")
        lines.append("   Review the warnings above.")
    else:
        lines.append("❌ VERIFICATION REQUIRES ATTENTION")
        lines.append("   Significant discrepancies detected. Check:")
        lines.append("   - Section dimensions (H, B)")
        lines.append("   - Material properties (fc, fy)")
        lines.append("   - Reinforcement/plate layout")
        lines.append("   - Units consistency (mm vs m)")
    
    lines.append("")
    lines.append("=" * 60)
    
    return "\n".join(lines)


# ============================================================================
# Integration helpers for GUI
# ============================================================================

def quick_verify(run_dir: str | Path, params: dict) -> Dict[str, Any]:
    """
    Quick verification using GUI parameters.
    
    Args:
        run_dir: Path to 3D analysis results
        params: GUI parameter dictionary
    
    Returns:
        Summary verification dict
    """
    from .post_3d import read_mphi_3d
    from .moment_curvature import (
        extract_composite_params_from_gui,
        extract_rc_params_from_gui,
        compute_composite_mk,
        compute_rc_mk,
    )
    
    run_dir = Path(run_dir)
    
    # Get OpenSees path (assume it's in PATH or standard location)
    import shutil
    opensees_exe = shutil.which("OpenSees") or shutil.which("opensees")
    if not opensees_exe:
        return {"error": "OpenSees executable not found"}
    
    try:
        # Read 3D results
        mphi_3d = read_mphi_3d(run_dir, make_positive=True)
        
        # Run section analyses
        comp_params = extract_composite_params_from_gui(params)
        rc_params = extract_rc_params_from_gui(params)
        
        hog_result = compute_composite_mk(comp_params, opensees_exe)
        sag_result = compute_rc_mk(rc_params, opensees_exe)
        
        # Compute metrics
        hog_metrics = compute_verification_metrics(mphi_3d, hog_result, "hogging")
        sag_metrics = compute_verification_metrics(mphi_3d, sag_result, "sagging")
        
        return {
            "hogging": hog_metrics,
            "sagging": sag_metrics,
            "overall_status": "OK" if (hog_metrics["status"] == "OK" and 
                                        sag_metrics["status"] == "OK") else "CHECK_REQUIRED",
        }
        
    except Exception as e:
        return {"error": str(e)}
