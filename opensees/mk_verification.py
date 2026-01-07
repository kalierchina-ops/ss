# -*- coding: utf-8 -*-
"""
Moment-Curvature Verification Module
=====================================

This module provides verification tools to compare M-κ curves from:
1. 3D Analysis (actual behavior from full model)
2. Section Tool (theoretical capacity from isolated section)

Implements 4 key verification tests:
(A) Elastic stiffness check (EI comparison)
(B) Yield moment check (My comparison)
(C) Ultimate moment check (Mu comparison)
(D) Sign/axis consistency check (without abs())

Author: Bridge Joint Suite Verification
Units: N, mm, MPa (kN·m for moments)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


@dataclass
class VerificationResult:
    """Result of M-κ verification between 3D and Section analyses."""
    
    # General info
    section_type: str  # "hogging" or "sagging"
    passed: bool
    warnings: List[str]
    
    # (A) Elastic stiffness check
    EI_3d: float  # kN·m²
    EI_section: float  # kN·m²
    EI_ratio: float  # 3D/Section
    EI_diff_pct: float  # Percent difference
    EI_check_passed: bool
    
    # (B) Yield moment check
    My_3d: float  # kN·m
    My_section: float  # kN·m
    My_ratio: float
    My_diff_pct: float
    My_check_passed: bool
    
    # (C) Ultimate moment check
    Mu_3d: float  # kN·m
    Mu_section: float  # kN·m
    Mu_ratio: float
    Mu_diff_pct: float
    Mu_check_passed: bool
    
    # (D) Sign/axis check
    axis_3d: str  # "Y" or "Z"
    sign_consistent: bool
    sign_check_note: str
    
    # Summary
    overall_grade: str  # "EXCELLENT", "GOOD", "ACCEPTABLE", "WARNING", "FAIL"
    recommendations: List[str]


def _estimate_EI_from_curve(phi: List[float], M: List[float], 
                            n_points: int = 10) -> Tuple[float, float]:
    """
    Estimate elastic stiffness EI from initial M-κ points.
    
    Uses linear regression on the first n_points (or until curvature > 1e-5).
    
    Returns:
        (EI in kN·m², R² correlation)
    """
    if len(phi) < 3 or len(M) < 3:
        return 0.0, 0.0
    
    # Take first n_points in the elastic region
    n = min(n_points, len(phi))
    
    # Filter to ensure we're in elastic region (small curvature)
    elastic_idx = []
    for i in range(n):
        if abs(phi[i]) < 1e-5 and abs(phi[i]) > 1e-12:  # Avoid very small values
            elastic_idx.append(i)
    
    if len(elastic_idx) < 3:
        # Fallback: just use first few points
        elastic_idx = list(range(min(5, n)))
    
    if len(elastic_idx) < 2:
        return 0.0, 0.0
    
    x = np.array([abs(phi[i]) for i in elastic_idx])
    y = np.array([abs(M[i]) for i in elastic_idx])
    
    # Filter out zeros
    mask = (x > 1e-15) & (y > 1e-6)
    x = x[mask]
    y = y[mask]
    
    if len(x) < 2:
        return 0.0, 0.0
    
    # Linear regression: M = EI * κ
    # Slope = EI (in kN·m² if M is in kN·m and κ is in 1/mm)
    # Note: κ in 1/mm, M in kN·m, so EI = M/κ is in kN·m / (1/mm) = kN·m·mm = kN·m²/1000
    # We multiply by 1e6 to get kN·m² (since 1/mm = 1000/m)
    
    try:
        slope, intercept = np.polyfit(x, y, 1)
        EI = slope  # kN·m per (1/mm) = kN·mm
        
        # R² calculation
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        return float(EI), float(r2)
    except Exception:
        return 0.0, 0.0


def _estimate_My_from_curve(phi: List[float], M: List[float], 
                            EI: float) -> Tuple[float, float]:
    """
    Estimate yield moment My from M-κ curve.
    
    Uses the tangent stiffness method: My is where tangent drops to 0.7*EI.
    
    Returns:
        (My in kN·m, kappa_y in 1/mm)
    """
    if len(phi) < 5 or len(M) < 5 or EI <= 0:
        return max([abs(m) for m in M], default=0.0), 0.0
    
    phi_abs = [abs(p) for p in phi]
    M_abs = [abs(m) for m in M]
    
    threshold = 0.7 * EI
    
    for i in range(2, len(phi_abs) - 1):
        if phi_abs[i] - phi_abs[i-1] < 1e-15:
            continue
        
        # Local tangent stiffness
        k_local = (M_abs[i] - M_abs[i-1]) / (phi_abs[i] - phi_abs[i-1])
        
        if k_local <= threshold:
            # Interpolate to find yield point
            return float(M_abs[i]), float(phi_abs[i])
    
    # If no yield detected, use peak
    i_max = int(np.argmax(M_abs))
    return float(M_abs[i_max]), float(phi_abs[i_max])


def _estimate_Mu_from_curve(phi: List[float], M: List[float]) -> Tuple[float, float]:
    """
    Estimate ultimate moment Mu (peak) from M-κ curve.
    
    Returns:
        (Mu in kN·m, kappa_u in 1/mm)
    """
    if not phi or not M:
        return 0.0, 0.0
    
    M_abs = [abs(m) for m in M]
    phi_abs = [abs(p) for p in phi]
    
    i_max = int(np.argmax(M_abs))
    return float(M_abs[i_max]), float(phi_abs[i_max])


def _check_sign_consistency(phi_raw: List[float], M_raw: List[float],
                           section_type: str) -> Tuple[bool, str]:
    """
    Check if signs are consistent with expected behavior.
    
    For hogging: kappa should be negative (top in tension)
    For sagging: kappa should be positive (bottom in tension)
    
    Returns:
        (is_consistent, note)
    """
    if not phi_raw or not M_raw:
        return True, "No data to check"
    
    # Get the sign of the majority of the curve
    n_pos_phi = sum(1 for p in phi_raw if p > 0)
    n_neg_phi = sum(1 for p in phi_raw if p < 0)
    n_pos_M = sum(1 for m in M_raw if m > 0)
    n_neg_M = sum(1 for m in M_raw if m < 0)
    
    phi_sign = "positive" if n_pos_phi > n_neg_phi else "negative"
    M_sign = "positive" if n_pos_M > n_neg_M else "negative"
    
    if section_type.lower() == "hogging":
        # Hogging: expect negative curvature (convention dependent)
        # Key check: M and κ should have consistent signs (same or opposite based on convention)
        consistent = (phi_sign == M_sign) or (n_pos_phi == 0 and n_neg_phi == 0)
        note = f"Hogging: κ is {phi_sign}, M is {M_sign}"
        if not consistent:
            note += " - SIGN MISMATCH may indicate axis flip"
    else:
        # Sagging: expect positive curvature
        consistent = (phi_sign == M_sign) or (n_pos_phi == 0 and n_neg_phi == 0)
        note = f"Sagging: κ is {phi_sign}, M is {M_sign}"
        if not consistent:
            note += " - SIGN MISMATCH may indicate axis flip"
    
    return consistent, note


def verify_mk_curves(
    phi_3d: List[float],
    M_3d: List[float],
    phi_section: List[float],
    M_section: List[float],
    section_type: str = "hogging",
    axis_3d: str = "auto",
    phi_3d_raw: Optional[List[float]] = None,
    M_3d_raw: Optional[List[float]] = None,
    tolerance_EI: float = 0.25,  # 25% tolerance
    tolerance_My: float = 0.20,  # 20% tolerance
    tolerance_Mu: float = 0.15,  # 15% tolerance
) -> VerificationResult:
    """
    Verify M-κ curve from 3D analysis against Section tool results.
    
    Args:
        phi_3d: Curvature from 3D analysis (1/mm), absolute values
        M_3d: Moment from 3D analysis (kN·m), absolute values
        phi_section: Curvature from Section tool (1/mm), absolute values
        M_section: Moment from Section tool (kN·m), absolute values
        section_type: "hogging" or "sagging"
        axis_3d: Detected bending axis from 3D ("Y", "Z", or "auto")
        phi_3d_raw: Original signed curvature (for sign check)
        M_3d_raw: Original signed moment (for sign check)
        tolerance_EI: Tolerance for EI comparison (fraction)
        tolerance_My: Tolerance for My comparison (fraction)
        tolerance_Mu: Tolerance for Mu comparison (fraction)
    
    Returns:
        VerificationResult with all checks
    """
    warnings = []
    recommendations = []
    
    # === (A) Elastic Stiffness Check ===
    EI_3d, r2_3d = _estimate_EI_from_curve(phi_3d, M_3d)
    EI_section, r2_section = _estimate_EI_from_curve(phi_section, M_section)
    
    if EI_section > 0:
        EI_ratio = EI_3d / EI_section
        EI_diff_pct = abs(EI_ratio - 1.0) * 100
    else:
        EI_ratio = 0.0
        EI_diff_pct = 100.0
    
    EI_check_passed = abs(EI_ratio - 1.0) <= tolerance_EI if EI_section > 0 else False
    
    if not EI_check_passed:
        if EI_diff_pct > 50:
            warnings.append(f"CRITICAL: EI mismatch {EI_diff_pct:.1f}% - check dimensions (H/B), units, or axis mapping")
        else:
            warnings.append(f"EI difference {EI_diff_pct:.1f}% exceeds {tolerance_EI*100:.0f}% tolerance")
        recommendations.append("Verify beam dimensions (H, B) match between 3D model and Section tool")
        recommendations.append("Check unit consistency (mm vs m)")
    
    # === (B) Yield Moment Check ===
    My_3d, kappa_y_3d = _estimate_My_from_curve(phi_3d, M_3d, EI_3d)
    My_section, kappa_y_section = _estimate_My_from_curve(phi_section, M_section, EI_section)
    
    if My_section > 0:
        My_ratio = My_3d / My_section
        My_diff_pct = abs(My_ratio - 1.0) * 100
    else:
        My_ratio = 0.0
        My_diff_pct = 100.0
    
    My_check_passed = abs(My_ratio - 1.0) <= tolerance_My if My_section > 0 else False
    
    if not My_check_passed:
        warnings.append(f"My difference {My_diff_pct:.1f}% exceeds {tolerance_My*100:.0f}% tolerance")
        recommendations.append("Check fy (steel yield strength) and Es (elastic modulus)")
        recommendations.append("Verify rebar/plate positions and cover dimensions")
    
    # === (C) Ultimate Moment Check ===
    Mu_3d, kappa_u_3d = _estimate_Mu_from_curve(phi_3d, M_3d)
    Mu_section, kappa_u_section = _estimate_Mu_from_curve(phi_section, M_section)
    
    if Mu_section > 0:
        Mu_ratio = Mu_3d / Mu_section
        Mu_diff_pct = abs(Mu_ratio - 1.0) * 100
    else:
        Mu_ratio = 0.0
        Mu_diff_pct = 100.0
    
    Mu_check_passed = abs(Mu_ratio - 1.0) <= tolerance_Mu if Mu_section > 0 else False
    
    if not Mu_check_passed:
        if Mu_3d > Mu_section * 1.3:
            warnings.append(f"3D Mu is {Mu_diff_pct:.1f}% higher than Section - possible axial force effect (P-M interaction)")
        elif Mu_3d < Mu_section * 0.7:
            warnings.append(f"3D Mu is {Mu_diff_pct:.1f}% lower than Section - check fiber layout or shear effects")
        else:
            warnings.append(f"Mu difference {Mu_diff_pct:.1f}% exceeds {tolerance_Mu*100:.0f}% tolerance")
    
    # === (D) Sign/Axis Check ===
    if phi_3d_raw is not None and M_3d_raw is not None:
        sign_consistent, sign_note = _check_sign_consistency(phi_3d_raw, M_3d_raw, section_type)
    else:
        sign_consistent = True
        sign_note = "Raw data not available for sign check"
    
    if not sign_consistent:
        warnings.append("Sign/axis inconsistency detected - verify local axis orientation")
        recommendations.append("Check geomTransf and section local axes in 3D model")
    
    # === Overall Grade ===
    n_passed = sum([EI_check_passed, My_check_passed, Mu_check_passed, sign_consistent])
    
    if n_passed == 4 and max(EI_diff_pct, My_diff_pct, Mu_diff_pct) < 10:
        overall_grade = "EXCELLENT"
    elif n_passed == 4:
        overall_grade = "GOOD"
    elif n_passed >= 3:
        overall_grade = "ACCEPTABLE"
    elif n_passed >= 2:
        overall_grade = "WARNING"
    else:
        overall_grade = "FAIL"
    
    overall_passed = n_passed >= 3
    
    return VerificationResult(
        section_type=section_type,
        passed=overall_passed,
        warnings=warnings,
        
        EI_3d=EI_3d,
        EI_section=EI_section,
        EI_ratio=EI_ratio,
        EI_diff_pct=EI_diff_pct,
        EI_check_passed=EI_check_passed,
        
        My_3d=My_3d,
        My_section=My_section,
        My_ratio=My_ratio,
        My_diff_pct=My_diff_pct,
        My_check_passed=My_check_passed,
        
        Mu_3d=Mu_3d,
        Mu_section=Mu_section,
        Mu_ratio=Mu_ratio,
        Mu_diff_pct=Mu_diff_pct,
        Mu_check_passed=Mu_check_passed,
        
        axis_3d=axis_3d,
        sign_consistent=sign_consistent,
        sign_check_note=sign_note,
        
        overall_grade=overall_grade,
        recommendations=recommendations,
    )


def format_verification_report(
    result_hog: Optional[VerificationResult],
    result_sag: Optional[VerificationResult],
    include_recommendations: bool = True,
) -> str:
    """
    Format verification results as a readable report.
    
    Args:
        result_hog: Verification result for hogging section
        result_sag: Verification result for sagging section
        include_recommendations: Whether to include recommendations
    
    Returns:
        Formatted text report
    """
    lines = []
    lines.append("=" * 70)
    lines.append("M-κ VERIFICATION REPORT")
    lines.append("=" * 70)
    lines.append("")
    
    def _add_section(result: VerificationResult):
        section_name = result.section_type.upper()
        grade_emoji = {
            "EXCELLENT": "✓✓",
            "GOOD": "✓",
            "ACCEPTABLE": "~",
            "WARNING": "⚠",
            "FAIL": "✗",
        }.get(result.overall_grade, "?")
        
        lines.append(f"--- {section_name} Section [{result.overall_grade}] {grade_emoji} ---")
        lines.append("")
        
        # EI Check
        ei_status = "✓ PASS" if result.EI_check_passed else "✗ FAIL"
        lines.append(f"(A) Elastic Stiffness (EI):")
        lines.append(f"    3D:      {result.EI_3d:.2f} kN·mm")
        lines.append(f"    Section: {result.EI_section:.2f} kN·mm")
        lines.append(f"    Ratio:   {result.EI_ratio:.3f} ({result.EI_diff_pct:.1f}% diff) {ei_status}")
        lines.append("")
        
        # My Check
        my_status = "✓ PASS" if result.My_check_passed else "✗ FAIL"
        lines.append(f"(B) Yield Moment (My):")
        lines.append(f"    3D:      {result.My_3d:.2f} kN·m")
        lines.append(f"    Section: {result.My_section:.2f} kN·m")
        lines.append(f"    Ratio:   {result.My_ratio:.3f} ({result.My_diff_pct:.1f}% diff) {my_status}")
        lines.append("")
        
        # Mu Check
        mu_status = "✓ PASS" if result.Mu_check_passed else "✗ FAIL"
        lines.append(f"(C) Ultimate Moment (Mu):")
        lines.append(f"    3D:      {result.Mu_3d:.2f} kN·m")
        lines.append(f"    Section: {result.Mu_section:.2f} kN·m")
        lines.append(f"    Ratio:   {result.Mu_ratio:.3f} ({result.Mu_diff_pct:.1f}% diff) {mu_status}")
        lines.append("")
        
        # Sign Check
        sign_status = "✓ PASS" if result.sign_consistent else "⚠ CHECK"
        lines.append(f"(D) Sign/Axis Consistency:")
        lines.append(f"    3D Axis: {result.axis_3d}")
        lines.append(f"    Status:  {result.sign_check_note} {sign_status}")
        lines.append("")
        
        # Warnings
        if result.warnings:
            lines.append("WARNINGS:")
            for w in result.warnings:
                lines.append(f"  ⚠ {w}")
            lines.append("")
        
        # Recommendations
        if include_recommendations and result.recommendations:
            lines.append("RECOMMENDATIONS:")
            for r in result.recommendations:
                lines.append(f"  → {r}")
            lines.append("")
    
    if result_hog:
        _add_section(result_hog)
    
    if result_sag:
        _add_section(result_sag)
    
    # Summary
    lines.append("=" * 70)
    lines.append("SUMMARY")
    lines.append("=" * 70)
    
    if result_hog and result_sag:
        both_passed = result_hog.passed and result_sag.passed
        status = "VERIFICATION PASSED" if both_passed else "VERIFICATION NEEDS REVIEW"
        lines.append(f"Hogging: {result_hog.overall_grade}")
        lines.append(f"Sagging: {result_sag.overall_grade}")
        lines.append(f"Overall: {status}")
    elif result_hog:
        lines.append(f"Hogging: {result_hog.overall_grade}")
        status = "VERIFICATION PASSED" if result_hog.passed else "NEEDS REVIEW"
        lines.append(f"Overall: {status}")
    elif result_sag:
        lines.append(f"Sagging: {result_sag.overall_grade}")
        status = "VERIFICATION PASSED" if result_sag.passed else "NEEDS REVIEW"
        lines.append(f"Overall: {status}")
    
    lines.append("")
    lines.append("Note: 3D results may differ from Section tool due to:")
    lines.append("  - Axial force (P-M interaction) in 3D model")
    lines.append("  - Shear and connection effects")
    lines.append("  - Different integration points")
    lines.append("A 10-20% difference is typically acceptable.")
    lines.append("=" * 70)
    
    return "\n".join(lines)


def run_full_verification(
    run_dir: str,
    section_hog_result: Optional[Dict] = None,
    section_sag_result: Optional[Dict] = None,
) -> Tuple[Optional[VerificationResult], Optional[VerificationResult], str]:
    """
    Run full verification comparing 3D results to Section tool results.
    
    Args:
        run_dir: Path to 3D analysis run directory
        section_hog_result: Section tool result for hogging (from compute_composite_mk)
        section_sag_result: Section tool result for sagging (from compute_rc_mk)
    
    Returns:
        (hogging_result, sagging_result, report_text)
    """
    from pathlib import Path
    
    # Import post_3d functions
    try:
        from . import post_3d
    except ImportError:
        import post_3d
    
    run_dir = Path(run_dir)
    
    # Read 3D M-κ results (with make_positive=False for sign check)
    try:
        mphi_raw = post_3d.read_mphi_3d_series(run_dir, make_positive=False)
        mphi_pos = post_3d.read_mphi_3d(run_dir, make_positive=True)
    except Exception as e:
        return None, None, f"Error reading 3D results: {e}"
    
    result_hog = None
    result_sag = None
    
    # Hogging verification
    if section_hog_result and section_hog_result.get("success"):
        hog_3d = mphi_pos.get("hogging", {})
        hog_raw = mphi_raw.get("hogging", {})
        
        phi_3d = hog_3d.get("phi_1_per_mm", [])
        M_3d = hog_3d.get("M_kNm", [])
        axis_3d = hog_3d.get("axis", "auto")
        
        # Section tool results (convert if needed)
        kappa_sec = section_hog_result.get("kappa", [])
        moment_sec = section_hog_result.get("moment", [])
        
        # Convert N·mm to kN·m if needed
        if moment_sec and max(abs(m) for m in moment_sec) > 1e6:
            moment_sec = [m / 1e6 for m in moment_sec]
        
        if phi_3d and M_3d and len(kappa_sec) > 0 and len(moment_sec) > 0:
            result_hog = verify_mk_curves(
                phi_3d=phi_3d,
                M_3d=M_3d,
                phi_section=list(kappa_sec),
                M_section=list(moment_sec),
                section_type="hogging",
                axis_3d=axis_3d,
                phi_3d_raw=hog_raw.get("phi_1_per_mm"),
                M_3d_raw=hog_raw.get("M_kNm"),
            )
    
    # Sagging verification
    if section_sag_result and section_sag_result.get("success"):
        sag_3d = mphi_pos.get("sagging", {})
        sag_raw = mphi_raw.get("sagging", {})
        
        phi_3d = sag_3d.get("phi_1_per_mm", [])
        M_3d = sag_3d.get("M_kNm", [])
        axis_3d = sag_3d.get("axis", "auto")
        
        kappa_sec = section_sag_result.get("kappa", [])
        moment_sec = section_sag_result.get("moment", [])
        
        if moment_sec and max(abs(m) for m in moment_sec) > 1e6:
            moment_sec = [m / 1e6 for m in moment_sec]
        
        if phi_3d and M_3d and len(kappa_sec) > 0 and len(moment_sec) > 0:
            result_sag = verify_mk_curves(
                phi_3d=phi_3d,
                M_3d=M_3d,
                phi_section=list(kappa_sec),
                M_section=list(moment_sec),
                section_type="sagging",
                axis_3d=axis_3d,
                phi_3d_raw=sag_raw.get("phi_1_per_mm"),
                M_3d_raw=sag_raw.get("M_kNm"),
            )
    
    report = format_verification_report(result_hog, result_sag)
    
    return result_hog, result_sag, report


# === Quick Summary Function for GUI Integration ===

def get_verification_summary(result: VerificationResult) -> Dict[str, Any]:
    """
    Get a dictionary summary suitable for GUI display.
    
    Returns:
        Dict with key metrics for display
    """
    return {
        "section_type": result.section_type,
        "grade": result.overall_grade,
        "passed": result.passed,
        
        "EI_match_pct": 100.0 - result.EI_diff_pct,
        "My_match_pct": 100.0 - result.My_diff_pct,
        "Mu_match_pct": 100.0 - result.Mu_diff_pct,
        
        "EI_3d": result.EI_3d,
        "EI_section": result.EI_section,
        "My_3d": result.My_3d,
        "My_section": result.My_section,
        "Mu_3d": result.Mu_3d,
        "Mu_section": result.Mu_section,
        
        "warnings": result.warnings,
        "recommendations": result.recommendations,
    }


if __name__ == "__main__":
    # Example usage / test
    print("M-κ Verification Module")
    print("=" * 50)
    print("This module provides verification tools for comparing")
    print("3D analysis M-κ curves with Section tool results.")
    print()
    print("Key functions:")
    print("  - verify_mk_curves(): Compare two M-κ curves")
    print("  - run_full_verification(): Full verification from run directory")
    print("  - format_verification_report(): Generate text report")
    print()
    print("Import this module and call run_full_verification(run_dir, section_results)")
