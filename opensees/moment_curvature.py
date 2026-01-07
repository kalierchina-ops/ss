# -*- coding: utf-8 -*-
"""
Moment-Curvature (M-κ) Analysis Module
======================================

This module provides functions to compute M-κ curves for:
1. Composite sections (Hogging): Concrete + Side plates + Top plate
2. RC sections (Sagging): Concrete + Bottom rebar

Based on fiber section analysis methodology.
Units: N, mm, MPa

Author: Integrated from Composite_MK_FIXED_FINAL_v9
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import os

import numpy as np


@dataclass
class CompositeSectionParams:
    """Parameters for composite section (Hogging - top tension)."""
    # Geometry (mm)
    Hc: float = 500.0          # Concrete depth
    Bc: float = 250.0          # Concrete width
    t_top: float = 12.0        # Top plate thickness
    t_side: float = 10.0       # Side plate thickness
    b_top: float = 270.0       # Top plate width (typically Bc + 2*t_side)
    
    # Concrete (compression only - Concrete01)
    fpc: float = 40.0          # Compressive strength (MPa) - will be negative in OpenSees
    epsc0: float = -0.003      # Strain at peak stress
    epsU: float = -0.006       # Ultimate strain
    
    # Steel plates (Steel02)
    fy_plate: float = 355.0    # Yield strength (MPa)
    Es_plate: float = 200000.0 # Elastic modulus (MPa)
    b_plate: float = 0.005     # Strain hardening ratio
    R0: float = 18.0           # Bauschinger parameter
    cR1: float = 0.925
    cR2: float = 0.15
    eps_su: float = 0.15       # Steel ultimate strain (tension rupture)
    
    # Analysis
    kappa_max: float = 2.0e-4  # Maximum curvature (1/mm)
    num_steps: int = 300       # Number of analysis steps
    nIP: int = 5               # Integration points


@dataclass
class RCSectionParams:
    """Parameters for RC section (Sagging - bottom tension)."""
    # Geometry (mm)
    h: float = 500.0           # Section depth
    b: float = 250.0           # Section width
    cover: float = 35.0        # Concrete cover
    
    # Bottom reinforcement (tension in sagging)
    n_bot: int = 4             # Number of bottom bars
    dia_bot: float = 20.0      # Bottom bar diameter (mm)
    
    # Top reinforcement (compression in sagging) - optional
    n_top: int = 2             # Number of top bars
    dia_top: float = 12.0      # Top bar diameter (mm)
    
    # Concrete (Concrete02 or Concrete01)
    fc: float = 40.0           # Compressive strength (MPa)
    Ec: float = 0.0            # Elastic modulus (0 = auto calculate)
    epsc0: float = -0.002      # Strain at peak
    epscu: float = -0.0035     # Ultimate strain
    ft: float = 0.0            # Tensile strength (0 = auto)
    
    # Rebar (Steel02)
    fy_rebar: float = 400.0    # Yield strength (MPa)
    Es_rebar: float = 200000.0 # Elastic modulus (MPa)
    b_rebar: float = 0.01      # Strain hardening ratio
    R0: float = 18.0
    cR1: float = 0.925
    cR2: float = 0.15
    eps_su: float = 0.10       # Rebar ultimate strain
    
    # Analysis
    kappa_max: float = 1.5e-4  # Maximum curvature (1/mm)
    num_steps: int = 300
    nIP: int = 5


def _calculate_fiber_divisions_composite(Hc: float, Bc: float, t_top: float, 
                                         t_side: float, b_top: float) -> Dict[str, int]:
    """Calculate adaptive fiber divisions for composite section."""
    nDivY_conc = max(20, int(round(Hc / 20.0)))
    nDivZ_conc = max(10, int(round(Bc / 20.0)))
    nDivY_side = max(25, int(round(Hc / 16.0)))
    nDivT_side = max(3, int(round(t_side / 2.5))) if t_side > 0 else 3
    nDivT_top = max(3, int(round(t_top / 2.5))) if t_top > 0 else 3
    nDivZ_top = max(10, int(round(b_top / 25.0))) if b_top > 0 else 10
    
    return {
        "conc_y": nDivY_conc,
        "conc_z": nDivZ_conc,
        "side_y": nDivY_side,
        "side_t": nDivT_side,
        "top_t": nDivT_top,
        "top_z": nDivZ_top,
    }


def _calculate_fiber_divisions_rc(h: float, b: float) -> Dict[str, int]:
    """Calculate fiber divisions for RC section."""
    nfY = max(16, int(round(h / 25.0)))
    nfZ = max(12, int(round(b / 20.0)))
    return {"nfY": nfY, "nfZ": nfZ}


def _generate_composite_tcl(params: CompositeSectionParams) -> str:
    """Generate OpenSees TCL script for composite section M-κ analysis.
    
    Composite section: Concrete + 2 side plates + TOP plate (hogging - top tension)
    """
    divs = _calculate_fiber_divisions_composite(
        params.Hc, params.Bc, params.t_top, params.t_side, params.b_top
    )
    
    # Ensure negative values for concrete strains
    fpc = -abs(params.fpc)
    epsc0 = -abs(params.epsc0)
    epsU = -abs(params.epsU)
    
    tcl = f'''# =========================================================================
# Composite M-κ Analysis (Hogging - Top Tension)
# Units: N, mm
# Section: Concrete core + 2 side plates + TOP plate
# =========================================================================

wipe
model basic -ndm 2 -ndf 3

# -------- GEOMETRY --------
set Hc {params.Hc:.14g}
set Bc {params.Bc:.14g}
set t_top {params.t_top:.14g}
set t_side {params.t_side:.14g}
set b_top {params.b_top:.14g}

# -------- CONCRETE (Concrete01 - compression only) --------
set fpc {fpc:.14g}
set epsc0 {epsc0:.14g}
set epsU {epsU:.14g}

# -------- STEEL PLATES (Steel02) --------
set fy {params.fy_plate:.14g}
set Es {params.Es_plate:.14g}
set b_iso {params.b_plate:.14g}
set R0 {params.R0:.14g}
set cR1 {params.cR1:.14g}
set cR2 {params.cR2:.14g}
set eps_su {params.eps_su:.14g}

# -------- ANALYSIS --------
set kappa_max {params.kappa_max:.14g}
set num_steps {params.num_steps}
set nIP {params.nIP}

# Fiber divisions
set nDivY_conc {divs["conc_y"]}
set nDivZ_conc {divs["conc_z"]}
set nDivY_side {divs["side_y"]}
set nDivT_side {divs["side_t"]}
set nDivT_top  {divs["top_t"]}
set nDivZ_top  {divs["top_z"]}

# Curvature sign: -1 for top tension (hogging)
set kappa_sign -1.0

puts ""
puts "========================================"
puts "Composite M-κ Analysis (Hogging)"
puts "Hc=$Hc mm, Bc=$Bc mm"
puts "Top plate: t=$t_top mm, b=$b_top mm"
puts "Side plates: t=$t_side mm"
puts "========================================"
puts ""

# -------- MATERIALS --------
uniaxialMaterial Concrete01 1 $fpc $epsc0 0.0 $epsU
uniaxialMaterial Steel02 2 $fy $Es $b_iso $R0 $cR1 $cR2

# -------- FIBER SECTION --------
section Fiber 1 {{
    # Concrete core
    patch rect 1 $nDivY_conc $nDivZ_conc \\
        [expr -$Hc/2.0] [expr -$Bc/2.0] \\
        [expr  $Hc/2.0] [expr  $Bc/2.0]

    # Left side plate
    patch rect 2 $nDivY_side $nDivT_side \\
        [expr -$Hc/2.0] [expr -$Bc/2.0 - $t_side] \\
        [expr  $Hc/2.0] [expr -$Bc/2.0]

    # Right side plate
    patch rect 2 $nDivY_side $nDivT_side \\
        [expr -$Hc/2.0] [expr  $Bc/2.0] \\
        [expr  $Hc/2.0] [expr  $Bc/2.0 + $t_side]

    # TOP plate only (no bottom plate for hogging)
    patch rect 2 $nDivT_top $nDivZ_top \\
        [expr  $Hc/2.0]          [expr -$b_top/2.0] \\
        [expr  $Hc/2.0 + $t_top] [expr  $b_top/2.0]
}}

# -------- MODEL --------
set Lbeam 1000.0
node 1 0.0 0.0
node 2 $Lbeam 0.0
fix 1 1 1 1

geomTransf Linear 1
beamIntegration Lobatto 1 1 $nIP
element forceBeamColumn 1 1 2 1 1

# -------- LOAD PATTERN --------
timeSeries Linear 1
pattern Plain 1 1 {{
    load 2 0.0 0.0 1.0
}}

# -------- ANALYSIS --------
set secMon [expr int(($nIP + 1) / 2)]

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-8 50
algorithm Newton
integrator DisplacementControl 2 3 0.0

analysis Static

set dKappa [expr $kappa_sign * $kappa_max / double($num_steps)]
set dTheta [expr $dKappa * $Lbeam]
set fhMK [open "M_kappa.out" w]

set converged_steps 0
set ruptured 0
set reachedKappa 0
set tensionSign 1
set tensionSignSet 0

# Monitor points for rupture check
set y_topMid [expr $Hc/2.0 + $t_top/2.0]
set y_sideTop [expr $Hc/2.0 - $Hc/20.0]
set strainPts [list [list $y_topMid "topPlate-mid"] [list $y_sideTop "sidePlates-top"]]

for {{set i 1}} {{$i <= $num_steps}} {{incr i}} {{
    integrator DisplacementControl 2 3 $dTheta
    set ok [analyze 1]
    
    if {{$ok != 0}} {{
        # Try modified Newton
        algorithm ModifiedNewton
        set ok [analyze 1]
        algorithm Newton
    }}
    
    if {{$ok != 0}} {{
        puts "*** Non-convergence at step $i ***"
        continue
    }}
    
    incr converged_steps
    
    # Get section response
    set secResp [eleResponse 1 section $secMon deformation]
    set secForce [eleResponse 1 section $secMon force]
    
    set eps0 [lindex $secResp 0]
    set kappa [lindex $secResp 1]
    set M [lindex $secForce 1]
    
    # Output (positive kappa and M for plotting)
    set kappaOut [expr abs($kappa)]
    set MOut [expr abs($M)]
    
    puts $fhMK "[format %.14g $kappaOut]   [format %.14g $MOut]   $i"
    
    if {{abs($kappa) >= $kappa_max}} {{
        puts "*** Target curvature reached ***"
        set reachedKappa 1
        break
    }}
    
    # Rupture check
    set epsMaxT 0.0
    foreach pt $strainPts {{
        set y [lindex $pt 0]
        set eps [expr {{$eps0 - $kappa*$y}}]
        
        if {{$tensionSignSet == 0 && $i == 1}} {{
            set tensionSign [expr {{$eps >= 0.0 ? 1 : -1}}]
            set tensionSignSet 1
        }}
        
        set epsT [expr {{$tensionSign * $eps}}]
        if {{$epsT > $epsMaxT}} {{
            set epsMaxT $epsT
        }}
    }}
    
    if {{$epsMaxT >= $eps_su}} {{
        puts "*** STEEL RUPTURE at step $i ***"
        set ruptured 1
        break
    }}
}}

close $fhMK

# Summary
set summary [open "analysis_summary.txt" w]
puts $summary "Composite M-κ Analysis (Hogging)"
puts $summary "Converged: $converged_steps / $num_steps"
puts $summary "Reached kappa: $reachedKappa"
puts $summary "Ruptured: $ruptured"
close $summary

puts ""
puts "Analysis completed: $converged_steps / $num_steps steps"
puts ""

wipe
'''
    return tcl


def _generate_rc_tcl(params: RCSectionParams) -> str:
    """Generate OpenSees TCL script for RC section M-κ analysis.
    
    RC section: Concrete + rebar (sagging - bottom tension)
    """
    divs = _calculate_fiber_divisions_rc(params.h, params.b)
    
    # Auto-calculate if needed
    Ec = params.Ec if params.Ec > 0 else 4700.0 * math.sqrt(abs(params.fc))
    ft = params.ft if params.ft > 0 else 0.62 * math.sqrt(abs(params.fc))
    Ets = Ec * 0.1
    
    # Ensure negative values
    fc = -abs(params.fc)
    epsc0 = -abs(params.epsc0)
    epscu = -abs(params.epscu)
    
    # Rebar areas
    As_bot = math.pi * (params.dia_bot ** 2) / 4.0
    As_top = math.pi * (params.dia_top ** 2) / 4.0
    
    # Rebar positions
    y_bot = -params.h / 2.0 + params.cover + params.dia_bot / 2.0
    y_top = params.h / 2.0 - params.cover - params.dia_top / 2.0
    z_start = -params.b / 2.0 + params.cover + max(params.dia_bot, params.dia_top) / 2.0
    z_end = params.b / 2.0 - params.cover - max(params.dia_bot, params.dia_top) / 2.0
    
    tcl = f'''# =========================================================================
# RC Section M-κ Analysis (Sagging - Bottom Tension)
# Units: N, mm
# Section: Concrete + Rebar
# =========================================================================

wipe
model basic -ndm 2 -ndf 3

# -------- GEOMETRY --------
set h {params.h:.14g}
set b {params.b:.14g}
set cover {params.cover:.14g}

# -------- CONCRETE (Concrete02) --------
set fc {fc:.14g}
set Ec {Ec:.14g}
set epsc0 {epsc0:.14g}
set epscu {epscu:.14g}
set ft {ft:.14g}
set Ets {Ets:.14g}

# -------- REBAR (Steel02) --------
set fy {params.fy_rebar:.14g}
set Es {params.Es_rebar:.14g}
set b_st {params.b_rebar:.14g}
set R0 {params.R0:.14g}
set cR1 {params.cR1:.14g}
set cR2 {params.cR2:.14g}
set eps_su {params.eps_su:.14g}

# -------- ANALYSIS --------
set kappa_max {params.kappa_max:.14g}
set num_steps {params.num_steps}
set nIP {params.nIP}

# Fiber divisions
set nfY {divs["nfY"]}
set nfZ {divs["nfZ"]}

# Curvature sign: +1 for bottom tension (sagging)
set kappa_sign 1.0

puts ""
puts "========================================"
puts "RC Section M-κ Analysis (Sagging)"
puts "h=$h mm, b=$b mm, cover=$cover mm"
puts "Bot rebar: {params.n_bot} x Ø{params.dia_bot:.0f} mm"
puts "Top rebar: {params.n_top} x Ø{params.dia_top:.0f} mm"
puts "========================================"
puts ""

# -------- MATERIALS --------
# Concrete02: $tag $fpc $epsc0 $fpcu $epsU $lambda $ft $Ets
uniaxialMaterial Concrete02 1 $fc $epsc0 [expr 0.85*$fc] $epscu 0.1 $ft $Ets

# Steel02
uniaxialMaterial Steel02 2 $fy $Es $b_st $R0 $cR1 $cR2

# -------- FIBER SECTION --------
section Fiber 1 {{
    # Concrete
    patch rect 1 $nfY $nfZ [expr -$h/2.0] [expr -$b/2.0] [expr $h/2.0] [expr $b/2.0]
    
    # Bottom reinforcement (tension in sagging)
    layer straight 2 {params.n_bot} {As_bot:.6g} {y_bot:.6g} {z_start:.6g} {y_bot:.6g} {z_end:.6g}
    
    # Top reinforcement (compression in sagging)
    layer straight 2 {params.n_top} {As_top:.6g} {y_top:.6g} {z_start:.6g} {y_top:.6g} {z_end:.6g}
}}

# -------- MODEL --------
set Lbeam 1000.0
node 1 0.0 0.0
node 2 $Lbeam 0.0
fix 1 1 1 1

geomTransf Linear 1
beamIntegration Lobatto 1 1 $nIP
element forceBeamColumn 1 1 2 1 1

# -------- LOAD PATTERN --------
timeSeries Linear 1
pattern Plain 1 1 {{
    load 2 0.0 0.0 1.0
}}

# -------- ANALYSIS --------
set secMon [expr int(($nIP + 1) / 2)]

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-8 50
algorithm Newton
integrator DisplacementControl 2 3 0.0

analysis Static

set dKappa [expr $kappa_sign * $kappa_max / double($num_steps)]
set dTheta [expr $dKappa * $Lbeam]
set fhMK [open "M_kappa.out" w]

set converged_steps 0
set ruptured 0
set reachedKappa 0

# Monitor point for rupture (bottom rebar)
set y_rebar {y_bot:.6g}

for {{set i 1}} {{$i <= $num_steps}} {{incr i}} {{
    integrator DisplacementControl 2 3 $dTheta
    set ok [analyze 1]
    
    if {{$ok != 0}} {{
        algorithm ModifiedNewton
        set ok [analyze 1]
        algorithm Newton
    }}
    
    if {{$ok != 0}} {{
        puts "*** Non-convergence at step $i ***"
        continue
    }}
    
    incr converged_steps
    
    set secResp [eleResponse 1 section $secMon deformation]
    set secForce [eleResponse 1 section $secMon force]
    
    set eps0 [lindex $secResp 0]
    set kappa [lindex $secResp 1]
    set M [lindex $secForce 1]
    
    set kappaOut [expr abs($kappa)]
    set MOut [expr abs($M)]
    
    puts $fhMK "[format %.14g $kappaOut]   [format %.14g $MOut]   $i"
    
    if {{abs($kappa) >= $kappa_max}} {{
        puts "*** Target curvature reached ***"
        set reachedKappa 1
        break
    }}
    
    # Rupture check (tensile strain in bottom rebar)
    set eps_rebar [expr {{$eps0 - $kappa * $y_rebar}}]
    if {{$eps_rebar >= $eps_su}} {{
        puts "*** REBAR RUPTURE at step $i ***"
        set ruptured 1
        break
    }}
}}

close $fhMK

set summary [open "analysis_summary.txt" w]
puts $summary "RC Section M-κ Analysis (Sagging)"
puts $summary "Converged: $converged_steps / $num_steps"
puts $summary "Reached kappa: $reachedKappa"
puts $summary "Ruptured: $ruptured"
close $summary

puts ""
puts "Analysis completed: $converged_steps / $num_steps steps"
puts ""

wipe
'''
    return tcl


def _safe_load_mk(path: Path) -> Optional[np.ndarray]:
    """Load M-κ data from file."""
    if not path.exists():
        return None
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except Exception:
            continue
    if not rows:
        return None
    return np.array(rows, dtype=float)


def run_mk_analysis(tcl_content: str, opensees_exe: str, work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run M-κ analysis using OpenSees.
    
    Args:
        tcl_content: OpenSees TCL script content
        opensees_exe: Path to OpenSees executable
        work_dir: Working directory (uses temp if None)
    
    Returns:
        Dictionary with 'kappa', 'moment', 'success', 'error' keys
    """
    result = {
        "kappa": np.array([]),
        "moment": np.array([]),
        "success": False,
        "error": None,
        "M_max_kNm": 0.0,
        "kappa_at_Mmax": 0.0,
    }
    
    if not opensees_exe or not Path(opensees_exe).exists():
        result["error"] = f"OpenSees executable not found: {opensees_exe}"
        return result
    
    # Create working directory
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="mk_analysis_"))
    else:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    
    tcl_path = work_dir / "analysis.tcl"
    tcl_path.write_text(tcl_content, encoding="utf-8")
    
    try:
        # Run OpenSees
        proc = subprocess.run(
            [opensees_exe, "analysis.tcl"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if proc.returncode != 0:
            result["error"] = f"OpenSees failed: {proc.stderr[:500]}"
            return result
        
        # Read results
        mk_data = _safe_load_mk(work_dir / "M_kappa.out")
        if mk_data is None or len(mk_data) == 0:
            result["error"] = "No M-κ data generated"
            return result
        
        result["kappa"] = mk_data[:, 0]
        result["moment"] = mk_data[:, 1]
        result["success"] = True
        
        # Find peak
        imax = int(np.argmax(np.abs(result["moment"])))
        result["M_max_kNm"] = abs(result["moment"][imax]) / 1e6
        result["kappa_at_Mmax"] = result["kappa"][imax]
        
    except subprocess.TimeoutExpired:
        result["error"] = "Analysis timed out"
    except Exception as e:
        result["error"] = str(e)
    
    return result


def compute_composite_mk(params: CompositeSectionParams, opensees_exe: str, 
                         work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compute M-κ curve for composite section (Hogging).
    
    Args:
        params: CompositeSectionParams object
        opensees_exe: Path to OpenSees executable
        work_dir: Working directory
    
    Returns:
        Dictionary with analysis results
    """
    tcl = _generate_composite_tcl(params)
    return run_mk_analysis(tcl, opensees_exe, work_dir)


def compute_rc_mk(params: RCSectionParams, opensees_exe: str,
                  work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compute M-κ curve for RC section (Sagging).
    
    Args:
        params: RCSectionParams object
        opensees_exe: Path to OpenSees executable
        work_dir: Working directory
    
    Returns:
        Dictionary with analysis results
    """
    tcl = _generate_rc_tcl(params)
    return run_mk_analysis(tcl, opensees_exe, work_dir)


def compute_both_mk(composite_params: CompositeSectionParams,
                    rc_params: RCSectionParams,
                    opensees_exe: str,
                    work_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Compute M-κ curves for both Hogging (composite) and Sagging (RC) sections.
    
    Args:
        composite_params: Parameters for composite section
        rc_params: Parameters for RC section
        opensees_exe: Path to OpenSees executable
        work_dir: Base working directory
    
    Returns:
        Dictionary with 'hogging' and 'sagging' results
    """
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="mk_both_"))
    else:
        work_dir = Path(work_dir)
    
    hog_dir = work_dir / "hogging"
    sag_dir = work_dir / "sagging"
    
    results = {
        "hogging": compute_composite_mk(composite_params, opensees_exe, hog_dir),
        "sagging": compute_rc_mk(rc_params, opensees_exe, sag_dir),
    }
    
    return results


# ============================================================================
# Helper functions to extract parameters from GUI inputs
# ============================================================================

def extract_composite_params_from_gui(gui_params: dict) -> CompositeSectionParams:
    """Extract CompositeSectionParams from GUI parameter dictionary.
    
    Maps the bridge joint GUI parameters to composite section parameters.
    """
    beam = gui_params.get("beam", {})
    plate = gui_params.get("plate", {})
    mats = gui_params.get("materials", {})
    
    h = float(beam.get("h", 500.0))
    b = float(beam.get("b", 250.0))
    
    t_top = float(plate.get("t_top", 12.0))
    t_side = float(plate.get("t_side", 10.0))
    
    # Top plate width: typically concrete width + 2*side plate thickness
    b_top = b + 2 * t_side
    
    # Concrete parameters
    fc = abs(float(mats.get("fc", 40.0)))
    
    # epsc0 and epscu: use defaults if 0 or not provided
    epsc0_raw = float(mats.get("epsc0", 0.0))
    epscu_raw = float(mats.get("epscu", 0.0))
    
    # Calculate defaults based on concrete strength
    # For composite sections with confined concrete
    epsc0_default = -0.002 - 0.001 * (fc / 40.0)  # Slightly more for higher fc
    epscu_default = -0.004 - 0.002 * (fc / 40.0)  # Ultimate strain
    
    epsc0 = epsc0_raw if abs(epsc0_raw) > 1e-6 else epsc0_default
    epscu = epscu_raw if abs(epscu_raw) > 1e-6 else epscu_default
    
    # Ensure negative values
    epsc0 = -abs(epsc0)
    epscu = -abs(epscu)
    
    # Steel plate parameters
    fy_plate = float(mats.get("fy_plate", 355.0))
    Es_plate = float(mats.get("plate_E", 200000.0))
    if Es_plate <= 0:
        Es_plate = 200000.0
    b_plate = float(mats.get("plate_b", 0.005))
    if b_plate <= 0:
        b_plate = 0.005
    R0 = float(mats.get("plate_R0", 18.0))
    cR1 = float(mats.get("plate_cR1", 0.925))
    cR2 = float(mats.get("plate_cR2", 0.15))
    eps_su = float(mats.get("plate_eps_u", 0.15))
    
    return CompositeSectionParams(
        Hc=h,
        Bc=b,
        t_top=t_top,
        t_side=t_side,
        b_top=b_top,
        fpc=fc,
        epsc0=epsc0,
        epsU=epscu,
        fy_plate=fy_plate,
        Es_plate=Es_plate,
        b_plate=b_plate,
        R0=R0,
        cR1=cR1,
        cR2=cR2,
        eps_su=eps_su,
    )


def extract_rc_params_from_gui(gui_params: dict) -> RCSectionParams:
    """Extract RCSectionParams from GUI parameter dictionary.
    
    Maps the bridge joint GUI parameters to RC section parameters.
    Uses sagging zone rebar configuration.
    """
    beam = gui_params.get("beam", {})
    mats = gui_params.get("materials", {})
    rebar = gui_params.get("rebar", {})
    
    h = float(beam.get("h", 500.0))
    b = float(beam.get("b", 250.0))
    cover = float(beam.get("cover", 35.0))
    
    # Sagging rebar (bottom tension)
    sag_data = rebar.get("sagging", {})
    bot_layers = sag_data.get("bottom_layers", [])
    top_layers = sag_data.get("top_layers", [])
    
    # Bottom bars (tension in sagging)
    if bot_layers:
        n_bot = sum(layer.get("n", 0) for layer in bot_layers)
        dia_bot = bot_layers[0].get("dia", 20.0) if bot_layers else 20.0
    else:
        n_bot = 4
        dia_bot = 20.0
    
    # Top bars (compression in sagging)
    if top_layers:
        n_top = sum(layer.get("n", 0) for layer in top_layers)
        dia_top = top_layers[0].get("dia", 12.0) if top_layers else 12.0
    else:
        n_top = 2
        dia_top = 12.0
    
    # Concrete parameters
    fc = abs(float(mats.get("fc", 40.0)))
    Ec_raw = float(mats.get("Ec", 0.0))
    Ec = Ec_raw if Ec_raw > 0 else 4700.0 * math.sqrt(fc)
    
    # epsc0 and epscu: use defaults if 0 or not provided
    epsc0_raw = float(mats.get("epsc0", 0.0))
    epscu_raw = float(mats.get("epscu", 0.0))
    
    epsc0 = epsc0_raw if abs(epsc0_raw) > 1e-6 else -0.002
    epscu = epscu_raw if abs(epscu_raw) > 1e-6 else -0.0035
    
    # Ensure negative values
    epsc0 = -abs(epsc0)
    epscu = -abs(epscu)
    
    ft_raw = float(mats.get("ft", 0.0))
    ft = ft_raw if ft_raw > 0 else 0.62 * math.sqrt(fc)
    
    # Rebar parameters
    fy_rebar = float(mats.get("fy_rebar", 400.0))
    Es_rebar_raw = float(mats.get("Es_rebar", 0.0))
    Es_rebar = Es_rebar_raw if Es_rebar_raw > 0 else 200000.0
    
    b_rebar_raw = float(mats.get("b_rebar", 0.0))
    b_rebar = b_rebar_raw if b_rebar_raw > 0 else 0.01
    
    R0 = float(mats.get("rebar_R0", 18.0))
    cR1 = float(mats.get("rebar_cR1", 0.925))
    cR2 = float(mats.get("rebar_cR2", 0.15))
    
    return RCSectionParams(
        h=h,
        b=b,
        cover=cover,
        n_bot=max(1, n_bot),
        dia_bot=max(6.0, dia_bot),
        n_top=max(0, n_top),
        dia_top=max(6.0, dia_top) if n_top > 0 else 12.0,
        fc=fc,
        Ec=Ec,
        epsc0=epsc0,
        epscu=epscu,
        ft=ft,
        fy_rebar=fy_rebar,
        Es_rebar=Es_rebar,
        b_rebar=b_rebar,
        R0=R0,
        cR1=cR1,
        cR2=cR2,
    )
