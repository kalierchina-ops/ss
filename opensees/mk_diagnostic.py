# -*- coding: utf-8 -*-
"""
M-κ Diagnostic and Visualization Tool
======================================

This standalone script:
1. Runs M-κ analysis with detailed diagnostics
2. Displays results in a clear interactive plot
3. Shows all values in convenient units (kN·m vs 1/mm)

Usage:
    python mk_diagnostic.py

Author: Bridge Joint Suite
"""

import sys
import os
import tempfile
import subprocess
from pathlib import Path
import numpy as np

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARNING] matplotlib not found. Install it for visualization.")


def generate_test_composite_tcl():
    """Generate a test TCL script for composite section M-κ analysis."""
    
    # Test parameters (typical values)
    Hc = 500.0       # mm - concrete height
    Bc = 250.0       # mm - concrete width
    t_top = 12.0     # mm - top plate thickness
    t_side = 10.0    # mm - side plate thickness
    b_top = 270.0    # mm - top plate width
    
    fpc = -40.0      # MPa (negative for compression)
    epsc0 = -0.003
    epsU = -0.006
    
    fy = 355.0       # MPa
    Es = 200000.0    # MPa
    b_iso = 0.005
    
    kappa_max = 2.0e-4  # 1/mm
    num_steps = 300
    
    tcl = f'''# =========================================================================
# DIAGNOSTIC: Composite M-κ Analysis (Hogging - Top Tension)
# Units: N, mm
# =========================================================================

wipe
model basic -ndm 2 -ndf 3

# -------- GEOMETRY --------
set Hc {Hc}
set Bc {Bc}
set t_top {t_top}
set t_side {t_side}
set b_top {b_top}

# -------- CONCRETE (Concrete01) --------
set fpc {fpc}
set epsc0 {epsc0}
set epsU {epsU}

# -------- STEEL PLATES (Steel02) --------
set fy {fy}
set Es {Es}
set b_iso {b_iso}
set R0 18.0
set cR1 0.925
set cR2 0.15
set eps_su 0.15

# -------- ANALYSIS --------
set kappa_max {kappa_max}
set num_steps {num_steps}
set nIP 5

# Fiber divisions
set nDivY_conc 25
set nDivZ_conc 12
set nDivY_side 30
set nDivT_side 4
set nDivT_top  4
set nDivZ_top  11

# Curvature sign: -1 for top tension (hogging)
set kappa_sign -1.0

puts ""
puts "========================================"
puts "DIAGNOSTIC M-κ Analysis"
puts "Hc=$Hc mm, Bc=$Bc mm"
puts "Top plate: t=$t_top mm, b=$b_top mm"
puts "Side plates: t=$t_side mm"
puts "========================================"
puts ""

# -------- MATERIALS --------
# Concrete01: compression only
uniaxialMaterial Concrete01 1 $fpc $epsc0 0.0 $epsU

# Steel02: full tension-compression
uniaxialMaterial Steel02 2 $fy $Es $b_iso $R0 $cR1 $cR2

puts "Materials defined: Concrete01 (tag=1), Steel02 (tag=2)"

# -------- FIBER SECTION --------
section Fiber 1 {{
    # Concrete core (centered at origin)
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

    # TOP plate (tension in hogging)
    patch rect 2 $nDivT_top $nDivZ_top \\
        [expr  $Hc/2.0]          [expr -$b_top/2.0] \\
        [expr  $Hc/2.0 + $t_top] [expr  $b_top/2.0]
}}

puts "Fiber section defined (tag=1)"

# -------- MODEL --------
set Lbeam 1000.0
node 1 0.0 0.0
node 2 $Lbeam 0.0
fix 1 1 1 1

puts "Nodes: 1 (fixed), 2 (free) at x=$Lbeam mm"

geomTransf Linear 1
beamIntegration Lobatto 1 1 $nIP
element forceBeamColumn 1 1 2 1 1

puts "Element: forceBeamColumn, $nIP integration points"

# -------- LOAD PATTERN --------
timeSeries Linear 1
pattern Plain 1 1 {{
    load 2 0.0 0.0 1.0
}}

puts "Load pattern: unit moment at node 2, DOF 3"

# -------- ANALYSIS SETUP --------
set secMon [expr int(($nIP + 1) / 2)]
puts "Monitoring section: $secMon (middle of element)"

constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-8 50
algorithm Newton

# CRITICAL: DisplacementControl on rotation (DOF 3)
integrator DisplacementControl 2 3 0.0

analysis Static

set dKappa [expr $kappa_sign * $kappa_max / double($num_steps)]
set dTheta [expr $dKappa * $Lbeam]

puts ""
puts "Analysis parameters:"
puts "  kappa_max = $kappa_max (1/mm)"
puts "  dKappa = $dKappa (1/mm per step)"
puts "  dTheta = $dTheta (rad per step)"
puts "  num_steps = $num_steps"
puts ""

# Output files
set fhMK [open "M_kappa.out" w]
set fhDiag [open "diagnostics.out" w]

puts $fhDiag "step,kappa_raw,M_raw,kappa_abs,M_abs,eps0,theta"

set converged_steps 0
set ruptured 0

for {{set i 1}} {{$i <= $num_steps}} {{incr i}} {{
    # Update integrator with step size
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
    
    # Get section response at middle section
    set secResp [eleResponse 1 section $secMon deformation]
    set secForce [eleResponse 1 section $secMon force]
    
    # 2D section: deformation = [eps, kappa], force = [N, M]
    set eps0 [lindex $secResp 0]
    set kappa [lindex $secResp 1]
    set N [lindex $secForce 0]
    set M [lindex $secForce 1]
    
    # Node 2 rotation (theta)
    set theta [nodeDisp 2 3]
    
    # Output with absolute values for plotting
    set kappaOut [expr abs($kappa)]
    set MOut [expr abs($M)]
    
    # M_kappa.out: kappa (1/mm), M (N·mm)
    puts $fhMK "[format %.14g $kappaOut]   [format %.14g $MOut]"
    
    # diagnostics.out: detailed info
    puts $fhDiag "$i,$kappa,$M,$kappaOut,$MOut,$eps0,$theta"
    
    # Progress report every 50 steps
    if {{$i % 50 == 0}} {{
        puts "Step $i: kappa=[format %.3e $kappaOut] 1/mm, M=[format %.3e $MOut] N·mm = [format %.2f [expr $MOut/1e6]] kN·m"
    }}
    
    # Check target curvature
    if {{$kappaOut >= $kappa_max}} {{
        puts "*** Target curvature reached at step $i ***"
        break
    }}
    
    # Rupture check (simplified)
    set y_top [expr $Hc/2.0 + $t_top/2.0]
    set eps_top [expr $eps0 - $kappa * $y_top]
    if {{abs($eps_top) >= $eps_su}} {{
        puts "*** STEEL RUPTURE at step $i (eps_top = [format %.4f $eps_top]) ***"
        set ruptured 1
        break
    }}
}}

close $fhMK
close $fhDiag

puts ""
puts "========================================"
puts "Analysis completed: $converged_steps / $num_steps steps"
puts "Output files: M_kappa.out, diagnostics.out"
puts "========================================"

wipe
'''
    return tcl


def generate_test_rc_tcl():
    """Generate a test TCL script for RC section M-κ analysis."""
    
    h = 500.0
    b = 250.0
    cover = 35.0
    n_bot = 4
    dia_bot = 20.0
    n_top = 2
    dia_top = 12.0
    
    fc = -40.0
    Ec = 30000.0
    ft = 3.5
    
    fy = 400.0
    Es = 200000.0
    
    kappa_max = 1.5e-4
    num_steps = 300
    
    As_bot = 3.14159 * (dia_bot ** 2) / 4.0
    As_top = 3.14159 * (dia_top ** 2) / 4.0
    y_bot = -h / 2.0 + cover + dia_bot / 2.0
    y_top = h / 2.0 - cover - dia_top / 2.0
    z_start = -b / 2.0 + cover + max(dia_bot, dia_top) / 2.0
    z_end = b / 2.0 - cover - max(dia_bot, dia_top) / 2.0
    
    tcl = f'''# =========================================================================
# DIAGNOSTIC: RC Section M-κ Analysis (Sagging - Bottom Tension)
# Units: N, mm
# =========================================================================

wipe
model basic -ndm 2 -ndf 3

# -------- GEOMETRY --------
set h {h}
set b {b}
set cover {cover}

# -------- CONCRETE (Concrete02) --------
set fc {fc}
set Ec {Ec}
set epsc0 -0.002
set epscu -0.0035
set ft {ft}
set Ets [expr $Ec * 0.1]

# -------- REBAR (Steel02) --------
set fy {fy}
set Es {Es}
set b_st 0.01
set R0 18.0
set cR1 0.925
set cR2 0.15
set eps_su 0.10

# -------- ANALYSIS --------
set kappa_max {kappa_max}
set num_steps {num_steps}
set nIP 5

# Fiber divisions
set nfY 20
set nfZ 12

# Curvature sign: +1 for bottom tension (sagging)
set kappa_sign 1.0

puts ""
puts "========================================"
puts "DIAGNOSTIC RC M-κ Analysis"
puts "h=$h mm, b=$b mm, cover=$cover mm"
puts "Bot rebar: {n_bot} x Ø{dia_bot:.0f} mm"
puts "Top rebar: {n_top} x Ø{dia_top:.0f} mm"
puts "========================================"
puts ""

# -------- MATERIALS --------
uniaxialMaterial Concrete02 1 $fc $epsc0 [expr 0.85*$fc] $epscu 0.1 $ft $Ets
uniaxialMaterial Steel02 2 $fy $Es $b_st $R0 $cR1 $cR2

puts "Materials defined: Concrete02 (tag=1), Steel02 (tag=2)"

# -------- FIBER SECTION --------
section Fiber 1 {{
    # Concrete
    patch rect 1 $nfY $nfZ [expr -$h/2.0] [expr -$b/2.0] [expr $h/2.0] [expr $b/2.0]
    
    # Bottom reinforcement
    layer straight 2 {n_bot} {As_bot:.6g} {y_bot:.6g} {z_start:.6g} {y_bot:.6g} {z_end:.6g}
    
    # Top reinforcement
    layer straight 2 {n_top} {As_top:.6g} {y_top:.6g} {z_start:.6g} {y_top:.6g} {z_end:.6g}
}}

puts "Fiber section defined with rebar layers"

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

puts ""
puts "Analysis parameters:"
puts "  kappa_max = $kappa_max (1/mm)"
puts "  dKappa = $dKappa (1/mm per step)"
puts "  dTheta = $dTheta (rad per step)"
puts ""

set fhMK [open "M_kappa.out" w]
set fhDiag [open "diagnostics.out" w]
puts $fhDiag "step,kappa_raw,M_raw,kappa_abs,M_abs"

set converged_steps 0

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
    
    puts $fhMK "[format %.14g $kappaOut]   [format %.14g $MOut]"
    puts $fhDiag "$i,$kappa,$M,$kappaOut,$MOut"
    
    if {{$i % 50 == 0}} {{
        puts "Step $i: kappa=[format %.3e $kappaOut] 1/mm, M=[format %.3e $MOut] N·mm = [format %.2f [expr $MOut/1e6]] kN·m"
    }}
    
    if {{$kappaOut >= $kappa_max}} {{
        puts "*** Target curvature reached at step $i ***"
        break
    }}
}}

close $fhMK
close $fhDiag

puts ""
puts "Analysis completed: $converged_steps / $num_steps steps"
puts ""

wipe
'''
    return tcl


def load_mk_data(filepath):
    """Load M-κ data from output file."""
    if not os.path.exists(filepath):
        return None, None
    
    kappa = []
    moment = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    k = float(parts[0])
                    m = float(parts[1])
                    kappa.append(k)
                    moment.append(m)
                except ValueError:
                    continue
    
    if not kappa:
        return None, None
    
    return np.array(kappa), np.array(moment)


def plot_mk_curves(kappa_hog, moment_hog, kappa_sag, moment_sag, save_path=None):
    """Plot M-κ curves with proper units and annotations."""
    
    if not HAS_MATPLOTLIB:
        print("[ERROR] matplotlib required for plotting")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('M-κ Diagnostic Results', fontsize=14, fontweight='bold')
    
    # ===== Hogging Plot =====
    ax1 = axes[0]
    if kappa_hog is not None and moment_hog is not None and len(kappa_hog) > 0:
        # Convert moment to kN·m
        M_kNm = moment_hog / 1e6
        
        ax1.plot(kappa_hog, M_kNm, 'r-', linewidth=2, label='Composite Section')
        
        # Mark key points
        imax = np.argmax(M_kNm)
        ax1.plot(kappa_hog[imax], M_kNm[imax], 'ro', markersize=10, label=f'M_max = {M_kNm[imax]:.1f} kN·m')
        
        # Annotations
        ax1.annotate(f'M_max = {M_kNm[imax]:.1f} kN·m\nκ = {kappa_hog[imax]:.2e} 1/mm',
                    xy=(kappa_hog[imax], M_kNm[imax]),
                    xytext=(10, -30), textcoords='offset points',
                    fontsize=10, color='darkred',
                    arrowprops=dict(arrowstyle='->', color='darkred'))
        
        ax1.set_xlim(left=0)
        ax1.set_ylim(bottom=0)
        ax1.legend(loc='lower right')
        
        # Statistics box
        stats_text = (f'Data points: {len(kappa_hog)}\n'
                     f'κ range: 0 - {kappa_hog[-1]:.2e} 1/mm\n'
                     f'M range: 0 - {M_kNm[imax]:.1f} kN·m')
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        ax1.text(0.5, 0.5, 'No Data', transform=ax1.transAxes,
                ha='center', va='center', fontsize=16, color='red')
    
    ax1.set_title('Hogging (Composite Section)', fontsize=12, color='darkred')
    ax1.set_xlabel('Curvature κ (1/mm)', fontsize=11)
    ax1.set_ylabel('Moment M (kN·m)', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # ===== Sagging Plot =====
    ax2 = axes[1]
    if kappa_sag is not None and moment_sag is not None and len(kappa_sag) > 0:
        M_kNm = moment_sag / 1e6
        
        ax2.plot(kappa_sag, M_kNm, 'c-', linewidth=2, label='RC Section')
        
        imax = np.argmax(M_kNm)
        ax2.plot(kappa_sag[imax], M_kNm[imax], 'co', markersize=10, label=f'M_max = {M_kNm[imax]:.1f} kN·m')
        
        ax2.annotate(f'M_max = {M_kNm[imax]:.1f} kN·m\nκ = {kappa_sag[imax]:.2e} 1/mm',
                    xy=(kappa_sag[imax], M_kNm[imax]),
                    xytext=(10, -30), textcoords='offset points',
                    fontsize=10, color='darkcyan',
                    arrowprops=dict(arrowstyle='->', color='darkcyan'))
        
        ax2.set_xlim(left=0)
        ax2.set_ylim(bottom=0)
        ax2.legend(loc='lower right')
        
        stats_text = (f'Data points: {len(kappa_sag)}\n'
                     f'κ range: 0 - {kappa_sag[-1]:.2e} 1/mm\n'
                     f'M range: 0 - {M_kNm[imax]:.1f} kN·m')
        ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.5))
    else:
        ax2.text(0.5, 0.5, 'No Data', transform=ax2.transAxes,
                ha='center', va='center', fontsize=16, color='red')
    
    ax2.set_title('Sagging (RC Section)', fontsize=12, color='darkcyan')
    ax2.set_xlabel('Curvature κ (1/mm)', fontsize=11)
    ax2.set_ylabel('Moment M (kN·m)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[INFO] Plot saved to: {save_path}")
    
    plt.show()


def run_diagnostic(opensees_exe=None):
    """Run full diagnostic analysis."""
    
    print("=" * 60)
    print("M-κ DIAGNOSTIC TOOL")
    print("=" * 60)
    print()
    
    # Find OpenSees
    if opensees_exe is None:
        # Try common locations
        candidates = [
            "OpenSees",
            "opensees",
            "/usr/local/bin/OpenSees",
            "/usr/bin/OpenSees",
            "C:/OpenSees/bin/OpenSees.exe",
            os.path.expanduser("~/OpenSees/bin/OpenSees"),
        ]
        for c in candidates:
            if os.path.exists(c):
                opensees_exe = c
                break
    
    if opensees_exe is None or not os.path.exists(opensees_exe):
        print("[ERROR] OpenSees executable not found!")
        print("Please provide the path as argument or set OPENSEES_PATH environment variable.")
        print()
        print("Example: python mk_diagnostic.py /path/to/OpenSees")
        return None, None, None, None
    
    print(f"[INFO] Using OpenSees: {opensees_exe}")
    print()
    
    # Create work directory
    work_dir = tempfile.mkdtemp(prefix="mk_diag_")
    print(f"[INFO] Working directory: {work_dir}")
    print()
    
    results = {}
    
    # ===== HOGGING ANALYSIS =====
    print("-" * 40)
    print("Running HOGGING (Composite) Analysis...")
    print("-" * 40)
    
    hog_dir = os.path.join(work_dir, "hogging")
    os.makedirs(hog_dir, exist_ok=True)
    
    tcl_hog = generate_test_composite_tcl()
    tcl_path_hog = os.path.join(hog_dir, "analysis.tcl")
    with open(tcl_path_hog, 'w') as f:
        f.write(tcl_hog)
    
    try:
        proc = subprocess.run(
            [opensees_exe, "analysis.tcl"],
            cwd=hog_dir,
            capture_output=True,
            text=True,
            timeout=120
        )
        print(proc.stdout)
        if proc.stderr:
            print("[STDERR]", proc.stderr[:500])
    except Exception as e:
        print(f"[ERROR] {e}")
    
    kappa_hog, moment_hog = load_mk_data(os.path.join(hog_dir, "M_kappa.out"))
    
    if kappa_hog is not None:
        print(f"\n[RESULT] Hogging: {len(kappa_hog)} data points")
        print(f"         κ range: {kappa_hog[0]:.2e} to {kappa_hog[-1]:.2e} (1/mm)")
        print(f"         M range: {moment_hog[0]/1e6:.1f} to {moment_hog.max()/1e6:.1f} (kN·m)")
        print(f"         M_max = {moment_hog.max()/1e6:.2f} kN·m at κ = {kappa_hog[np.argmax(moment_hog)]:.2e} 1/mm")
    else:
        print("[ERROR] No hogging data generated!")
    
    # ===== SAGGING ANALYSIS =====
    print()
    print("-" * 40)
    print("Running SAGGING (RC) Analysis...")
    print("-" * 40)
    
    sag_dir = os.path.join(work_dir, "sagging")
    os.makedirs(sag_dir, exist_ok=True)
    
    tcl_sag = generate_test_rc_tcl()
    tcl_path_sag = os.path.join(sag_dir, "analysis.tcl")
    with open(tcl_path_sag, 'w') as f:
        f.write(tcl_sag)
    
    try:
        proc = subprocess.run(
            [opensees_exe, "analysis.tcl"],
            cwd=sag_dir,
            capture_output=True,
            text=True,
            timeout=120
        )
        print(proc.stdout)
        if proc.stderr:
            print("[STDERR]", proc.stderr[:500])
    except Exception as e:
        print(f"[ERROR] {e}")
    
    kappa_sag, moment_sag = load_mk_data(os.path.join(sag_dir, "M_kappa.out"))
    
    if kappa_sag is not None:
        print(f"\n[RESULT] Sagging: {len(kappa_sag)} data points")
        print(f"         κ range: {kappa_sag[0]:.2e} to {kappa_sag[-1]:.2e} (1/mm)")
        print(f"         M range: {moment_sag[0]/1e6:.1f} to {moment_sag.max()/1e6:.1f} (kN·m)")
        print(f"         M_max = {moment_sag.max()/1e6:.2f} kN·m at κ = {kappa_sag[np.argmax(moment_sag)]:.2e} 1/mm")
    else:
        print("[ERROR] No sagging data generated!")
    
    # ===== SUMMARY =====
    print()
    print("=" * 60)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 60)
    
    if kappa_hog is not None and kappa_sag is not None:
        print("[OK] Both analyses completed successfully!")
        print()
        print("Expected typical values for 500x250mm section:")
        print("  Hogging (Composite): M_max ~ 300-500 kN·m")
        print("  Sagging (RC):        M_max ~ 150-300 kN·m")
        print()
        
        M_hog_max = moment_hog.max() / 1e6
        M_sag_max = moment_sag.max() / 1e6
        
        if M_hog_max < 10:
            print("[WARNING] Hogging M_max is very low! Check concrete/steel parameters.")
        if M_sag_max < 10:
            print("[WARNING] Sagging M_max is very low! Check rebar configuration.")
        if M_hog_max > 1000:
            print("[WARNING] Hogging M_max is very high! Check units.")
        if M_sag_max > 1000:
            print("[WARNING] Sagging M_max is very high! Check units.")
    else:
        print("[ERROR] Analysis failed! Check OpenSees output above for errors.")
    
    print()
    print(f"Work directory kept at: {work_dir}")
    print("You can inspect the TCL scripts and output files there.")
    print()
    
    # Plot if matplotlib available
    if HAS_MATPLOTLIB and (kappa_hog is not None or kappa_sag is not None):
        plot_path = os.path.join(work_dir, "mk_curves.png")
        plot_mk_curves(kappa_hog, moment_hog, kappa_sag, moment_sag, save_path=plot_path)
    
    return kappa_hog, moment_hog, kappa_sag, moment_sag


if __name__ == "__main__":
    opensees_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_diagnostic(opensees_path)
