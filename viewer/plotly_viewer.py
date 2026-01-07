# -*- coding: utf-8 -*-
"""
Plotly-based 3D Interactive Viewer for BridgeJointSuite.
Generates an interactive HTML file with animation (like Abaqus) and opens it in the browser.

Features:
- Play/Pause animation
- Slider to jump to any step
- Zoom/Pan/Rotate
- Scale factor selector
- Shows P and δ for each frame
- Undeformed + Deformed comparison

Notes:
- OpenSees uses (X=length, Y=vertical, Z=width).
- Plotly is displayed as (X=length, Y=width, Z=vertical).
"""
from __future__ import annotations

from pathlib import Path
import re
import webbrowser
from typing import Dict, List, Tuple, Optional

import numpy as np


def _safe_int(x, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _safe_float(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def load_element_connectivity(results_dir: Path) -> List[Tuple[int, int]]:
    """Load element connectivity from ELEM_CONN.out."""
    elem_file = results_dir / "ELEM_CONN.out"
    links = []
    
    if elem_file.exists():
        for line in elem_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 3:
                ni, nj = _safe_int(parts[1]), _safe_int(parts[2])
                if ni > 0 and nj > 0:
                    links.append((ni, nj))
    
    return links


def parse_connectivity_from_tcl(tcl_path: Path) -> List[Tuple[int, int]]:
    """
    Fallback: Parse model.tcl and return a list of (node_i, node_j) connections.
    """
    if not tcl_path.exists():
        return []

    ele_re = re.compile(r"^\s*element\s+\S+\s+\S+\s+(\d+)\s+(\d+)", re.IGNORECASE)
    rlink_re = re.compile(r"^\s*rigidLink\s+\S+\s+(\d+)\s+(\d+)", re.IGNORECASE)
    eqdof_re = re.compile(r"^\s*equalDOF\s+(\d+)\s+(\d+)\s+", re.IGNORECASE)

    links: List[Tuple[int, int]] = []
    for line in tcl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = ele_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue
        m = rlink_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue
        m = eqdof_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue

    # Deduplicate
    seen = set()
    out = []
    for a, b in links:
        if a <= 0 or b <= 0:
            continue
        key = (a, b) if a <= b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b))
    return out


def load_nodes_and_displacements(results_dir: Path) -> Tuple[np.ndarray, np.ndarray, Dict[int, int], np.ndarray]:
    """
    Load:
    - NODE_COORDS.out: [nodeId, x, y, z]
    - GLOBAL_DISP.out: [time, dx1, dy1, dz1, dx2, ...]
    Returns (coords_xyz0, disps, id_to_index, times)
    """
    coords_file = results_dir / "NODE_COORDS.out"
    disp_file = results_dir / "GLOBAL_DISP.out"

    if not coords_file.exists():
        raise FileNotFoundError(f"Missing NODE_COORDS.out in {results_dir}")
    if not disp_file.exists():
        raise FileNotFoundError(f"Missing GLOBAL_DISP.out in {results_dir}")

    # Load nodes
    nodes_arr = np.loadtxt(coords_file, comments='#')
    if nodes_arr.ndim == 1:
        nodes_arr = nodes_arr.reshape(1, -1)

    node_ids = nodes_arr[:, 0].astype(int)
    xyz0 = nodes_arr[:, 1:4].astype(float)
    id_to_index = {nid: i for i, nid in enumerate(node_ids.tolist())}

    # Load displacements
    disp_arr = np.loadtxt(disp_file, comments='#')
    if disp_arr.ndim == 1:
        disp_arr = disp_arr.reshape(1, -1)

    times = disp_arr[:, 0]
    flat = disp_arr[:, 1:]

    n_nodes = len(node_ids)
    expected = 3 * n_nodes
    if flat.shape[1] < expected:
        raise ValueError(f"GLOBAL_DISP.out has {flat.shape[1]} columns, expected at least {expected}.")
    flat = flat[:, :expected]

    disps = flat.reshape(len(times), n_nodes, 3).astype(float)
    return xyz0, disps, id_to_index, times


def load_load_data(results_dir: Path) -> Tuple[List[float], List[float], List[float]]:
    """Load load and deflection series from curve_load.out and curve_disp.out.

    Returns:
        P_abs_kN: |RL|+|RM|+|RR| converted to kN (handy for monotonic envelope display)
        P_signed_kN: (RL+RM+RR) converted to kN (useful to detect sign/convention issues)
        delta_mm: |dispY| from curve_disp.out
    """
    P_abs_kN: List[float] = []
    P_signed_kN: List[float] = []
    delta_mm = []
    
    # Load curve_load.out for reactions
    load_file = results_dir / "curve_load.out"
    if load_file.exists():
        for line in load_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 4:
                RL, RM, RR = _safe_float(parts[1]), _safe_float(parts[2]), _safe_float(parts[3])
                P_abs_kN.append((abs(RL) + abs(RM) + abs(RR)) / 1000.0)
                P_signed_kN.append((RL + RM + RR) / 1000.0)
    
    # Load curve_disp.out for deflection
    disp_file = results_dir / "curve_disp.out"
    if disp_file.exists():
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                delta_mm.append(abs(_safe_float(parts[1])))
    
    return P_abs_kN, P_signed_kN, delta_mm


def build_html(
    run_dir: str | Path,
    out_html: Optional[str | Path] = None,
    scale: float = 20.0,
    max_frames: int = 60,
    show_undeformed: bool = True,
) -> Path:
    """
    Build an interactive HTML viewer with animation.

    Args:
        run_dir: results/run_xxx folder that contains model.tcl and results/
        out_html: Output HTML file path
        scale: Deformation scale factor
        max_frames: Maximum number of animation frames
        show_undeformed: Show undeformed shape as ghost
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    tcl_path = run_dir / "model.tcl"

    # Load data
    xyz0, disps, id_to_index, times = load_nodes_and_displacements(results_dir)
    
    # Load element connectivity (prefer ELEM_CONN.out, fallback to TCL parsing)
    links = load_element_connectivity(results_dir)
    if not links:
        links = parse_connectivity_from_tcl(tcl_path)
    
    # Load P-δ data for display
    P_abs_kN, P_signed_kN, delta_mm = load_load_data(results_dir)

    # Validate links
    valid_links: List[Tuple[int, int]] = []
    for a, b in links:
        if a in id_to_index and b in id_to_index:
            valid_links.append((id_to_index[a], id_to_index[b]))

    # Downsample to max_frames
    n_steps = len(times)
    stride = max(1, int(np.ceil(n_steps / max_frames)))
    step_ids = list(range(0, n_steps, stride))

    # Map OpenSees -> Plotly axes
    # OpenSees: X=length, Y=vertical, Z=width
    # Plotly:   X=length, Y=width, Z=vertical
    x0 = xyz0[:, 0]
    y0 = xyz0[:, 2]  # OpenSees Z -> Plotly Y
    z0 = xyz0[:, 1]  # OpenSees Y -> Plotly Z (vertical)

    def make_lines(x, y, z):
        lx, ly, lz = [], [], []
        for i, j in valid_links:
            lx.extend([x[i], x[j], None])
            ly.extend([y[i], y[j], None])
            lz.extend([z[i], z[j], None])
        return lx, ly, lz

    # Lazy import plotly
    try:
        import plotly.graph_objects as go
    except Exception as e:
        raise ImportError("Plotly is not installed. Install with: pip install plotly") from e

    # Create figure
    fig = go.Figure()
    
    # Add undeformed shape (ghost)
    if show_undeformed:
        lx0, ly0, lz0 = make_lines(x0, y0, z0)
        fig.add_trace(go.Scatter3d(
            x=lx0, y=ly0, z=lz0,
            mode="lines",
            line=dict(width=2, color='rgba(150,150,150,0.3)'),
            name="Undeformed",
            hoverinfo='skip',
        ))

    # Initial deformed frame
    d0 = disps[0] * scale
    x = x0 + d0[:, 0]
    y = y0 + d0[:, 2]
    z = z0 + d0[:, 1]
    lx, ly, lz = make_lines(x, y, z)

    # Nodes trace
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode="markers",
        marker=dict(size=3, color=z, colorscale='Viridis', opacity=0.85),
        name="Nodes"
    ))
    
    # Elements trace
    fig.add_trace(go.Scatter3d(
        x=lx, y=ly, z=lz,
        mode="lines",
        line=dict(width=4, color='#00d4ff'),
        name="Elements"
    ))

    # Build frames
    frames = []
    for k in step_ids:
        dk = disps[k] * scale
        xk = x0 + dk[:, 0]
        yk = y0 + dk[:, 2]
        zk = z0 + dk[:, 1]
        lxk, lyk, lzk = make_lines(xk, yk, zk)
        
        # Get λ, P and δ for this step
        lam_str = f"{times[k]:.4g}" if k < len(times) else "N/A"
        Pabs_str = f"{P_abs_kN[k]:.1f}" if k < len(P_abs_kN) else "N/A"
        Psigned_str = f"{P_signed_kN[k]:.1f}" if k < len(P_signed_kN) else "N/A"
        d_str = f"{delta_mm[k]:.2f}" if k < len(delta_mm) else "N/A"
        
        frame_data = [
            go.Scatter3d(x=xk, y=yk, z=zk, marker=dict(size=3, color=zk, colorscale='Viridis', opacity=0.85)),
            go.Scatter3d(x=lxk, y=lyk, z=lzk, line=dict(width=4, color='#00d4ff')),
        ]
        
        # Keep undeformed trace if present
        if show_undeformed:
            frame_data.insert(0, go.Scatter3d(x=lx0, y=ly0, z=lz0, line=dict(width=2, color='rgba(150,150,150,0.3)')))
        
        frames.append(go.Frame(
            data=frame_data,
            name=f"Step {k}",
            layout=go.Layout(title_text=f"Step {k} | λ={lam_str} | P(abs)={Pabs_str} kN | P(signed)={Psigned_str} kN | δ={d_str} mm | Scale={scale}x")
        ))

    fig.frames = frames

    # Slider steps with P and δ labels
    slider_steps = []
    for k in step_ids:
        P_str = f"{P_abs_kN[k]:.0f}" if k < len(P_abs_kN) else "?"
        d_str = f"{delta_mm[k]:.1f}" if k < len(delta_mm) else "?"
        slider_steps.append({
            "args": [[f"Step {k}"], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
            "label": f"{k}",
            "method": "animate"
        })

    # Layout
    P_max = max(P_abs_kN) if P_abs_kN else 0
    d_max = max(delta_mm) if delta_mm else 0
    
    fig.update_layout(
        title=dict(
            text=f"<b>3D Deformation Viewer</b><br><sup>Scale={scale}x | P_max={P_max:.1f} kN | δ_max={d_max:.2f} mm | {len(frames)} frames</sup>",
            x=0.5,
            font=dict(size=16)
        ),
        scene=dict(
            xaxis=dict(title="Length X (mm)", gridcolor='rgba(100,100,100,0.3)'),
            yaxis=dict(title="Width Z (mm)", gridcolor='rgba(100,100,100,0.3)'),
            zaxis=dict(title="Vertical Y (mm)", gridcolor='rgba(100,100,100,0.3)'),
            aspectmode="data",
            bgcolor='rgba(20,20,30,1)',
        ),
        paper_bgcolor='rgba(30,30,40,1)',
        font=dict(color='white'),
        updatemenus=[
            {
                "type": "buttons",
                "showactive": True,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": 80, "redraw": True},
                            "fromcurrent": True,
                            "transition": {"duration": 0}
                        }]
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate"
                        }]
                    },
                    {
                        "label": "⏮ Reset",
                        "method": "animate",
                        "args": [["Step 0"], {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate"
                        }]
                    },
                ],
                "direction": "left",
                "x": 0.05,
                "y": 0.0,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "rgba(50,50,60,0.8)",
                "font": dict(color="white"),
            }
        ],
        sliders=[{
            "active": 0,
            "steps": slider_steps,
            "x": 0.1,
            "len": 0.85,
            "currentvalue": {
                "prefix": "Step: ",
                "visible": True,
                "xanchor": "center",
                "font": dict(color="white", size=14)
            },
            "transition": {"duration": 0},
            "bgcolor": "rgba(50,50,60,0.8)",
            "bordercolor": "rgba(100,100,100,0.5)",
            "font": dict(color="white"),
        }],
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(50,50,60,0.8)",
            font=dict(color="white")
        ),
    )

    # Output
    if out_html is None:
        out_html = run_dir / "interactive_3d_view.html"
    out_html = Path(out_html)
    fig.write_html(str(out_html), include_plotlyjs='cdn')
    
    return out_html


def open_html(html_path: str | Path) -> None:
    """Open HTML file in default browser."""
    webbrowser.open(Path(html_path).resolve().as_uri())


def build_and_open(run_dir: str | Path, scale: float = 20.0, max_frames: int = 60) -> Path:
    """Build HTML viewer and open in browser."""
    html = build_html(run_dir, scale=scale, max_frames=max_frames)
    open_html(html)
    return html


def check_viz_files(run_dir: str | Path) -> Tuple[bool, str]:
    """Check if visualization files exist."""
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    
    required = ["NODE_COORDS.out", "GLOBAL_DISP.out"]
    missing = []
    
    for f in required:
        if not (results_dir / f).exists():
            missing.append(f)
    
    if missing:
        return False, f"Missing files: {', '.join(missing)}\n\nEnable 'Viz Export' in Analysis tab and re-run analysis."
    
    return True, "OK"
