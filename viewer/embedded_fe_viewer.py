
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import customtkinter as ctk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =============== TCL PARSER (lightweight) ===============

@dataclass
class TCLModel:
    nodes: Dict[int, Tuple[float, float, float]]
    elements: List[dict]
    fixities: Dict[int, Tuple[int, int, int, int, int, int]]
    all_nodes_order: List[int]

def _safe_float(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return float("nan")

def parse_tcl_model(tcl_path: str) -> TCLModel:
    nodes: Dict[int, Tuple[float, float, float]] = {}
    elements: List[dict] = []
    fixities: Dict[int, Tuple[int, int, int, int, int, int]] = {}
    all_nodes_order: List[int] = []

    if not os.path.exists(tcl_path):
        raise FileNotFoundError(tcl_path)

    node_re = re.compile(r'^\s*node\s+(\d+)\s+([-\deE+.]+)\s+([-\deE+.]+)\s+([-\deE+.]+)\s*$', re.I)
    fix_re  = re.compile(r'^\s*fix\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$', re.I)
    # element forms: element <type> tag iNode jNode ...
    ele_re  = re.compile(r'^\s*element\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+', re.I)
    allnodes_re = re.compile(r'^\s*set\s+allNodes\s+\{([^}]*)\}\s*$', re.I)

    with open(tcl_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = node_re.match(line)
            if m:
                tag = int(m.group(1))
                x = _safe_float(m.group(2)); y = _safe_float(m.group(3)); z = _safe_float(m.group(4))
                nodes[tag] = (x, y, z)
                continue

            m = fix_re.match(line)
            if m:
                tag = int(m.group(1))
                dofs = tuple(int(m.group(i)) for i in range(2, 8))
                fixities[tag] = dofs  # (Ux,Uy,Uz,Rx,Ry,Rz) fixed=1
                continue

            m = allnodes_re.match(line)
            if m:
                toks = [t for t in m.group(1).strip().split() if t.strip()]
                # It's safe to parse ints; ignore non-ints
                tmp=[]
                for t in toks:
                    try:
                        tmp.append(int(t))
                    except Exception:
                        pass
                all_nodes_order = tmp
                continue

            m = ele_re.match(line)
            if m:
                etype = m.group(1)
                tag = int(m.group(2))
                iNode = int(m.group(3))
                jNode = int(m.group(4))
                elements.append({"type": etype, "tag": tag, "i": iNode, "j": jNode, "raw": line.strip()})
                continue

    if not all_nodes_order:
        # fallback: stable order
        all_nodes_order = sorted(nodes.keys())

    return TCLModel(nodes=nodes, elements=elements, fixities=fixities, all_nodes_order=all_nodes_order)

def read_last_displacements(results_dir: str, model: TCLModel) -> Optional[Dict[int, Tuple[float, float, float]]]:
    """
    Reads last line of Node_displacements.out and maps to node tags in the order of model.all_nodes_order.
    Recorder format: time, then 3*len(nodes) values (Ux Uy Uz per node).
    """
    disp_path = os.path.join(results_dir, "Node_displacements.out")
    if not os.path.exists(disp_path):
        return None

    last = None
    with open(disp_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    if not last:
        return None

    vals = [v for v in last.split() if v.strip()]
    if len(vals) < 1 + 3 * len(model.all_nodes_order):
        # Not enough values; ignore
        return None

    disp: Dict[int, Tuple[float, float, float]] = {}
    k = 1  # skip time
    for n in model.all_nodes_order:
        ux = _safe_float(vals[k]); uy = _safe_float(vals[k+1]); uz = _safe_float(vals[k+2])
        disp[n] = (ux, uy, uz)
        k += 3
    return disp

# =============== EMBEDDED VIEWER WIDGET ===============

class EmbeddedFEViewer(ctk.CTkFrame):
    """
    Abaqus-like lightweight viewer inside Tkinter/CustomTkinter using Matplotlib 3D.
    - Reads model.tcl (nodes/elements/fixities).
    - Optionally reads last displacements from results/Node_displacements.out.
    """
    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="#f4f4f4", corner_radius=12, **kwargs)

        self.model: Optional[TCLModel] = None
        self.disp: Optional[Dict[int, Tuple[float, float, float]]] = None
        self._run_dir: Optional[str] = None
        self._results_dir: Optional[str] = None

        # Controls
        controls = ctk.CTkFrame(self, fg_color="#ffffff", corner_radius=10)
        controls.pack(side="top", fill="x", padx=10, pady=(10, 6))

        self.lbl_path = ctk.CTkLabel(controls, text="No model loaded", text_color="#222")
        self.lbl_path.pack(side="left", padx=10, pady=8)

        self.var_show_deformed = ctk.BooleanVar(value=True)
        self.var_show_undeformed = ctk.BooleanVar(value=True)
        self.var_show_links = ctk.BooleanVar(value=True)
        self.var_show_supports = ctk.BooleanVar(value=True)

        ctk.CTkCheckBox(controls, text="Undeformed", variable=self.var_show_undeformed,
                        command=self.redraw, text_color="#222").pack(side="right", padx=6)
        ctk.CTkCheckBox(controls, text="Deformed", variable=self.var_show_deformed,
                        command=self.redraw, text_color="#222").pack(side="right", padx=6)
        ctk.CTkCheckBox(controls, text="Links (bolts/anchors/interface)", variable=self.var_show_links,
                        command=self.redraw, text_color="#222").pack(side="right", padx=6)
        ctk.CTkCheckBox(controls, text="Supports", variable=self.var_show_supports,
                        command=self.redraw, text_color="#222").pack(side="right", padx=6)

        scale_frame = ctk.CTkFrame(self, fg_color="#ffffff", corner_radius=10)
        scale_frame.pack(side="top", fill="x", padx=10, pady=(0, 8))
        ctk.CTkLabel(scale_frame, text="Deformation scale:", text_color="#222").pack(side="left", padx=10)
        self.scale_var = ctk.DoubleVar(value=20.0)
        self.scale_slider = ctk.CTkSlider(scale_frame, from_=0.0, to=200.0, number_of_steps=200,
                                          variable=self.scale_var, command=lambda _=None: self.redraw())
        self.scale_slider.pack(side="left", fill="x", expand=True, padx=10, pady=8)
        self.scale_val = ctk.CTkLabel(scale_frame, text="20x", text_color="#222")
        self.scale_val.pack(side="right", padx=10)

        # Figure
        self.fig = Figure(figsize=(7.2, 5.2), facecolor="#f4f4f4")
        self.ax = self.fig.add_subplot(111, projection="3d")
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True, padx=10, pady=(0, 10))

    def _style_axes(self):
        # Abaqus-like: light background, thin gray grid
        self.ax.set_facecolor("#f4f4f4")
        self.ax.grid(True, alpha=0.25)
        self.ax.set_xlabel("X", labelpad=8)
        self.ax.set_ylabel("Z", labelpad=8)  # show Z as second axis visually
        self.ax.set_zlabel("Y", labelpad=8)
        for spine in ["pane"]:
            pass  # keep default

    def load_from_run_dir(self, run_dir: str):
        """
        Expects:
          run_dir/model.tcl
          run_dir/results/Node_displacements.out (optional)
        """
        if not run_dir or not os.path.isdir(run_dir):
            raise FileNotFoundError(run_dir)

        tcl_path = os.path.join(run_dir, "model.tcl")
        if not os.path.exists(tcl_path):
            raise FileNotFoundError(tcl_path)

        self._run_dir = run_dir
        self._results_dir = os.path.join(run_dir, "results")
        self.model = parse_tcl_model(tcl_path)
        self.disp = read_last_displacements(self._results_dir, self.model)

        short = os.path.basename(run_dir.rstrip("/\\"))
        self.lbl_path.configure(text=f"Loaded: {short}   ({tcl_path})")
        self.redraw()

    def redraw(self):
        self.scale_val.configure(text=f"{self.scale_var.get():.0f}x")
        self.ax.cla()
        self._style_axes()
        if not self.model:
            self.ax.text2D(0.05, 0.95, "No model loaded", transform=self.ax.transAxes, color="#333")
            self.canvas.draw_idle()
            return

        model = self.model
        disp = self.disp
        s = float(self.scale_var.get())

        # map for deformed coords
        def coord(n: int, deformed: bool):
            x, y, z = model.nodes.get(n, (0.0, 0.0, 0.0))
            if deformed and disp and n in disp:
                ux, uy, uz = disp[n]
                x += s * ux
                y += s * uy
                z += s * uz
            # plot mapping for nicer view: (x, z, y)
            return x, z, y

        # Identify link elements
        link_types = {"twoNodeLink", "zeroLength", "zeroLengthND", "twoNodeLinkND"}

        # Plot elements
        if self.var_show_undeformed.get():
            for e in model.elements:
                i, j = e["i"], e["j"]
                x1, y1, z1 = coord(i, False)
                x2, y2, z2 = coord(j, False)
                if e["type"] in link_types and self.var_show_links.get():
                    self.ax.plot([x1,x2],[y1,y2],[z1,z2], linewidth=2.2, color="#111111", alpha=0.75)
                else:
                    self.ax.plot([x1,x2],[y1,y2],[z1,z2], linewidth=1.4, color="#2b6cb0", alpha=0.40)

        if self.var_show_deformed.get() and disp is not None:
            for e in model.elements:
                i, j = e["i"], e["j"]
                x1, y1, z1 = coord(i, True)
                x2, y2, z2 = coord(j, True)
                if e["type"] in link_types and self.var_show_links.get():
                    self.ax.plot([x1,x2],[y1,y2],[z1,z2], linewidth=3.0, color="#111111", alpha=0.95)
                else:
                    self.ax.plot([x1,x2],[y1,y2],[z1,z2], linewidth=2.0, color="#1e88e5", alpha=0.90)

        # Plot supports
        if self.var_show_supports.get() and model.fixities:
            xs=[]; ys=[]; zs=[]
            for n, dofs in model.fixities.items():
                x, y, z = coord(n, False)
                xs.append(x); ys.append(y); zs.append(z)
            self.ax.scatter(xs, ys, zs, s=24, c="#d32f2f", marker="s", depthshade=False, alpha=0.95, label="Supports")

        # Auto equal aspect & view
        self._auto_aspect()
        self.ax.view_init(elev=18, azim=-55)
        self.canvas.draw_idle()

    def _auto_aspect(self):
        # Equal-ish aspect for 3D
        xs=[]; ys=[]; zs=[]
        for (x,y,z) in self.model.nodes.values():
            # mapped coords
            xs.append(x); ys.append(z); zs.append(y)
        if not xs: 
            return
        x_min,x_max=min(xs),max(xs)
        y_min,y_max=min(ys),max(ys)
        z_min,z_max=min(zs),max(zs)
        max_range=max(x_max-x_min, y_max-y_min, z_max-z_min)
        cx=(x_min+x_max)/2; cy=(y_min+y_max)/2; cz=(z_min+z_max)/2
        r=max_range/2 if max_range>0 else 1
        self.ax.set_xlim(cx-r, cx+r)
        self.ax.set_ylim(cy-r, cy+r)
        self.ax.set_zlim(cz-r, cz+r)
