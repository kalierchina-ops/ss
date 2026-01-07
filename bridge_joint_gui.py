import customtkinter as ctk
import re
import pandas as pd
import glob
from tkinter import ttk, filedialog
import tkinter as tk
from tkinter import simpledialog, messagebox
import threading
import queue
import traceback

try:
    from ai_calibrator import InverseAnalyzer, ParamSpec
except Exception:
    InverseAnalyzer = None
    ParamSpec = None
try:
    from dataset_generator import DesignEngine as DatasetDesignEngine, FixedConnectionInputs
except Exception:
    DatasetDesignEngine = None
    FixedConnectionInputs = None
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# 3D display convention
# Engineering model uses: X = span, Y = vertical (depth), Z = width/out-of-plane
# Matplotlib's 3D camera behaves more 'CAD-like' with Z as the visual 'up' axis.
# To avoid confusion, we render using a swapped Y/Z mapping by default:
#   plot(x,y,z) = (x, z, y)  -> so engineering Y appears as the 'up' axis in view.
# This is DISPLAY-ONLY (does not affect OpenSees / analysis coordinates).
PLOT_SWAP_YZ = True

def p3(x, y, z):
    """Map engineering coordinates (x,y,z) to plotting coordinates."""
    if PLOT_SWAP_YZ:
        return (x, z, y)
    return (x, y, z)
# ──────────────────────────────────────────────────────────────────────────────

import os
import sys
import subprocess
import re
import math
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from opensees.runner import run_opensees_case, OpenSeesNotFound
from opensees.moment_curvature import (
    CompositeSectionParams, RCSectionParams,
    compute_composite_mk, compute_rc_mk, compute_both_mk,
    extract_composite_params_from_gui, extract_rc_params_from_gui
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ===================== Abaqus-like View Style =====================
# Requested: make web bolts/anchors visible and improve realism/contrast.
# We render the 3D viewport with a light background + crisp edges,
# similar to Abaqus/CAE defaults.
ABAQUS_STYLE = True

def _get_view_palette():
    """Return a dict of RGBA/RGB colors used in rendering."""
    if ABAQUS_STYLE:
        return {
            "bg": (0.97, 0.97, 0.97, 1.0),
            "pane": (0.97, 0.97, 0.97, 1.0),
            "concrete": (0.75, 0.75, 0.78),     # Slightly more visible
            "steel": (0.20, 0.45, 0.82),        # Blue plates
            "fastener": "#1a1a1a",              # Dark bolts (visible)
            "fastener_head": "#333333",         # Bolt heads
            "rebar": "#c0392b",
            "stirrup": "#8e44ad",
            "edge": (0.1, 0.1, 0.1, 0.4),       # Stronger edges
        }
    # Legacy dark style
    return {
        "bg": (0.02, 0.02, 0.02, 1.0),
        "pane": (0.02, 0.02, 0.02, 1.0),
        "concrete": (0.88, 0.88, 0.88),
        "steel": (0.15, 0.55, 0.90),
        "fastener": "#2b2b2b",
        "fastener_head": "#444444",
        "rebar": "#ff6b6b",
        "stirrup": "#9b59b6",
        "edge": (1, 1, 1, 0.03),
    }


# ===================== 3D Drawing Functions =====================
def add_tube(ax, p0, p1, r, color, alpha=1.0, n_theta=8, n_len=2, use_simple=False):
    p0 = np.asarray(p3(p0[0], p0[1], p0[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p0, dtype=float)
    p1 = np.asarray(p3(p1[0], p1[1], p1[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p1, dtype=float)
    v = p1 - p0
    L = np.linalg.norm(v)
    if L <= 1e-9 or r <= 0:
        return
    
    if use_simple:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], 
                color=color, linewidth=max(2.8, r*0.9), alpha=alpha, solid_capstyle='round')
        return
    
    v = v / L
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, v)) > 0.85:
        a = np.array([0.0, 1.0, 0.0])

    u = np.cross(v, a)
    u = u / (np.linalg.norm(u) + 1e-12)
    w = np.cross(v, u)
    w = w / (np.linalg.norm(w) + 1e-12)

    t = np.linspace(0.0, 1.0, n_len)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta)
    T, TH = np.meshgrid(t, th)

    center = p0[None, None, :] + (T[:, :, None] * (p1 - p0)[None, None, :])
    circle = (np.cos(TH)[:, :, None] * u[None, None, :] +
              np.sin(TH)[:, :, None] * w[None, None, :])

    pts = center + r * circle
    ax.plot_surface(pts[:, :, 0], pts[:, :, 1], pts[:, :, 2], 
                   color=color, alpha=alpha, linewidth=0, antialiased=False, shade=True)


def add_cylinder_x(ax, x0, x1, yc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (x0, yc, zc), (x1, yc, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_y(ax, y0, y1, xc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, y0, zc), (xc, y1, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_z(ax, z0, z1, xc, yc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, yc, z0), (xc, yc, z1), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cuboid(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.18, edge_color=(1, 1, 1, 0.03)):
    v = np.array([
        p3(x0, y0, z0), p3(x1, y0, z0), p3(x1, y1, z0), p3(x0, y1, z0),
        p3(x0, y0, z1), p3(x1, y0, z1), p3(x1, y1, z1), p3(x0, y1, z1),
    ], dtype=float)
    faces = [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[0], v[3], v[7], v[4]],
    ]
    poly = Poly3DCollection(
        faces,
        facecolors=color,
        edgecolors=edge_color,
        linewidths=0.7,
        alpha=alpha,
    )
    ax.add_collection3d(poly)

def clamp(a, lo, hi):
    return max(lo, min(hi, a))

def z_positions_for_bars(b, cover, stir_d, bar_d, n):
    if n <= 1:
        return np.array([0.0])
    # IMPORTANT (project convention):
    #   - 'cover' is the clear cover to the *surface* of the first longitudinal bar layer.
    #   - DO NOT include stirrup diameter when locating longitudinal bars.
    z0 = -b/2 + (cover + bar_d/2)
    z1 = +b/2 - (cover + bar_d/2)
    if z1 <= z0:
        return np.array([0.0])
    return np.linspace(z0, z1, n)


# ===================== APP =====================
class Joint3DApp(ctk.CTk):
    PROTRUDE = 15.0  # Real bolt protrusion (mm)

    def __init__(self, sample_only: bool = False):
        super().__init__()
        self.sample_only = bool(sample_only)

        self.saved_view = None
        self.title("Bridge Joint Suite v3.3 (Pure Research - Auto Props)")
        self.geometry("1600x900")
        self.configure(fg_color="#0a0a0a")

        # State
        self._redraw_job = None
        self._base_limits = None
        self._last_mouse_event = None
        self._current_view = "3D"  # "3D" or "Results"
        self.last_run_dir = None
        self.last_tcl_path = None
        self._saved_analyses = {}  # {name: results_dict}
        self._current_results = None

        # Grid
        self.grid_columnconfigure(0, weight=0, minsize=310)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ========== LEFT SIDEBAR ==========
        self.sidebar = ctk.CTkFrame(self, width=310, corner_radius=0, fg_color="#1a1a2e")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(1, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.sidebar, text="⚙️ Parameters", 
            font=("Arial", 16, "bold"), text_color="#5dade2"
        ).grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 5))

                # ===== MAIN TABVIEW (3 only) =====
        self.main_tabs = ctk.CTkTabview(
            self.sidebar,
            fg_color="#16213e",
            segmented_button_fg_color="#1a1a2e",
            segmented_button_selected_color="#5dade2",
            segmented_button_selected_hover_color="#3498db",
            segmented_button_unselected_color="#1a1a2e",
            segmented_button_unselected_hover_color="#2c3e50"
        )
        self.main_tabs.grid(row=1, column=0, sticky="nsew", padx=4, pady=3)

        # Main tabs
        self.main_tab_sample = self.main_tabs.add("🧩 Sample")
        self.main_tab_study  = None
        self.main_tab_ai     = None
        if not self.sample_only:
            self.main_tab_study  = self.main_tabs.add("📚 Study")
            self.main_tab_ai     = self.main_tabs.add("🤖 AI")

        # ===== SAMPLE (Manual single-sample workflow) =====
        # ===== CUSTOM TAB SYSTEM =====
        # Header showing current tab name
        self.current_tab_label = ctk.CTkLabel(
            self.main_tab_sample,
            text="📐 Beam",
            font=("Arial", 14, "bold"),
            text_color="#5dade2",
            anchor="w"
        )
        self.current_tab_label.pack(fill="x", padx=8, pady=(8, 4))
        
        # Tab buttons row
        self.tab_buttons_frame = ctk.CTkFrame(self.main_tab_sample, fg_color="transparent", height=30)
        self.tab_buttons_frame.pack(fill="x", padx=4, pady=(0, 4))
        
        # Create tab buttons
        self.tab_frames = {}  # Store content frames
        self.tab_buttons = {}  # Store buttons
        
        tab_configs = [
            ("beam", "Beam", "📐"),
            ("conn", "Connect", "🔩"),
            ("rebar", "Rebar", "🔗"),
            ("mat", "Material", "🧱"),
            ("analysis", "Analysis", "📊"),
        ]
        
        for i, (key, name, icon) in enumerate(tab_configs):
            btn = ctk.CTkButton(
                self.tab_buttons_frame,
                text=f"{icon}",
                width=50,
                height=26,
                font=("Arial", 12),
                fg_color="#1a1a2e" if i > 0 else "#5dade2",
                hover_color="#3498db",
                text_color="#fff",
                command=lambda k=key, n=name, ic=icon: self._switch_tab(k, n, ic)
            )
            btn.pack(side="left", padx=2)
            self.tab_buttons[key] = btn
        
        # Content container
        self.tab_content = ctk.CTkFrame(self.main_tab_sample, fg_color="transparent")
        self.tab_content.pack(fill="both", expand=True, padx=2, pady=2)
        
        # Create scrollable frames for each tab
        for key, name, icon in tab_configs:
            frame = ctk.CTkScrollableFrame(self.tab_content, fg_color="transparent")
            self.tab_frames[key] = frame
        
        # Show first tab by default
        self.tab_frames["beam"].pack(fill="both", expand=True)
        self.current_tab = "beam"
        
        # Assign to old variable names for compatibility
        self.beam_scroll = self.tab_frames["beam"]
        self.conn_scroll = self.tab_frames["conn"]
        self.rebar_scroll = self.tab_frames["rebar"]
        self.materials_scroll = self.tab_frames["mat"]
        
        # Analysis tab needs special handling (has header + scroll)
        self.tab_analysis_content = self.tab_frames["analysis"]
        
        # Analysis tab header
        self.analysis_header = ctk.CTkFrame(self.tab_analysis_content, fg_color="transparent")
        self.analysis_header.pack(fill="x", padx=4, pady=(4, 0))

        ctk.CTkLabel(self.analysis_header, text="Run Analysis", text_color="#fff", font=("Arial", 11, "bold")).pack(side="left")
        self.btn_run_single = ctk.CTkButton(
            self.analysis_header,
            text="▶ Run",
            width=70,
            height=26,
            font=("Arial", 11, "bold"),
            fg_color="#27ae60",
            hover_color="#2ecc71",
            command=self._run_analysis
        )
        self.btn_run_single.pack(side="right")

        self.analysis_scroll = ctk.CTkScrollableFrame(self.tab_analysis_content, fg_color="transparent")
        self.analysis_scroll.pack(fill="both", expand=True, padx=0, pady=(4, 0))

        # ===== STUDY TAB (if not sample_only) =====
        self.study_tabs = None
        self.tab_samples = None
        if not self.sample_only:
            self.samples_scroll = ctk.CTkScrollableFrame(self.main_tab_study, fg_color="transparent")
            self.samples_scroll.pack(fill="both", expand=True, padx=4, pady=4)
            self.tab_samples = self.main_tab_study

        # ===== AI TAB =====
        self.ai_tabs = None
        self.tab_ai = None
        if not self.sample_only:
            self.ai_scroll = ctk.CTkScrollableFrame(self.main_tab_ai, fg_color="transparent")
            self.ai_scroll.pack(fill="both", expand=True, padx=4, pady=4)
            self.tab_ai = self.main_tab_ai

        # Build inputs
        self._build_beam_tab()
        self._build_conn_tab()
        self._build_rebar_tab()
        self._build_materials_tab()
        self._build_analysis_tab()
        if not self.sample_only:
            self._build_samples_tab()
            self._build_ai_tab()

        # NOTE: "Run Analysis" button is now placed inside the **Sample** workflow only
        # (see _build_analysis_tab), so it does not appear in other main tabs.

        # ========== RIGHT VIEWPORT ==========
        self.view = ctk.CTkFrame(self, corner_radius=0, fg_color="#0a0a0a")
        self.view.grid(row=0, column=1, sticky="nsew")
        self.view.grid_rowconfigure(1, weight=1)
        self.view.grid_columnconfigure(0, weight=1)

        # Control bar
        self.ctrl = ctk.CTkFrame(self.view, fg_color="#16213e", height=55, corner_radius=0)
        self.ctrl.grid(row=0, column=0, sticky="ew")
        self.ctrl.grid_propagate(False)

        # View toggle buttons (3D Model / Results)
        toggle_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        toggle_frame.pack(side="left", padx=15, pady=10)
        
        self.btn_3d = ctk.CTkButton(
            toggle_frame, text="🏗️ 3D Model", width=120, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            command=lambda: self._switch_view("3D")
        )
        self.btn_3d.pack(side="left", padx=3)
        
        self.btn_results = ctk.CTkButton(
            toggle_frame, text="📊 Results", width=120, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#0f3460", hover_color="#00a8cc", text_color="#fff",
            command=lambda: self._switch_view("Results")
        )
        self.btn_results.pack(side="left", padx=3)

        # Scientific view is a DOE/monitor_points explorer.
        # In SAMPLE-ONLY mode we hide it completely to avoid confusion.
        if not self.sample_only:
            self.btn_scientific = ctk.CTkButton(
                toggle_frame, text="🧪 Scientific", width=140, height=38,
                font=("Arial", 13, "bold"),
                fg_color="#0f3460", hover_color="#00a8cc", text_color="#fff",
                command=lambda: self._switch_view("Scientific")
            )
            self.btn_scientific.pack(side="left", padx=3)
        else:
            self.btn_scientific = None


        # 3D Control buttons
        btn_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        btn_frame.pack(side="left", padx=15, pady=10)

        btn_style = {"width": 50, "height": 38, "font": ("Arial", 16, "bold"),
                     "fg_color": "#00d4ff", "hover_color": "#00a8cc", "text_color": "#000"}
        
        ctk.CTkButton(btn_frame, text="+", command=lambda: self._zoom_button(1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="-", command=lambda: self._zoom_button(-1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="⛶", command=self._fit_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="🏠", command=self._reset_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="↻", command=self.draw_3d, **btn_style).pack(side="left", padx=3)
        # Zoom to joint region button
        ctk.CTkButton(btn_frame, text="🔩", command=self._zoom_to_joint, width=50, height=38,
                     font=("Arial", 16), fg_color="#ff6b35", hover_color="#ff8c5a", 
                     text_color="#fff").pack(side="left", padx=3)

        # Quality (rendering)
        qual_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        qual_frame.pack(side="right", padx=15, pady=10)
        ctk.CTkLabel(qual_frame, text="Render:", font=("Arial", 13, "bold"), text_color="#00d4ff").pack(side="left", padx=5)
        self.in_quality = ctk.CTkOptionMenu(
            # Default should be light/fast while rotating; user can switch to a heavier "Quality" mode.
            qual_frame, values=["Fast", "Quality"],
            width=100, height=32, fg_color="#0f3460", button_color="#00d4ff",
            button_hover_color="#00a8cc", dropdown_fg_color="#16213e",
            command=lambda _: self._schedule_redraw(100)
        )
        self.in_quality.set("Fast")
        self.in_quality.pack(side="left")

        # ========== 3D CANVAS CONTAINER ==========
        container_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
        self.canvas_container = ctk.CTkFrame(self.view, fg_color=container_bg, corner_radius=0)
        self.canvas_container.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.canvas_container.grid_rowconfigure(0, weight=1)
        self.canvas_container.grid_columnconfigure(0, weight=1)
        self.canvas_container.grid_propagate(False)

        # Create figure
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.fig = Figure(facecolor=fig_bg)
        self.fig.set_constrained_layout(False)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], projection='3d')
        # Keep camera stable across redraws (do not auto-reset zoom)
        self._view_initialized = False
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.ax.set_facecolor(fig_bg)

        # Small axes triad (overlay) for orientation
        # (kept lightweight so it doesn't slow down interaction)
        self.ax_triad = self.fig.add_axes([0.02, 0.02, 0.18, 0.18], projection='3d')
        try:
            self.ax_triad.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_container)
        self.canvas_widget = self.canvas.get_tk_widget()
        canvas_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.canvas_widget.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        # Events
        self.canvas_widget.bind("<Configure>", self._on_canvas_resize, add="+")
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("scroll_event", self._on_scroll_zoom_cursor)

        # Triad update throttling
        self._triad_job = None

        # ========== RESULTS VIEW ==========
        self._build_results_view()
        if not self.sample_only:
            self._build_scientific_results_view()
        else:
            self.scientific_frame = None

        self.after(300, self.draw_3d)

# ===================== GUI Helpers =====================
    def _section(self, parent, text):
        """Creates a section header."""
        lbl = ctk.CTkLabel(
            parent,
            text=text,
            font=("Arial", 10, "bold"),
            fg_color="transparent",
            text_color="#5dade2",
            anchor="w",
            height=20,
        )
        lbl.pack(fill="x", padx=2, pady=(4, 1))

    def _switch_tab(self, key, name, icon):
        """Switch to a different tab."""
        # Hide current tab
        if hasattr(self, 'current_tab') and self.current_tab in self.tab_frames:
            self.tab_frames[self.current_tab].pack_forget()
        
        # Show new tab
        self.tab_frames[key].pack(fill="both", expand=True)
        self.current_tab = key
        
        # Update header
        self.current_tab_label.configure(text=f"{icon} {name}")
        
        # Update button colors
        for k, btn in self.tab_buttons.items():
            if k == key:
                btn.configure(fg_color="#5dade2")
            else:
                btn.configure(fg_color="#1a1a2e")

    def _row(self, parent, auto_pack=True):
        """Creates a container frame for a row of inputs."""
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        if auto_pack:
            frame.pack(fill="x", padx=2, pady=1)
        # Make entry columns expand
        frame.grid_columnconfigure(1, weight=1, minsize=60)
        frame.grid_columnconfigure(3, weight=1, minsize=60)
        return frame

    def _entry(self, parent, label, default, col, label_width=55):
        """Creates a compact Label + Entry pair."""
        # Shorten labels
        label = re.sub(r"\s*(\[optional\]|\(optional\))\s*", "", label, flags=re.I)
        label = label.replace(" (mm)", "")
        label = label.replace(" (-)", "")
        label = label.replace(" (MPa)", "")
        label = re.sub(r"\s+", " ", label).strip()
        
        # Label
        lbl = ctk.CTkLabel(
            parent,
            text=label,
            font=("Arial", 10),
            width=label_width,
            anchor="w",
            text_color="#888",
        )
        lbl.grid(row=0, column=col, sticky="w", padx=(2, 2))

        # Entry - wider to show numbers
        e = ctk.CTkEntry(
            parent,
            width=65,
            height=24,
            fg_color="#0d1b2a",
            border_color="#333",
            border_width=1,
            text_color="#fff",
            font=("Arial", 10),
        )
        e.insert(0, str(default))
        e.grid(row=0, column=col + 1, sticky="ew", padx=(0, 4))

        e.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        e.bind("<FocusOut>", lambda _: self._schedule_redraw(200))
        return e

    def _option(self, parent, label, values, default, col, label_width=55):
        """Creates a compact Label + OptionMenu pair."""
        label = re.sub(r"\s*(\[optional\]|\(optional\))\s*", "", label, flags=re.I)
        label = label.replace(" (mm)", "")
        label = re.sub(r"\s+", " ", label).strip()
        
        # Label
        ctk.CTkLabel(
            parent,
            text=label,
            font=("Arial", 10),
            width=label_width,
            anchor="w",
            text_color="#888",
        ).grid(row=0, column=col, sticky="w", padx=(2, 2))

        # Dropdown
        o = ctk.CTkOptionMenu(
            parent,
            values=values,
            width=65,
            height=22,
            fg_color="#0d1b2a",
            button_color="#333",
            dropdown_fg_color="#0d1b2a",
            text_color="#fff",
            font=("Arial", 10),
            command=lambda _: self._schedule_redraw(),
        )
        o.set(default)
        o.grid(row=0, column=col + 1, sticky="ew", padx=(0, 4))
        return o
# =======================================================


    # ========== BUILD TABS ==========
    def _build_beam_tab(self):
        """Beam geometry and view settings"""
        parent = self.beam_scroll
        
        self._section(parent, "📐 Beam Dimensions")
        
        f1 = self._row(parent)
        self.in_H = self._entry(f1, "H", 500, 0, label_width=30)
        self.in_b = self._entry(f1, "b", 250, 2, label_width=30)
        
        f2 = self._row(parent)
        self.in_span = self._entry(f2, "Span", 1500, 0, label_width=50)
        self.in_cover = self._entry(f2, "Cover", 35, 2, label_width=50)
        
        f3 = self._row(parent)
        self.os_endoff = self._entry(f3, "End Offset", 100, 0, label_width=70)

    def _build_conn_tab(self):
        """Connection details: steel plates & bolts"""
        parent = self.conn_scroll
        
        self._section(parent, "🔩 Steel Plates")
        f1 = self._row(parent)
        self.in_p_len = self._entry(f1, "Length", 800, 0, label_width=50)
        self.in_top_t = self._entry(f1, "Top t", 12, 2, label_width=45)
        
        f2 = self._row(parent)
        self.in_side_t = self._entry(f2, "Side t", 10, 0, label_width=50)
        
        self._section(parent, "🔧 Side Bolts")
        f3 = self._row(parent)
        self.in_edge_x = self._entry(f3, "Edge X", 50, 0, label_width=50)
        self.in_pitch_x = self._entry(f3, "Pitch X", 80, 2, label_width=50)
        
        f4 = self._row(parent)
        self.in_gage_y = self._entry(f4, "Gage Y", 100, 0, label_width=50)
        self.in_side_bolt_d = self._entry(f4, "Bolt Ø", 16, 2, label_width=50)
        
        f5 = self._row(parent)
        ctk.CTkLabel(f5, text="Pattern", font=("Arial", 10), width=50, anchor="w",
                    text_color="#aaa").grid(row=0, column=0, sticky="w", padx=2)
        self.in_pattern = ctk.CTkEntry(f5, width=140, height=24, fg_color="#1a1a2e", border_color="#444", border_width=1, font=("Arial", 10))
        self.in_pattern.insert(0, "2,2,2,2")
        self.in_pattern.grid(row=0, column=1, columnspan=3, sticky="w", padx=2)
        self.in_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())

        self._section(parent, "🔺 Top Anchors")
        f6 = self._row(parent)
        self.in_embed = self._entry(f6, "Embed", 150, 0, label_width=50)
        self.in_top_bolt_d = self._entry(f6, "Anchor Ø", 20, 2, label_width=55)

        f7 = self._row(parent)
        self.in_top_edge_x = self._entry(f7, "Edge X", 60, 0, label_width=50)
        self.in_top_pitch_x = self._entry(f7, "Pitch X", 120, 2, label_width=50)

        f8 = self._row(parent)
        self.in_top_gage_z = self._entry(f8, "Gage Z", 150, 0, label_width=50)
        ctk.CTkLabel(f8, text="Pattern", font=("Arial", 10), width=50, anchor="w",
                    text_color="#aaa").grid(row=0, column=2, sticky="w", padx=2)
        self.in_top_pattern = ctk.CTkEntry(f8, width=100, height=24, fg_color="#1a1a2e", border_color="#444", border_width=1, font=("Arial", 10))
        self.in_top_pattern.insert(0, "2,1,2")
        self.in_top_pattern.grid(row=0, column=3, sticky="w", padx=2)
        self.in_top_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        # Epoxy inputs removed in v21 (concreteCut_noEpoxy)

    def _build_rebar_tab(self):
        """Reinforcement: stirrups and longitudinal bars"""
        parent = self.rebar_scroll

        # Layer gap row - initially hidden
        f4 = self._row(parent, auto_pack=False)
        self.row_layer_gap = f4
        self.in_layer_gap = self._entry(f4, "Layer gap", 25, 0, label_width=60)

        self._section(parent, "📊 Hogging (Top Tension)")
        f5 = self._row(parent)
        self.in_hog_layers = self._option(f5, "Layers", ["1", "2"], "1", 0, label_width=45)
        self.in_hog_length = self._entry(f5, "Length", 800, 2, label_width=45)
        
        f6 = self._row(parent)
        self.in_hog_n1 = self._entry(f6, "L1 n", 4, 0, label_width=35)
        self.in_hog_d1 = self._entry(f6, "L1 Ø", 16, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f7 = self._row(parent, auto_pack=False)
        self.row_hog_layer2 = f7
        self.in_hog_n2 = self._entry(f7, "L2 n", 4, 0, label_width=35)
        self.in_hog_d2 = self._entry(f7, "L2 Ø", 16, 2, label_width=35)
        
        f8 = self._row(parent)
        self.row_hog_comp = f8
        self.in_hog_comp_n = self._entry(f8, "Comp n", 2, 0, label_width=45)
        self.in_hog_comp_d = self._entry(f8, "Comp Ø", 12, 2, label_width=45)

        f8b = self._row(parent)
        self.in_hog_comp_len = self._entry(f8b, "Comp Len", 0, 0, label_width=55)

        self._section(parent, "📈 Sagging (Bottom Tension)")
        f9 = self._row(parent)
        self.in_sag_layers = self._option(f9, "Layers", ["1", "2"], "1", 0, label_width=45)
        self.in_sag_length = self._entry(f9, "Length", 1200, 2, label_width=45)
        
        # Configure layer change callbacks
        self.in_hog_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        self.in_sag_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        
        f10 = self._row(parent)
        self.in_sag_n1 = self._entry(f10, "L1 n", 4, 0, label_width=35)
        self.in_sag_d1 = self._entry(f10, "L1 Ø", 16, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f11 = self._row(parent, auto_pack=False)
        self.row_sag_layer2 = f11
        self.in_sag_n2 = self._entry(f11, "L2 n", 4, 0, label_width=35)
        self.in_sag_d2 = self._entry(f11, "L2 Ø", 16, 2, label_width=35)
        
        f12 = self._row(parent)
        self.row_sag_comp = f12
        self.in_sag_comp_n = self._entry(f12, "Comp n", 0, 0, label_width=45)
        self.in_sag_comp_d = self._entry(f12, "Comp Ø", 12, 2, label_width=45)

        f12b = self._row(parent)
        self.in_sag_comp_len = self._entry(f12b, "Comp Len", 0, 0, label_width=55)
        
        # Initialize visibility
        self._update_rebar_layer_visibility()
    def _build_materials_tab(self):
        """Materials (single-sample manual entry)."""
        parent = self.materials_scroll

        # Concrete02
        self._section(parent, "🧱 Concrete")

        f1 = self._row(parent)
        self.mat_fc = self._entry(f1, "fc'", 35.0, 0, label_width=35)
        self.mat_Ec = self._entry(f1, "Ec", 30000.0, 2, label_width=35)

        f2 = self._row(parent)
        self.mat_epsc0 = self._entry(f2, "epsc0", -0.002, 0, label_width=45)
        self.mat_fcu = self._entry(f2, "fcu", -20.0, 2, label_width=35)

        f3 = self._row(parent)
        self.mat_epscu = self._entry(f3, "epscu", -0.006, 0, label_width=45)
        self.mat_lambda = self._entry(f3, "λ", 0.10, 2, label_width=25)

        f4 = self._row(parent)
        self.mat_ft = self._entry(f4, "ft", 3.0, 0, label_width=25)
        self.mat_Ets = self._entry(f4, "Ets", 200.0, 2, label_width=30)

        # Rebar
        self._section(parent, "🧲 Rebar")
        fr1 = self._row(parent)
        self.mat_rebar_fy = self._entry(fr1, "fy", 500.0, 0, label_width=25)
        self.mat_rebar_E = self._entry(fr1, "Es", 200000.0, 2, label_width=25)

        fr2 = self._row(parent)
        self.mat_rebar_b = self._entry(fr2, "b", 0.01, 0, label_width=20)
        self.mat_rebar_R0 = self._entry(fr2, "R0", 18.0, 2, label_width=25)

        fr3 = self._row(parent)
        self.mat_rebar_cR1 = self._entry(fr3, "cR1", 0.925, 0, label_width=30)
        self.mat_rebar_cR2 = self._entry(fr3, "cR2", 0.15, 2, label_width=30)

        # Steel Plate
        self._section(parent, "🔩 Steel Plate")
        fp1 = self._row(parent)
        self.mat_plate_fy = self._entry(fp1, "fy", 355.0, 0, label_width=25)
        self.mat_plate_E = self._entry(fp1, "Es", 200000.0, 2, label_width=25)

        fp2 = self._row(parent)
        self.mat_plate_b = self._entry(fp2, "b", 0.01, 0, label_width=20)
        self.mat_plate_R0 = self._entry(fp2, "R0", 18.0, 2, label_width=25)

        fp3 = self._row(parent)
        self.mat_plate_cR1 = self._entry(fp3, "cR1", 0.925, 0, label_width=30)
        self.mat_plate_cR2 = self._entry(fp3, "cR2", 0.15, 2, label_width=30)

        fp4 = self._row(parent)
        self.mat_plate_eps_u = self._entry(fp4, "eps_u", 0.15, 0, label_width=40)

        # Bolts
        self._section(parent, "🧷 Bolts")
        fb1 = self._row(parent)
        self.mat_bolt_fy = self._entry(fb1, "fy", 640.0, 0, label_width=25)
        self.mat_bolt_E = self._entry(fb1, "Es", 200000.0, 2, label_width=25)

        fb2 = self._row(parent)
        self.mat_bolt_b = self._entry(fb2, "b", 0.01, 0, label_width=20)
        self.mat_bolt_R0 = self._entry(fb2, "R0", 18.0, 2, label_width=25)

        fb3 = self._row(parent)
        self.mat_bolt_cR1 = self._entry(fb3, "cR1", 0.925, 0, label_width=30)
        self.mat_bolt_cR2 = self._entry(fb3, "cR2", 0.15, 2, label_width=30)

        fb4 = self._row(parent)
        self.mat_bolt_fu = self._entry(fb4, "fu", 0.0, 0, label_width=25)

    def _toggle_mat_fields(self):
        """Deprecated: calibration toggle removed (fields are always visible)."""
        return

    def _build_analysis_tab(self):
        """Analysis settings for OpenSees"""
        parent = self.analysis_scroll        
        # OpenSees Settings
        self._section(parent, "⚙️ OpenSees Settings")
        
        fr1 = ctk.CTkFrame(parent, fg_color="transparent")
        fr1.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr1, text="OpenSees Path", text_color="#a8dadc").pack(side="left")
        
        # Browse button
        browse_btn = ctk.CTkButton(fr1, text="Browse...", width=70, height=24,
                                    command=self._browse_opensees,
                                    fg_color="#2a6f97", hover_color="#1d4e6e")
        browse_btn.pack(side="right", padx=(4, 0))
        
        self.os_exe_entry = ctk.CTkEntry(fr1, width=180)
        self.os_exe_entry.insert(0, os.path.join("opensees", "OpenSees.exe"))
        self.os_exe_entry.pack(side="right")
        
        # Mesh Settings
        self._section(parent, "🔲 Mesh Settings")
        f1 = self._row(parent)
        self.os_nelem = self._entry(f1, "Elements/Span (-)", 12, 0)
        # End Offset moved to Beam Dimensions tab (single source of truth)
        # Load Settings
        self._section(parent, "📥 Load Settings")
        fr2 = ctk.CTkFrame(parent, fg_color="transparent")
        fr2.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr2, text="Load Span", text_color="#a8dadc").pack(side="left")
        self.os_loadspan_var = ctk.StringVar(value="Left")
        self.os_loadspan_menu = ctk.CTkOptionMenu(fr2, values=["Left", "Right", "Both"], 
                                                   variable=self.os_loadspan_var, width=100)
        self.os_loadspan_menu.pack(side="right")

        # Guided loading: lock axial translation at load point(s)
        self.var_guided_loading = ctk.BooleanVar(value=True)
        self.os_guided_chk = ctk.CTkCheckBox(fr2, text="Guided load (lock X at load points)",
                                             variable=self.var_guided_loading)
        self.os_guided_chk.pack(side="left", padx=(12,0))
        # Visualization export (full-field)
        self._section(parent, "🎞️ Visualization Export")

        frv0 = self._row(parent)
        self.var_viz_export = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            frv0,
            text="Export full-field visualization files (NODE_COORDS.out, GLOBAL_DISP.out)",
            variable=self.var_viz_export
        ).pack(side="left", padx=6)

        frv1 = self._row(parent)
        self.in_viz_dt = self._entry(frv1, "Record interval dT (0 = every step)", 0.0, 0)



        # Control node for displacement control (useful when Load Span = Both)
        fr2b = ctk.CTkFrame(parent, fg_color="transparent")
        fr2b.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr2b, text="Control Node", text_color="#a8dadc").pack(side="left")
        self.os_controlnode_var = ctk.StringVar(value="Auto")
        self.os_controlnode_menu = ctk.CTkOptionMenu(fr2b, values=["Auto", "Left", "Right"],
                                                     variable=self.os_controlnode_var, width=100)
        self.os_controlnode_menu.pack(side="right")
        # OpenSees model dimension: this application runs the 3D model only (ndm=3, ndf=6).
        self.var_model3d = ctk.BooleanVar(value=True)
        # Displacement Control (simplified)
        self._section(parent, "⚙️ Solver Settings (Arc-Length)")
        f2 = self._row(parent)
        self.os_dutarget = self._entry(f2, "Stop Limit δ (mm)", 30, 0)
        self.os_duinc = self._entry(f2, "Init. Arc Radius (mm)", 0.5, 2)

        # Auto numerical settings (recommended) + Advanced (hidden)
        f2a = self._row(parent)
        self.var_os_auto_num = ctk.BooleanVar(value=True)
        self.chk_os_auto_num = ctk.CTkCheckBox(
            f2a, text="Auto (Research defaults)",
            variable=self.var_os_auto_num
        )
        self.chk_os_auto_num.grid(row=0, column=0, columnspan=2, sticky="w", padx=6)

        # Presets (used when Auto is enabled)
        self.os_preset_var = ctk.StringVar(value="Batch / AI (Robust)")
        self.os_preset_menu = ctk.CTkOptionMenu(
            f2a,
            values=["Batch / AI (Robust)", "Thesis Plot (High Precision)"],
            variable=self.os_preset_var,
            width=220,
            command=lambda _=None: (self._update_os_num_label(), self._on_os_auto_num_changed()),
        )
        self.os_preset_menu.grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 0))

        self.btn_os_adv = ctk.CTkButton(f2a, text="⚙ Advanced", width=120, command=self._toggle_os_advanced)
        self.btn_os_adv.grid(row=0, column=2, sticky="e", padx=6)

        # Show computed settings for transparency (read-only)
        self.lbl_os_num = ctk.CTkLabel(f2a, text="", text_color="#a8dadc", anchor="e", font=("Arial", 10))
        self.lbl_os_num.grid(row=0, column=3, sticky="e", padx=6)

        # Advanced numerical settings (hidden by default)
        self._os_adv_visible = False
        self._os_adv_rows = []

        f2b = self._row(parent)
        self._os_adv_rows.append(f2b)

        f3 = self._row(parent)
        self.os_tol = self._entry(f3, "Tolerance (-)", 1e-4, 0)
        self.os_maxiter = self._entry(f3, "Max Iter (-)", 100, 2)
        self._os_adv_rows.append(f3)

        # start hidden
        for fr in self._os_adv_rows:
            fr.pack_forget()

        # wire events
        self.chk_os_auto_num.configure(command=self._on_os_auto_num_changed)
        self.os_dutarget.bind("<KeyRelease>", lambda _: self._update_os_num_label())
        self._update_os_num_label()
        # Analysis Name
        self._section(parent, "📝 Analysis Name")
        fr3 = ctk.CTkFrame(parent, fg_color="transparent")
        fr3.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr3, text="Name", text_color="#a8dadc").pack(side="left")
        self.os_analysis_name = ctk.CTkEntry(fr3, width=200, placeholder_text="Auto timestamp if empty")
        self.os_analysis_name.pack(side="right")
        
        # Status
        self.os_status = ctk.CTkLabel(parent, text="Ready to analyze", text_color="#a8dadc", 
                                       wraplength=300, justify="left")
        self.os_status.pack(padx=10, pady=(15, 10), anchor="w")


    def _switch_view(self, view_name: str):
        """
        Switch the right-side view between:
          - "3D"      : main model viewer
          - "Results" : single-run results dashboard
          - "Scientific" : DOE / monitor_points explorer (disabled in SAMPLE-ONLY)
        """
        # Hide view frames (they live in self.view row=1)
        try:
            self.canvas_container.grid_remove()
        except Exception:
            pass
        try:
            self.results_frame.grid_remove()
        except Exception:
            pass
        try:
            self.scientific_frame.grid_remove()
        except Exception:
            pass

        # Show selected
        if view_name == "Results":
            self.results_frame.grid(row=1, column=0, sticky="nsew")
        elif view_name == "Scientific":
            if getattr(self, "scientific_frame", None) is None:
                try:
                    messagebox.showinfo("Scientific", "Scientific view is disabled in SAMPLE-ONLY mode.")
                except Exception:
                    pass
                view_name = "Results"
                self.results_frame.grid(row=1, column=0, sticky="nsew")
            else:
                self.scientific_frame.grid(row=1, column=0, sticky="nsew")
        else:
            # default: 3D
            self.canvas_container.grid(row=1, column=0, sticky="nsew")

        # Update toggle button colors (active / inactive)
        active = "#00d4ff"
        inactive = "#0f3460"
        text_active = "#000"
        text_inactive = "#fff"

        try:
            self.btn_3d.configure(fg_color=active if view_name == "3D" else inactive,
                                  text_color=text_active if view_name == "3D" else text_inactive)
            self.btn_results.configure(fg_color=active if view_name == "Results" else inactive,
                                       text_color=text_active if view_name == "Results" else text_inactive)
            if getattr(self, "btn_scientific", None) is not None:
                self.btn_scientific.configure(fg_color=active if view_name == "Scientific" else inactive,
                                          text_color=text_active if view_name == "Scientific" else text_inactive)
        except Exception:
            pass

    def _build_results_view(self):
        """Build results view with 4 plots and saved analyses list"""
        self.results_frame = ctk.CTkFrame(self.view, fg_color="#0a0a0a", corner_radius=0)
        # Don't grid it yet - will be shown when switching views
        
        self.results_frame.grid_rowconfigure(0, weight=1)
        self.results_frame.grid_columnconfigure(0, weight=1)
        self.results_frame.grid_columnconfigure(1, weight=1)
        self.results_frame.grid_columnconfigure(2, weight=0, minsize=250)
        
        # Create 4-plot figure (2x2)
        self.results_fig = Figure(figsize=(12, 8), facecolor='#0a0a0a')
        self.results_fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.1, hspace=0.35, wspace=0.25)
        
        # Create 4 subplots
        self.ax_pd = self.results_fig.add_subplot(221)  # P-δ curve
        self.ax_moment = self.results_fig.add_subplot(222)  # Moment distribution
        self.ax_energy = self.results_fig.add_subplot(223)  # Energy absorption
        self.ax_compare = self.results_fig.add_subplot(224)  # Compare analyses
        
        axes = [self.ax_pd, self.ax_moment, self.ax_energy, self.ax_compare]
        if hasattr(self, 'ax_ss'):
            axes.append(self.ax_ss)
        for ax in axes:
            ax.set_facecolor('#0a0a0a')
            ax.tick_params(colors='#888')
            ax.spines['bottom'].set_color('#444')
            ax.spines['top'].set_color('#444')
            ax.spines['left'].set_color('#444')
            ax.spines['right'].set_color('#444')
            ax.grid(True, alpha=0.2, color='#444')
        
        self.ax_pd.set_title("P-δ Curve (Total Load)", color='#00d4ff', fontsize=11)
        self.ax_pd.set_xlabel("δ (mm)", color='#888')
        self.ax_pd.set_ylabel("Total Load P_total (kN)", color='#888')
        
        self.ax_moment.set_title("Support Reactions vs Deflection", color='#00d4ff', fontsize=11)
        self.ax_moment.set_xlabel("Deflection δ (mm)", color='#888')
        self.ax_moment.set_ylabel("Reaction R (kN)", color='#888')
        
        self.ax_energy.set_title("Middle Support Reaction vs Total Load", color='#00d4ff', fontsize=11)
        self.ax_energy.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_energy.set_ylabel("Middle Reaction R_mid (kN)", color='#888')
        
        self.ax_compare.set_title("Compare Analyses", color='#00d4ff', fontsize=11)
        self.ax_compare.set_xlabel("δ (mm)", color='#888')
        self.ax_compare.set_ylabel("P (kN)", color='#888')

        if hasattr(self, 'ax_ss'):
            self.ax_ss.set_title("Stress–Strain (σ–ε) at Selected Fibers", color='#00d4ff', fontsize=11)
            self.ax_ss.set_xlabel("Strain ε (–)", color='#888')
            self.ax_ss.set_ylabel("Stress σ (MPa)", color='#888')

        if hasattr(self, 'ax_beta'):
            self.ax_beta.set_title("Moment Redistribution (β)", color='#00d4ff', fontsize=11)
            self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
            self.ax_beta.set_ylabel("β (%)", color='#888')

        
        # Scrollable plots area (so we can show more curves: P-δ, M-φ, reactions, stress–strain, ...)
        
        # Scrollable plots area (default visible)
        self.plots_scroll = ctk.CTkScrollableFrame(self.results_frame, fg_color="#0a0a0a")
        self.plots_scroll.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        self.plots_scroll.grid_columnconfigure(0, weight=1)

        # ---- Plot group 1: 2x2 summary figure ----
        results_canvas_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        results_canvas_frame.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 12))

        self.results_canvas = FigureCanvasTkAgg(self.results_fig, master=results_canvas_frame)
        self.results_canvas_widget = self.results_canvas.get_tk_widget()
        self.results_canvas_widget.configure(background='#0a0a0a')
        self.results_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 2: Stress–Strain (one plot, multiple curves) ----
        ss_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        ss_frame.grid(row=1, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.ss_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.ss_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_ss = self.ss_fig.add_subplot(111)
        self.ax_ss.set_facecolor('#0a0a0a')
        self.ax_ss.tick_params(colors='#888')
        self.ax_ss.grid(True, alpha=0.2, color='#444')
        self.ax_ss.set_title("Stress–Strain (σ–ε) at Selected Fibers", color='#00d4ff', fontsize=11)
        self.ax_ss.set_xlabel("Strain ε (–)", color='#888')
        self.ax_ss.set_ylabel("Stress σ (MPa)", color='#888')

        self.ss_canvas = FigureCanvasTkAgg(self.ss_fig, master=ss_frame)
        self.ss_canvas_widget = self.ss_canvas.get_tk_widget()
        self.ss_canvas_widget.configure(background='#0a0a0a')
        self.ss_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 3: Moment Redistribution (β) ----
        beta_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        beta_frame.grid(row=2, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.beta_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.beta_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_beta = self.beta_fig.add_subplot(111)
        self.ax_beta.set_facecolor('#0a0a0a')
        self.ax_beta.tick_params(colors='#888')
        self.ax_beta.grid(True, alpha=0.2, color='#444')
        self.ax_beta.set_title("Moment Redistribution (β)", color='#00d4ff', fontsize=11)
        self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_beta.set_ylabel("β (%)", color='#888')

        self.beta_canvas = FigureCanvasTkAgg(self.beta_fig, master=beta_frame)
        self.beta_canvas_widget = self.beta_canvas.get_tk_widget()
        self.beta_canvas_widget.configure(background='#0a0a0a')
        self.beta_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 4: Moment-Curvature (M-κ) for Hogging & Sagging ----
        mk_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        mk_frame.grid(row=3, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.mk_fig = Figure(figsize=(12, 5), facecolor='#0a0a0a')
        self.mk_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.15, wspace=0.25)
        
        # Two subplots: Hogging (composite) and Sagging (RC)
        self.ax_mk_hog = self.mk_fig.add_subplot(121)
        self.ax_mk_sag = self.mk_fig.add_subplot(122)
        
        for ax in [self.ax_mk_hog, self.ax_mk_sag]:
            ax.set_facecolor('#0a0a0a')
            ax.tick_params(colors='#888')
            ax.grid(True, alpha=0.2, color='#444')
            ax.spines['bottom'].set_color('#444')
            ax.spines['top'].set_color('#444')
            ax.spines['left'].set_color('#444')
            ax.spines['right'].set_color('#444')
        
        self.ax_mk_hog.set_title("M-κ Hogging (Composite)", color='#ff6b6b', fontsize=11)
        self.ax_mk_hog.set_xlabel("κ (1/mm)", color='#888')
        self.ax_mk_hog.set_ylabel("M (kN·m)", color='#888')
        
        self.ax_mk_sag.set_title("M-κ Sagging (RC)", color='#4ecdc4', fontsize=11)
        self.ax_mk_sag.set_xlabel("κ (1/mm)", color='#888')
        self.ax_mk_sag.set_ylabel("M (kN·m)", color='#888')

        self.mk_canvas = FigureCanvasTkAgg(self.mk_fig, master=mk_frame)
        self.mk_canvas_widget = self.mk_canvas.get_tk_widget()
        self.mk_canvas_widget.configure(background='#0a0a0a')
        self.mk_canvas_widget.pack(fill="both", expand=True)
        
        # Initialize M-κ results storage
        self._mk_results = {"hogging": None, "sagging": None}


        # ---- Plot group 5: Curvature at Critical Points (κ vs P) ----
        kappa_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        kappa_frame.grid(row=4, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.kappa_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.kappa_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_kappa = self.kappa_fig.add_subplot(111)
        self.ax_kappa.set_facecolor('#0a0a0a')
        self.ax_kappa.tick_params(colors='#888')
        self.ax_kappa.grid(True, alpha=0.2, color='#444')
        self.ax_kappa.set_title("Curvature at Critical Points (κ vs P)", color='#00d4ff', fontsize=11)
        self.ax_kappa.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_kappa.set_ylabel("κ (1/mm)  (absolute, +)", color='#888')

        self.kappa_canvas = FigureCanvasTkAgg(self.kappa_fig, master=kappa_frame)
        self.kappa_canvas_widget = self.kappa_canvas.get_tk_widget()
        self.kappa_canvas_widget.configure(background='#0a0a0a')
        self.kappa_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 6: Rotations (Rz) at Critical Points ----
        rot_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        rot_frame.grid(row=5, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.rot_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.rot_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_rot = self.rot_fig.add_subplot(111)
        self.ax_rot.set_facecolor('#0a0a0a')
        self.ax_rot.tick_params(colors='#888')
        self.ax_rot.grid(True, alpha=0.2, color='#444')
        self.ax_rot.set_title("Rotations at Critical Points (Rz vs P)", color='#00d4ff', fontsize=11)
        self.ax_rot.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_rot.set_ylabel("Rotation Rz (rad)", color='#888')

        self.rot_canvas = FigureCanvasTkAgg(self.rot_fig, master=rot_frame)
        self.rot_canvas_widget = self.rot_canvas.get_tk_widget()
        self.rot_canvas_widget.configure(background='#0a0a0a')
        self.rot_canvas_widget.pack(fill="both", expand=True)

        # Saved analyses sidebar
        sidebar = ctk.CTkFrame(self.results_frame, fg_color="#16213e", width=250)
        sidebar.grid(row=0, column=2, sticky="nsew", padx=5, pady=5)
        sidebar.grid_propagate(False)
        
        ctk.CTkLabel(sidebar, text="📋 Saved Analyses", font=("Arial", 12, "bold"), 
                     text_color="#5dade2").pack(pady=(8, 5), padx=6, anchor="w")
        
        self.saved_list_frame = ctk.CTkScrollableFrame(sidebar, fg_color="transparent")
        self.saved_list_frame.pack(fill="both", expand=True, padx=4, pady=3)
        
        # Summary panel
        self.summary_label = ctk.CTkLabel(sidebar, text="No analysis yet", 
                                           text_color="#888", wraplength=200, justify="left", font=("Arial", 9))
        self.summary_label.pack(pady=5, padx=6, anchor="w")

        ctk.CTkLabel(sidebar, text="🧩 Verification", font=("Arial", 11, "bold"),
                     text_color="#5dade2").pack(pady=(3, 3), padx=6, anchor="w")

        
        ctk.CTkButton(sidebar, text="🚀 3D Viewer (Plotly)", command=self._open_interactive_3d_plotly,
                      height=28, font=("Arial", 11),
                      fg_color="#27ae60", hover_color="#2ecc71", text_color="#fff").pack(fill="x", padx=6, pady=(0, 3))

        # M-κ Analysis Section
        ctk.CTkLabel(sidebar, text="📈 M-κ Analysis", font=("Arial", 11, "bold"),
                     text_color="#e74c3c").pack(pady=(5, 3), padx=6, anchor="w")
        
        ctk.CTkButton(sidebar, text="🔬 Compute M-κ", command=self._compute_mk_curves,
                      height=28, font=("Arial", 11),
                      fg_color="#e74c3c", hover_color="#c0392b", text_color="#fff").pack(fill="x", padx=6, pady=(0, 3))
        
        # Verification button
        ctk.CTkButton(sidebar, text="✅ Verify (3D vs Theory)", command=self._verify_mk_curves,
                      height=26, font=("Arial", 10),
                      fg_color="#9b59b6", hover_color="#8e44ad", text_color="#fff").pack(fill="x", padx=6, pady=(0, 3))
        
        # Verification results - compact
        self.mk_verify_frame = ctk.CTkFrame(sidebar, fg_color="transparent", height=60)
        self.mk_verify_frame.pack(fill="x", padx=6, pady=(0, 3))
        
        # Use grid for compact layout
        self.mk_verify_frame.grid_columnconfigure(0, weight=1)
        self.mk_verify_frame.grid_columnconfigure(1, weight=1)
        
        self.mk_verify_ei_label = ctk.CTkLabel(self.mk_verify_frame, text="EI: --", 
                                               text_color="#666", font=("Arial", 9))
        self.mk_verify_ei_label.grid(row=0, column=0, sticky="w", padx=2)
        
        self.mk_verify_my_label = ctk.CTkLabel(self.mk_verify_frame, text="My: --", 
                                               text_color="#666", font=("Arial", 9))
        self.mk_verify_my_label.grid(row=0, column=1, sticky="w", padx=2)
        
        self.mk_verify_mu_label = ctk.CTkLabel(self.mk_verify_frame, text="Mu: --", 
                                               text_color="#666", font=("Arial", 9))
        self.mk_verify_mu_label.grid(row=1, column=0, sticky="w", padx=2)
        
        self.mk_verify_grade_label = ctk.CTkLabel(self.mk_verify_frame, text="Grade: --", 
                                                  text_color="#666", font=("Arial", 9, "bold"))
        self.mk_verify_grade_label.grid(row=1, column=1, sticky="w", padx=2)
        
        self.mk_status_label = ctk.CTkLabel(sidebar, text="", 
                                            text_color="#666", wraplength=200, justify="left",
                                            font=("Arial", 9))
        self.mk_status_label.pack(pady=(0, 5), padx=6, anchor="w")


    def _build_scientific_results_view(self):
        """
        Scientific Results tab:
        - Browse DOE results folder (default: ./results_doe)
        - Select a sample that contains monitor_points.csv
        - Plot (Load-Deflection), (Moments at P0/P1/S), (Beta at P1R)
        - Show the table and export to CSV/XLSX
        """
        self.scientific_frame = ctk.CTkFrame(self.view, fg_color="#0a0a0a", corner_radius=0)
        parent = self.scientific_frame

        parent.grid_rowconfigure(1, weight=3)
        parent.grid_rowconfigure(2, weight=2)
        parent.grid_columnconfigure(0, weight=1)

        # ------------------------------
        # Controls (top bar)
        # ------------------------------
        ctrl = ctk.CTkFrame(parent)
        ctrl.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        ctrl.grid_columnconfigure(1, weight=1)
        ctrl.grid_columnconfigure(4, weight=1)

        self.sci_results_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "results_doe"))
        self.sci_sample_var = tk.StringVar(value="")

        ctk.CTkLabel(ctrl, text="Results folder:").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        self.sci_dir_entry = ctk.CTkEntry(ctrl, textvariable=self.sci_results_dir_var)
        self.sci_dir_entry.grid(row=0, column=1, padx=8, pady=8, sticky="ew")
        ctk.CTkButton(ctrl, text="Browse", width=90, command=self._sci_browse_results_dir).grid(
            row=0, column=2, padx=6, pady=8, sticky="w"
        )

        ctk.CTkLabel(ctrl, text="Sample:").grid(row=0, column=3, padx=(16, 6), pady=8, sticky="e")
        self.sci_sample_menu = ctk.CTkOptionMenu(ctrl, variable=self.sci_sample_var, values=["(none)"])
        self.sci_sample_menu.grid(row=0, column=4, padx=8, pady=8, sticky="ew")

        ctk.CTkButton(ctrl, text="Refresh", width=90, command=self._sci_refresh_samples).grid(
            row=0, column=5, padx=6, pady=8, sticky="w"
        )
        ctk.CTkButton(ctrl, text="Analyze & Plot", width=130, command=self._sci_load_selected).grid(
            row=0, column=6, padx=6, pady=8, sticky="w"
        )

        self.sci_export_btn = ctk.CTkButton(ctrl, text="Export (CSV/XLSX)", width=140, command=self._sci_export_current)
        self.sci_export_btn.grid(row=0, column=7, padx=(18, 6), pady=8, sticky="e")

        self.sci_batch_plot_btn = ctk.CTkButton(ctrl, text="Generate Plots (All)", width=160, command=self._sci_generate_all_plots)
        self.sci_batch_plot_btn.grid(row=0, column=8, padx=6, pady=8, sticky="e")

        # ------------------------------
        # Plot area (3 sub-tabs)
        # ------------------------------
        self.sci_plot_tabs = ctk.CTkTabview(parent)
        self.sci_plot_tabs.grid(row=1, column=0, padx=10, pady=(0, 8), sticky="nsew")

        tab_ld = self.sci_plot_tabs.add("Load–Deflection")
        tab_m  = self.sci_plot_tabs.add("Moments (P0/P1/S)")
        tab_b  = self.sci_plot_tabs.add("Beta (P1R)")

        # Matplotlib figures (one per tab to keep it clean)
        self.sci_fig_ld = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_ld = self.sci_fig_ld.add_subplot(111)
        self.sci_canvas_ld = FigureCanvasTkAgg(self.sci_fig_ld, master=tab_ld)
        self.sci_canvas_ld.get_tk_widget().pack(fill="both", expand=True)

        self.sci_fig_m = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_m = self.sci_fig_m.add_subplot(111)
        self.sci_canvas_m = FigureCanvasTkAgg(self.sci_fig_m, master=tab_m)
        self.sci_canvas_m.get_tk_widget().pack(fill="both", expand=True)

        self.sci_fig_b = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_b = self.sci_fig_b.add_subplot(111)
        self.sci_canvas_b = FigureCanvasTkAgg(self.sci_fig_b, master=tab_b)
        self.sci_canvas_b.get_tk_widget().pack(fill="both", expand=True)

        # ------------------------------
        # Table area (bottom)
        # ------------------------------
        table_wrap = ctk.CTkFrame(parent)
        table_wrap.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="nsew")
        table_wrap.grid_rowconfigure(0, weight=1)
        table_wrap.grid_columnconfigure(0, weight=1)

        self.sci_tree = ttk.Treeview(table_wrap, show="headings")
        self.sci_tree.grid(row=0, column=0, sticky="nsew")

        yscroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.sci_tree.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        self.sci_tree.configure(yscrollcommand=yscroll.set)

        xscroll = ttk.Scrollbar(table_wrap, orient="horizontal", command=self.sci_tree.xview)
        xscroll.grid(row=1, column=0, sticky="ew")
        self.sci_tree.configure(xscrollcommand=xscroll.set)

        # internal state
        self._sci_sample_to_csv = {}
        self._sci_current_df = None

        # initial scan
        self._sci_refresh_samples()

    def _sci_browse_results_dir(self):
        d = filedialog.askdirectory(title="Select results folder")
        if d:
            self.sci_results_dir_var.set(d)
            self._sci_refresh_samples()

    def _sci_refresh_samples(self):
        base_dir = self.sci_results_dir_var.get().strip()
        self._sci_sample_to_csv = {}

        if not base_dir or not os.path.isdir(base_dir):
            self.sci_sample_menu.configure(values=["(none)"])
            self.sci_sample_var.set("(none)")
            return

        csv_paths = glob.glob(os.path.join(base_dir, "**", "monitor_points.csv"), recursive=True)

        # build a stable, human-friendly sample id = relative path of its folder
        for p in csv_paths:
            sample_dir = os.path.dirname(p)
            rel = os.path.relpath(sample_dir, base_dir)
            self._sci_sample_to_csv[rel] = p

        samples = sorted(self._sci_sample_to_csv.keys())
        if not samples:
            self.sci_sample_menu.configure(values=["(none)"])
            self.sci_sample_var.set("(none)")
            return

        self.sci_sample_menu.configure(values=samples)
        if self.sci_sample_var.get() not in samples:
            self.sci_sample_var.set(samples[0])

    def _sci_load_selected(self):
        sample = self.sci_sample_var.get()
        csv_path = self._sci_sample_to_csv.get(sample)

        if not csv_path or not os.path.exists(csv_path):
            messagebox.showerror("Scientific Results", "monitor_points.csv not found for the selected sample.")
            return

        try:
            df = (pd.read_excel(csv_path, sheet_name='Samples') if csv_path.lower().endswith('.xlsx') else pd.read_csv(csv_path))
        except Exception as e:
            messagebox.showerror("Scientific Results", f"Failed to read CSV:\n{e}")
            return

        if df is None or df.empty:
            messagebox.showwarning("Scientific Results", "Selected Dataset is empty.")
            return

        self._sci_current_df = df
        self._sci_update_table(df)
        self._sci_update_plots(df, title=sample)

    def _sci_update_table(self, df: pd.DataFrame):
        # expected columns in v45:
        # step, P_kN, delta_mm, M_P0R_kNm, M_P1R_kNm, M_SR_kNm, Beta_P1R
        preferred = ["step", "P_kN", "delta_mm", "M_P0R_kNm", "M_P1R_kNm", "M_SR_kNm", "Beta_P1R"]
        cols = [c for c in preferred if c in df.columns] or list(df.columns)

        # clear existing
        for item in self.sci_tree.get_children():
            self.sci_tree.delete(item)

        self.sci_tree["columns"] = cols
        for c in cols:
            self.sci_tree.heading(c, text=c)
            self.sci_tree.column(c, width=110, anchor="center")

        # limit rows for UI responsiveness
        max_rows = 500
        for _, row in df.head(max_rows).iterrows():
            vals = []
            for c in cols:
                v = row[c]
                try:
                    v = float(v)
                    vals.append(round(v, 6))
                except Exception:
                    vals.append(str(v))
            self.sci_tree.insert("", "end", values=vals)

    def _sci_update_plots(self, df: pd.DataFrame, title: str = ""):
        # Load–Deflection
        self.sci_ax_ld.clear()
        if "delta_mm" in df.columns and "P_kN" in df.columns:
            self.sci_ax_ld.plot(df["delta_mm"], df["P_kN"])
            self.sci_ax_ld.set_xlabel("Deflection (mm)")
            self.sci_ax_ld.set_ylabel("Load (kN)")
            self.sci_ax_ld.set_title(f"Load vs Deflection — {title}")
            self.sci_ax_ld.grid(True, alpha=0.3)
        else:
            self.sci_ax_ld.text(0.5, 0.5, "Missing columns: delta_mm / P_kN", ha="center", va="center")

        self.sci_canvas_ld.draw()

        # Moments
        self.sci_ax_m.clear()
        if "P_kN" in df.columns:
            for col, lab in [("M_P0R_kNm", "P0 (Support)"), ("M_P1R_kNm", "P1R (End-Plate)"), ("M_SR_kNm", "SR (Midspan)")]:
                if col in df.columns:
                    self.sci_ax_m.plot(df["P_kN"], df[col], label=lab)
            self.sci_ax_m.set_xlabel("Load (kN)")
            self.sci_ax_m.set_ylabel("Moment (kN·m)")
            self.sci_ax_m.set_title(f"Moments at P0/P1/S — {title}")
            self.sci_ax_m.grid(True, alpha=0.3)
            self.sci_ax_m.legend(loc="best")
        else:
            self.sci_ax_m.text(0.5, 0.5, "Missing column: P_kN", ha="center", va="center")

        self.sci_canvas_m.draw()

        # Beta
        self.sci_ax_b.clear()
        if "P_kN" in df.columns and "Beta_P1R" in df.columns:
            self.sci_ax_b.plot(df["P_kN"], df["Beta_P1R"])
            self.sci_ax_b.axhline(1.0, linestyle=":", linewidth=1.0)
            self.sci_ax_b.set_xlabel("Load (kN)")
            self.sci_ax_b.set_ylabel("Beta = M_FE / M_elastic")
            self.sci_ax_b.set_title(f"Redistribution Factor β at P1R — {title}")
            self.sci_ax_b.set_ylim(0.0, max(1.5, float(df["Beta_P1R"].max()) * 1.05))
            self.sci_ax_b.grid(True, alpha=0.3)
        else:
            self.sci_ax_b.text(0.5, 0.5, "Missing columns: P_kN / Beta_P1R", ha="center", va="center")

        self.sci_canvas_b.draw()

    def _sci_export_current(self):
        if self._sci_current_df is None or self._sci_current_df.empty:
            messagebox.showinfo("Scientific Results", "Nothing to export. Load a sample first.")
            return

        path = filedialog.asksaveasfilename(
            title="Export table",
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")],
        )
        if not path:
            return

        try:
            if path.lower().endswith(".csv"):
                self._sci_current_df.to_csv(path, index=False)
            else:
                self._sci_current_df.to_excel(path, index=False)
            messagebox.showinfo("Scientific Results", f"Exported:\n{path}")
        except Exception as e:
            messagebox.showerror("Scientific Results", f"Export failed:\n{e}")

    def _sci_generate_all_plots(self):
        """
        Runs the plotting script (plot_results_batch.py) against the selected results directory.
        Saves 'analysis_plots.png' next to each monitor_points.csv.
        """
        base_dir = self.sci_results_dir_var.get().strip()
        if not base_dir or not os.path.isdir(base_dir):
            messagebox.showerror("Scientific Results", "Invalid results folder.")
            return

        def _worker():
            try:
                # Local import to keep GUI startup fast
                from doe_tools.plot_results_batch import plot_all_results
                n = plot_all_results(results_base_dir=base_dir, quiet=True)
                self.after(0, lambda: messagebox.showinfo("Scientific Results", f"Generated plots for {n} sample(s)."))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Scientific Results", f"Batch plotting failed:\n{e}"))
            finally:
                self.after(0, lambda: self.sci_batch_plot_btn.configure(state="normal"))

        self.sci_batch_plot_btn.configure(state="disabled")
        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_redraw(self, delay_ms=1200):
        """Schedule a redraw after delay. Waits for user to finish typing."""
        if self._redraw_job:
            try: self.after_cancel(self._redraw_job)
            except: pass
        self._redraw_job = self.after(delay_ms, self.draw_3d)

    # ========== REBAR LAYERS VISIBILITY ==========
    def _update_rebar_layer_visibility(self):
        """Show/hide layer 2 rows and layer gap based on selection."""
        try:
            hog_L = int(self.in_hog_layers.get())
        except:
            hog_L = 1
        try:
            sag_L = int(self.in_sag_layers.get())
        except:
            sag_L = 1

        # Hogging Layer 2
        if hog_L >= 2:
            if not self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack(fill="x", padx=5, pady=2, before=self.row_hog_comp)
        else:
            if self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack_forget()

        # Sagging Layer 2
        if sag_L >= 2:
            if not self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack(fill="x", padx=5, pady=2, before=self.row_sag_comp)
        else:
            if self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack_forget()

        # Show the "Layer gap" input only when at least one zone uses 2 layers.
        try:
            needs_gap = (hog_L >= 2) or (sag_L >= 2)
            if needs_gap:
                if not self.row_layer_gap.winfo_ismapped():
                    # Show at top of rebar section
                    self.row_layer_gap.pack(fill="x", padx=5, pady=2, before=self.in_hog_layers.master.master)
            else:
                if self.row_layer_gap.winfo_ismapped():
                    self.row_layer_gap.pack_forget()
        except Exception:
            pass

        self._schedule_redraw(500)

    # ========== FIGURE SYNC ==========
    def _sync_figsize_to_canvas(self):
        try:
            w = int(self.canvas_widget.winfo_width())
            h = int(self.canvas_widget.winfo_height())
            if w < 50 or h < 50:
                return
            try:
                dpi = float(self.canvas_widget.winfo_fpixels('1i'))
            except:
                dpi = float(self.fig.get_dpi())
            if dpi <= 0:
                dpi = 100.0
            try:
                self.fig.set_dpi(dpi)
            except:
                pass
            self.fig.set_size_inches(w / dpi, h / dpi, forward=True)
            fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
            self.fig.patch.set_facecolor(fig_bg)
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
            except:
                pass
        except:
            pass

    # ========== CANVAS EVENTS ==========
    def _on_canvas_resize(self, event):
        try:
            try:
                self.after_idle(self._sync_figsize_to_canvas)
            except:
                pass
            try:
                canvas_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
                self.canvas._tkcanvas.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
            except:
                pass
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor("C")
                except:
                    pass
            except:
                pass
            self.canvas.draw_idle()
        except:
            pass

    def _on_mouse_move(self, event):
        # Track last cursor position on the main axis for cursor-zoom anchoring
        if event.inaxes == self.ax:
            self._last_mouse_event = event
            # While user rotates/pans the 3D view, keep the orientation triad in sync.
            self._schedule_triad_update(35)

    def _schedule_triad_update(self, delay_ms=35):
        """Throttle triad redraw so it doesn't hurt interaction performance."""
        if self._triad_job:
            try:
                self.after_cancel(self._triad_job)
            except Exception:
                pass
        self._triad_job = self.after(delay_ms, self._update_triad_from_main)

    def _update_triad_from_main(self):
        try:
            elev = getattr(self.ax, 'elev', None)
            azim = getattr(self.ax, 'azim', None)
            if elev is None or azim is None:
                elev, azim = 18, -65
            self._draw_axes_triad(float(elev), float(azim))
            self.canvas.draw_idle()
        except Exception:
            pass

    def _draw_axes_triad(self, elev, azim):
        """Draw an orientation triad (X/Y/Z) as a small overlay in the corner."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        axT = self.ax_triad
        axT.clear()
        try:
            axT.set_navigate(False)
        except Exception:
            pass

        # Match main view orientation
        try:
            axT.view_init(elev=elev, azim=azim)
        except Exception:
            pass

        # Keep it clean/fast
        try:
            axT.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass
        axT.set_xlim(0, 1)
        axT.set_ylim(0, 1)
        axT.set_zlim(0, 1)
        try:
            axT.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        # Draw arrows
        L = 0.85
        try:
            if PLOT_SWAP_YZ:
                # DISPLAY mapping: plot(x,y,z) = (x, z, y)
                # So: engineering Y (vertical) is shown along plot +Z
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y (vertical)
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")  # Z (width)
            else:
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")
        except Exception:
            # Fallback: simple lines if quiver not available
            if PLOT_SWAP_YZ:
                axT.plot([0, L], [0, 0], [0, 0])  # X
                axT.plot([0, 0], [0, 0], [0, L])  # Y
                axT.plot([0, 0], [0, L], [0, 0])  # Z
            else:
                axT.plot([0, L], [0, 0], [0, 0])
                axT.plot([0, 0], [0, L], [0, 0])
                axT.plot([0, 0], [0, 0], [0, L])

        # Labels
        try:
            axT.text(L + 0.05, 0, 0, "X", color="white", fontsize=10, weight="bold")
            if PLOT_SWAP_YZ:
                axT.text(0, 0, L + 0.05, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, L + 0.05, 0, "Z", color="white", fontsize=10, weight="bold")
            else:
                axT.text(0, L + 0.05, 0, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, 0, L + 0.05, "Z", color="white", fontsize=10, weight="bold")
        except Exception:
            pass

        axT.set_axis_off()

    def _anchor_from_cursor(self, event):
        xlim, ylim, zlim = self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d()
        bbox = self.ax.get_window_extent()
        if bbox.width <= 1 or bbox.height <= 1:
            return (0.5*(xlim[0]+xlim[1]), 0.5*(ylim[0]+ylim[1]), 0.5*(zlim[0]+zlim[1]))
        fx = clamp((event.x - bbox.x0) / bbox.width, 0, 1)
        fy = clamp((event.y - bbox.y0) / bbox.height, 0, 1)
        return (xlim[0]+fx*(xlim[1]-xlim[0]), ylim[0]+(1-fy)*(ylim[1]-ylim[0]), 0.5*(zlim[0]+zlim[1]))

    def _zoom_about_point(self, factor, anchor):
        x0, x1 = self.ax.get_xlim3d()
        y0, y1 = self.ax.get_ylim3d()
        z0, z1 = self.ax.get_zlim3d()
        ax_, ay_, az_ = anchor
        self.ax.set_xlim(ax_+(x0-ax_)/factor, ax_+(x1-ax_)/factor)
        self.ax.set_ylim(ay_+(y0-ay_)/factor, ay_+(y1-ay_)/factor)
        self.ax.set_zlim(az_+(z0-az_)/factor, az_+(z1-az_)/factor)

    def _on_scroll_zoom_cursor(self, event):
        if event.inaxes != self.ax: return
        factor = 1.15 if event.button == "up" else 1/1.15
        self._zoom_about_point(factor, self._anchor_from_cursor(event))
        self.canvas.draw_idle()

    def _zoom_button(self, direction):
        factor = 1.2 if direction > 0 else 1/1.2
        if self._last_mouse_event:
            anchor = self._anchor_from_cursor(self._last_mouse_event)
        else:
            x0, x1 = self.ax.get_xlim3d()
            y0, y1 = self.ax.get_ylim3d()
            z0, z1 = self.ax.get_zlim3d()
            anchor = (0.5*(x0+x1), 0.5*(y0+y1), 0.5*(z0+z1))
        self._zoom_about_point(factor, anchor)
        self.canvas.draw_idle()

    def _fit_view(self):
        if self._base_limits:
            (x0,x1), (y0,y1), (z0,z1) = self._base_limits
            self.ax.set_xlim(x0, x1); self.ax.set_ylim(y0, y1); self.ax.set_zlim(z0, z1)
            self.canvas.draw_idle()

    def _reset_view(self):
        try: elev, azim = float(self.in_elev.get()), float(self.in_azim.get())
        except: elev, azim = 18, -65
        self.ax.view_init(elev=elev, azim=azim)
        self._fit_view()

    def _zoom_to_joint(self):
        """Zoom to the joint region to see bolts clearly"""
        try:
            # Get joint dimensions
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            P = self.PROTRUDE
            
            # Joint region limits (centered on joint)
            margin = 50
            x_min, x_max = -p_len/2 - margin, p_len/2 + margin
            y_min, y_max = -margin, H + top_t + P + margin
            z_min, z_max = -b/2 - side_t - P - margin, b/2 + side_t + P + margin
            
            # Make equal aspect ratio
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(z_min, z_max)
                self.ax.set_zlim(y_min, y_max)
            else:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(y_min, y_max)
                self.ax.set_zlim(z_min, z_max)
            
            # Set good viewing angle for joint
            self.ax.view_init(elev=25, azim=-50)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Zoom to joint error: {e}")

    def _quality_params(self):
        """Rendering detail controls.

        * Fast: lightweight primitives (lines instead of surfaces), fewer points.
        * Quality: smoother cylinders/bends and denser stirrup arcs.
        """
        q = (self.in_quality.get() or "").strip().lower()
        if q in ("quality", "high"):
            return dict(n_theta=8, n_arc=6, use_simple=False, stirrup_simple=False)

        # default = fast
        # In Abaqus-style view we still want cylinders to be real solids (not single lines),
        # otherwise bolts/anchors blend into the background and look "non-realistic".
        if ABAQUS_STYLE:
            return dict(n_theta=4, n_arc=3, use_simple=False, stirrup_simple=True)
        return dict(n_theta=4, n_arc=3, use_simple=True, stirrup_simple=True)

    def _update_axes_triad(self, elev=None, azim=None):
        """Draw a small XYZ axes triad in the corner of the 3D viewport."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        ax = self.ax_triad
        ax.clear()
        ax.set_axis_off()

        try:
            if elev is None:
                elev = getattr(self.ax, "elev", 20)
            if azim is None:
                azim = getattr(self.ax, "azim", -60)
            ax.view_init(elev=float(elev), azim=float(azim))
        except Exception:
            pass

        # Keep fixed limits so the triad doesn't auto-scale
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)

        # Draw arrows (quiver) + labels
        try:
            if PLOT_SWAP_YZ:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")  # Z
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0, 0.92, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0.92, 0, "Z", fontsize=10, color="#cce0ff")
            else:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0.92, 0, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0, 0.92, "Z", fontsize=10, color="#cce0ff")
        except Exception:
            # Fallback if quiver fails on some backends
            if PLOT_SWAP_YZ:
                ax.plot([0, 0.85], [0, 0], [0, 0])  # X
                ax.plot([0, 0], [0, 0], [0, 0.85])  # Y
                ax.plot([0, 0], [0, 0.85], [0, 0])  # Z
            else:
                ax.plot([0, 0.85], [0, 0], [0, 0])
                ax.plot([0, 0], [0, 0.85], [0, 0])
                ax.plot([0, 0], [0, 0], [0, 0.85])

    def _safe_float(self, s, default=0.0):
        """Safely convert string to float, return default on error"""
        try:
            return float(s.strip().replace(',', '.'))
        except (ValueError, AttributeError):
            return default
    
    def _normalize_and_validate_materials(self, mats: dict) -> tuple[dict, list[str], list[str]]:
        """Normalize material params to OpenSees conventions and validate common mistakes.

        Returns: (normalized_mats, warnings, errors)
        - Concrete02 expects compressive strengths/strains to be negative (fc, epsc0, fcu, epscu).
        - Ec/Es must be > 0 (otherwise singular stiffness at step 1).
        """
        warnings: list[str] = []
        errors: list[str] = []
        nm = dict(mats) if isinstance(mats, dict) else {}

        # ---- Concrete02 sign conventions ----
        for k in ("fc", "fcu"):
            if k in nm and nm[k] is not None:
                try:
                    v = float(nm[k])
                    if v > 0:
                        nm[k] = -abs(v)
                        warnings.append(f"Concrete02: converted {k} to negative (OpenSees convention).")
                except Exception:
                    pass
        for k in ("epsc0", "epscu"):
            if k in nm and nm[k] is not None:
                try:
                    v = float(nm[k])
                    if v > 0:
                        nm[k] = -abs(v)
                        warnings.append(f"Concrete02: converted {k} to negative (OpenSees convention).")
                except Exception:
                    pass

        # ---- Required stiffness ----
        try:
            if float(nm.get("Ec", 0.0)) <= 0:
                errors.append("Ec (Concrete modulus) must be > 0.")
        except Exception:
            errors.append("Ec (Concrete modulus) must be a valid number > 0.")

        for k in ("rebar_E", "plate_E", "bolt_E"):
            if k in nm:
                try:
                    if float(nm.get(k, 0.0)) <= 0:
                        errors.append(f"{k} (Steel modulus) must be > 0.")
                except Exception:
                    errors.append(f"{k} must be a valid number > 0.")

        # ---- Basic sanity for Steel02 ----
        for k in ("rebar_b", "plate_b", "bolt_b"):
            if k in nm:
                try:
                    b = float(nm[k])
                    if not (0.0 <= b <= 0.2):
                        warnings.append(f"{k}: unusual b={b} (typical 0.005–0.02).")
                except Exception:
                    pass

        # ---- Concrete strain sanity ----
        try:
            epsc0 = float(nm.get("epsc0", -0.002))
            epscu = float(nm.get("epscu", -0.006))
            if epsc0 >= 0 or epscu >= 0:
                errors.append("Concrete02 strains epsc0 and epscu must be negative.")
            if abs(epsc0) < 1e-6 or abs(epscu) < 1e-6:
                errors.append("Concrete02 strains epsc0/epscu cannot be zero.")
            if abs(epscu) <= abs(epsc0):
                warnings.append("Concrete02: epscu magnitude should be larger than epsc0 (post-peak).")
        except Exception:
            pass

        return nm, warnings, errors

    def _safe_int(self, s, default=0):
        """Safely convert string to int, return default on error"""
        try:
            return int(float(s.strip().replace(',', '.')))
        except (ValueError, AttributeError):
            return default

    # ==========================================================
    # Stability helpers (GUI actions)
    # ==========================================================

    def _browse_opensees(self):
        """Select OpenSees executable and populate the entry."""
        try:
            filetypes = [("OpenSees executable", "OpenSees.exe"), ("Windows executable", "*.exe"), ("All files", "*.*")]
            path = filedialog.askopenfilename(title="Select OpenSees executable", filetypes=filetypes)
            if not path:
                return
            if hasattr(self, "os_exe_entry"):
                self.os_exe_entry.delete(0, "end")
                self.os_exe_entry.insert(0, path)
        except Exception as e:
            try:
                messagebox.showerror("Browse OpenSees", f"Failed to pick OpenSees executable:\n{e}")
            except Exception:
                print("[ERROR] Browse OpenSees:", e)

    def _collect_params(self):
        """Collect current GUI inputs into a single params dict consumed by the 3D OpenSees pipeline.

        IMPORTANT:
        - Keep GUI field names as the single source of truth.
        - Map GUI inputs -> builder keys (opensees/tcl_builder_3d.py).
        """
        # ---- Beam / RC section ----
        beam = {
            "h": self._safe_float(self.in_H.get() if hasattr(self, "in_H") else "", 500.0),
            "b": self._safe_float(self.in_b.get() if hasattr(self, "in_b") else "", 250.0),
            "span": self._safe_float(self.in_span.get() if hasattr(self, "in_span") else "", 1500.0),
            "cover": self._safe_float(self.in_cover.get() if hasattr(self, "in_cover") else "", 35.0),
            "end_offset_mm": self._safe_float(self.os_endoff.get() if hasattr(self, "os_endoff") else "", 0.0),
        }

        # ---- Steel plate ----
        plate_length = self._safe_float(self.in_p_len.get() if hasattr(self, "in_p_len") else "", 800.0)
        t_top = self._safe_float(self.in_top_t.get() if hasattr(self, "in_top_t") else "", 12.0)
        t_side = self._safe_float(self.in_side_t.get() if hasattr(self, "in_side_t") else "", 10.0)
        t_bot = self._safe_float(self.in_bot_t.get() if hasattr(self, "in_bot_t") else "", t_top) if hasattr(self, "in_bot_t") else t_top
        plate = {
            "length": plate_length,
            "t_top": t_top,
            "t_side": t_side,
            "t_bot": t_bot,
        }

        # ---- Connection: web bolts + top anchors ----
        web_pattern = self._parse_int_list(self.in_pattern.get() if hasattr(self, "in_pattern") else "", default=[2, 2, 2, 2])
        web_pattern = [max(1, int(v)) for v in web_pattern] if web_pattern else [2, 2, 2, 2]
        top_pattern = self._parse_int_list(self.in_top_pattern.get() if hasattr(self, "in_top_pattern") else "", default=[2, 2, 2])
        top_pattern = [max(1, int(v)) for v in top_pattern] if top_pattern else [2, 2, 2]

        conn = {
            "web_bolts": {
                "pattern": web_pattern,
                "edge_x": self._safe_float(self.in_edge_x.get() if hasattr(self, "in_edge_x") else "", 50.0),
                "pitch_x": self._safe_float(self.in_pitch_x.get() if hasattr(self, "in_pitch_x") else "", 100.0),
                "gage_y": self._safe_float(self.in_gage_y.get() if hasattr(self, "in_gage_y") else "", 100.0),
                "bolt_d": self._safe_float(self.in_side_bolt_d.get() if hasattr(self, "in_side_bolt_d") else "", 20.0),
            },
            "top_anchors": {
                "pattern": top_pattern,
                "edge_x": self._safe_float(self.in_top_edge_x.get() if hasattr(self, "in_top_edge_x") else "", 75.0),
                "pitch_x": self._safe_float(self.in_top_pitch_x.get() if hasattr(self, "in_top_pitch_x") else "", 100.0),
                "gage_z": self._safe_float(self.in_top_gage_z.get() if hasattr(self, "in_top_gage_z") else "", 120.0),
                "anchor_d": self._safe_float(self.in_top_bolt_d.get() if hasattr(self, "in_top_bolt_d") else "", 16.0),
                "embed": self._safe_float(self.in_embed.get() if hasattr(self, "in_embed") else "", 70.0),
            },
        }

        # Optional AI-calibrated knobs (if present)
        if hasattr(self, "ai_bolt_k_var"):
            try:
                conn["bolt_stiffness_factor"] = float(self.ai_bolt_k_var.get())
            except Exception:
                pass
        if hasattr(self, "ai_anchor_shear_var"):
            try:
                conn.setdefault("top_anchors", {})["shear_factor"] = float(self.ai_anchor_shear_var.get())
            except Exception:
                pass

        # ---- Rebar layout (used by the 3D builder fiber section) ----
        def _layer_to_dict(dia_mm: float, n_bars: int):
            return {"n": int(max(0, n_bars)), "dia": float(max(0.0, dia_mm))}

        hog_layers_n = self._safe_int(self.in_hog_layers.get() if hasattr(self, "in_hog_layers") else "1", 1)
        sag_layers_n = self._safe_int(self.in_sag_layers.get() if hasattr(self, "in_sag_layers") else "1", 1)

        hog_top_layers = []
        hog_top_layers.append(_layer_to_dict(self._safe_float(self.in_hog_d1.get() if hasattr(self, "in_hog_d1") else "", 16.0),
                                             self._safe_int(self.in_hog_n1.get() if hasattr(self, "in_hog_n1") else "", 4)))
        if hog_layers_n >= 2:
            hog_top_layers.append(_layer_to_dict(self._safe_float(self.in_hog_d2.get() if hasattr(self, "in_hog_d2") else "", 16.0),
                                                 self._safe_int(self.in_hog_n2.get() if hasattr(self, "in_hog_n2") else "", 4)))
        hog_top_layers = [x for x in hog_top_layers if x["n"] > 0 and x["dia"] > 0]

        hog_bot_layers = []
        hog_comp_n = self._safe_int(self.in_hog_comp_n.get() if hasattr(self, "in_hog_comp_n") else "", 0)
        hog_comp_d = self._safe_float(self.in_hog_comp_d.get() if hasattr(self, "in_hog_comp_d") else "", 12.0)
        if hog_comp_n > 0 and hog_comp_d > 0:
            hog_bot_layers.append(_layer_to_dict(hog_comp_d, hog_comp_n))

        sag_bot_layers = []
        sag_bot_layers.append(_layer_to_dict(self._safe_float(self.in_sag_d1.get() if hasattr(self, "in_sag_d1") else "", 16.0),
                                             self._safe_int(self.in_sag_n1.get() if hasattr(self, "in_sag_n1") else "", 4)))
        if sag_layers_n >= 2:
            sag_bot_layers.append(_layer_to_dict(self._safe_float(self.in_sag_d2.get() if hasattr(self, "in_sag_d2") else "", 16.0),
                                                 self._safe_int(self.in_sag_n2.get() if hasattr(self, "in_sag_n2") else "", 4)))
        sag_bot_layers = [x for x in sag_bot_layers if x["n"] > 0 and x["dia"] > 0]

        sag_top_layers = []
        sag_comp_n = self._safe_int(self.in_sag_comp_n.get() if hasattr(self, "in_sag_comp_n") else "", 0)
        sag_comp_d = self._safe_float(self.in_sag_comp_d.get() if hasattr(self, "in_sag_comp_d") else "", 12.0)
        if sag_comp_n > 0 and sag_comp_d > 0:
            sag_top_layers.append(_layer_to_dict(sag_comp_d, sag_comp_n))

        rebar = {
            "layer_gap_mm": self._safe_float(self.in_layer_gap.get() if hasattr(self, "in_layer_gap") else "", 25.0),
            "hogging": {
                "top_layers": hog_top_layers,
                "bottom_layers": hog_bot_layers,
                "length_mm": self._safe_float(self.in_hog_length.get() if hasattr(self, "in_hog_length") else "", 800.0),
                "comp_len_mm": self._safe_float(self.in_hog_comp_len.get() if hasattr(self, "in_hog_comp_len") else "", 0.0),
            },
            "sagging": {
                "top_layers": sag_top_layers,
                "bottom_layers": sag_bot_layers,
                "length_mm": self._safe_float(self.in_sag_length.get() if hasattr(self, "in_sag_length") else "", 1200.0),
                "comp_len_mm": self._safe_float(self.in_sag_comp_len.get() if hasattr(self, "in_sag_comp_len") else "", 0.0),
            },
        }

        # ---- Materials ----
        mats = {
            "fc": self._safe_float(self.mat_fc.get() if hasattr(self, "mat_fc") else "", 35.0),
            "Ec": self._safe_float(self.mat_Ec.get() if hasattr(self, "mat_Ec") else "", 0.0),
            "epsc0": self._safe_float(self.mat_epsc0.get() if hasattr(self, "mat_epsc0") else "", 0.0),
            "fcu": self._safe_float(self.mat_fcu.get() if hasattr(self, "mat_fcu") else "", 0.0),
            "epscu": self._safe_float(self.mat_epscu.get() if hasattr(self, "mat_epscu") else "", 0.0),
            "lambda": self._safe_float(self.mat_lambda.get() if hasattr(self, "mat_lambda") else "", 0.10),
            "ft": self._safe_float(self.mat_ft.get() if hasattr(self, "mat_ft") else "", 0.0),
            "Ets": self._safe_float(self.mat_Ets.get() if hasattr(self, "mat_Ets") else "", 0.0),

            "fy_rebar": self._safe_float(self.mat_rebar_fy.get() if hasattr(self, "mat_rebar_fy") else "", 500.0),
            "rebar_E": self._safe_float(self.mat_rebar_E.get() if hasattr(self, "mat_rebar_E") else "", 0.0),
            "rebar_b": self._safe_float(self.mat_rebar_b.get() if hasattr(self, "mat_rebar_b") else "", 0.0),
            "rebar_R0": self._safe_float(self.mat_rebar_R0.get() if hasattr(self, "mat_rebar_R0") else "", 18.0),
            "rebar_cR1": self._safe_float(self.mat_rebar_cR1.get() if hasattr(self, "mat_rebar_cR1") else "", 0.925),
            "rebar_cR2": self._safe_float(self.mat_rebar_cR2.get() if hasattr(self, "mat_rebar_cR2") else "", 0.15),

            "fy_plate": self._safe_float(self.mat_plate_fy.get() if hasattr(self, "mat_plate_fy") else "", 355.0),
            "plate_E": self._safe_float(self.mat_plate_E.get() if hasattr(self, "mat_plate_E") else "", 0.0),
            "plate_b": self._safe_float(self.mat_plate_b.get() if hasattr(self, "mat_plate_b") else "", 0.0),
            "plate_R0": self._safe_float(self.mat_plate_R0.get() if hasattr(self, "mat_plate_R0") else "", 18.0),
            "plate_cR1": self._safe_float(self.mat_plate_cR1.get() if hasattr(self, "mat_plate_cR1") else "", 0.925),
            "plate_cR2": self._safe_float(self.mat_plate_cR2.get() if hasattr(self, "mat_plate_cR2") else "", 0.15),
            "plate_eps_u": self._safe_float(self.mat_plate_eps_u.get() if hasattr(self, "mat_plate_eps_u") else "", 0.15),

            "fy_bolt": self._safe_float(self.mat_bolt_fy.get() if hasattr(self, "mat_bolt_fy") else "", 640.0),
            "bolt_E": self._safe_float(self.mat_bolt_E.get() if hasattr(self, "mat_bolt_E") else "", 0.0),
            "bolt_b": self._safe_float(self.mat_bolt_b.get() if hasattr(self, "mat_bolt_b") else "", 0.0),
            "bolt_R0": self._safe_float(self.mat_bolt_R0.get() if hasattr(self, "mat_bolt_R0") else "", 18.0),
            "bolt_cR1": self._safe_float(self.mat_bolt_cR1.get() if hasattr(self, "mat_bolt_cR1") else "", 0.925),
            "bolt_cR2": self._safe_float(self.mat_bolt_cR2.get() if hasattr(self, "mat_bolt_cR2") else "", 0.15),
            "bolt_fu": self._safe_float(self.mat_bolt_fu.get() if hasattr(self, "mat_bolt_fu") else "", 0.0),
        }
        # Normalize/validate materials (OpenSees conventions). Hard errors will block the run.
        mats_norm, mats_warn, mats_err = self._normalize_and_validate_materials(mats)
        mats = mats_norm
        if mats_warn:
            # show once per collection (non-blocking)
            try:
                print("[Material warnings] " + " | ".join(mats_warn))
            except Exception:
                pass
        if mats_err:
            # mark for runner to block with a clear message
            mats["_validation_errors"] = mats_err


        # ---- Analysis controls ----
        # Prefer the central numeric policy function (used by the Analysis tab label)
        try:
            dU_inc_mm, max_steps, tol, max_iter = self._compute_os_num_settings()
        except Exception:
            dU_inc_mm, max_steps, tol, max_iter = 0.2, 500, 1.0e-4, 100

        analysis = {
            "P_ref": 100000.0,  # N (reference point load), consistent with builder
            "n_elem_per_span": self._safe_int(self.os_nelem.get() if hasattr(self, "os_nelem") else "", 16),
            "dU_mm": float(dU_inc_mm),
            "target_disp_mm": self._safe_float(self.os_dutarget.get() if hasattr(self, "os_dutarget") else "", 30.0),
            "max_steps": int(max_steps),
            "tolerance": float(tol),
            "max_iter": int(max_iter),
            "load_span": (self.os_loadspan_var.get() if hasattr(self, "os_loadspan_var") else "mid"),
            "control_node": (self.os_controlnode_var.get() if hasattr(self, "os_controlnode_var") else "mid"),
            "guided_loading": bool(self.var_guided_loading.get()) if hasattr(self, "var_guided_loading") else True,
            "viz_export": {
                "enabled": bool(self.var_viz_export.get()) if hasattr(self, "var_viz_export") else False,
                "dt": self._safe_float(self.in_viz_dt.get() if hasattr(self, "in_viz_dt") else "", 0.0),
            },
        }

        params = {
            "beam": beam,
            "plate": plate,
            "connection": conn,
            "rebar": rebar,
            "materials": mats,
            "analysis": analysis,
        }
        return params

    def _run_analysis(self):
        """Run a single OpenSees analysis using current GUI inputs."""
        try:
            params = self._collect_params()

            # Block run on material validation errors (prevents step-1 convergence due to zero stiffness / wrong signs)
            mats = (params.get("materials") or {})
            errs = mats.get("_validation_errors") if isinstance(mats, dict) else None
            if errs:
                msg = "Material inputs are not valid:\n\n- " + "\n- ".join(errs) + "\n\nFix Materials tab values then run again."
                messagebox.showerror("Invalid material inputs", msg)
                return
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else ""
            if not exe_path:
                raise ValueError("OpenSees executable path is empty. Please set it in the Analysis tab.")

            results_root = "results"
            res = run_opensees_case(params, exe_path=exe_path, results_root=results_root)
            # SANITIZE_RES_V4
            if not isinstance(res, dict) and isinstance(res, (tuple, list)) and len(res) > 0 and isinstance(res[0], dict):
                res = res[0]

            out_dir = res.get("run_dir", "")
            self.last_run_dir = out_dir

            # Store + plot + save
            self._store_and_plot_results(res)

            msg = f"✅ Analysis completed.\n\nOutput folder:\n{out_dir}" if out_dir else "✅ Analysis completed."
            try:
                messagebox.showinfo("Run Analysis", msg)
            except Exception:
                print(msg)

            try:
                self._switch_view("Results")
            except Exception:
                pass

        except Exception as e:
            try:
                messagebox.showerror("Run Analysis", f"❌ Analysis failed:\n{e}")
            except Exception:
                print("[ERROR] Analysis failed:", e)

    def _store_and_plot_results(self, res: dict):
        """Store analysis results and update plots.
        
        Args:
            res: Dictionary from run_opensees_case containing results
        """
        try:
            from pathlib import Path
            from opensees.post_3d import read_p_delta_3d_dict, read_monitor_points_3d
            
            run_dir = res.get("run_dir", "")
            if not run_dir:
                print("[WARN] No run_dir in results")
                return
            
            run_path = Path(run_dir)
            
            # Read P-δ data
            pdelta = read_p_delta_3d_dict(run_path)
            
            # Validate data quality
            warnings = []
            P_kN = pdelta.get("P_kN", [])
            delta_mm = pdelta.get("delta_mm", [])
            
            if len(P_kN) < 5:
                warnings.append(f"⚠️ Very few steps ({len(P_kN)})")
            
            if len(P_kN) > 0:
                P_max = max(abs(p) for p in P_kN)
                if P_max < 1e-3:
                    warnings.append("⚠️ Peak load ≈ 0 (possible failure)")
                
                # Check for NaN
                if any(np.isnan(p) for p in P_kN):
                    warnings.append("❌ NaN values detected in load")
                if any(np.isnan(d) for d in delta_mm):
                    warnings.append("❌ NaN values detected in displacement")
            
            if warnings:
                warn_msg = "\n".join(warnings)
                print(f"[DATA WARNINGS]\n{warn_msg}")
                try:
                    messagebox.showwarning("Data Quality Warning", warn_msg)
                except:
                    pass
            
            # Store current results
            self._current_results = {
                "run_dir": run_dir,
                "pdelta": pdelta,
                "params": res.get("params", {}),
                "warnings": warnings,
            }
            
            # Try to read monitor points
            try:
                monitor = read_monitor_points_3d(run_path)
                self._current_results["monitor"] = monitor
            except Exception as e:
                print(f"[WARN] Could not read monitor points: {e}")
            
            # Update plots
            self._plot_results()
            
            # Auto-save with timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"Analysis_{timestamp}"
            self._saved_analyses[name] = self._current_results.copy()
            self._update_saved_list()
            
        except Exception as e:
            print(f"[ERROR] Failed to store/plot results: {e}")
            import traceback
            traceback.print_exc()

    def _plot_results(self):
        """Update all result plots with current data."""
        try:
            if not hasattr(self, '_current_results') or not self._current_results:
                return
            
            pdelta = self._current_results.get("pdelta", {})
            P_kN = pdelta.get("P_kN", [])
            delta_mm = pdelta.get("delta_mm", [])
            
            if not P_kN or not delta_mm:
                return
            
            # Clear and setup axes
            self.ax_pd.clear()
            self.ax_pd.set_facecolor('#0a0a0a')
            self.ax_pd.tick_params(colors='#888')
            self.ax_pd.grid(True, alpha=0.2, color='#444')
            self.ax_pd.set_title("P-δ Curve (Total Load)", color='#00d4ff', fontsize=11)
            self.ax_pd.set_xlabel("δ (mm)", color='#888')
            self.ax_pd.set_ylabel("Total Load P_total (kN)", color='#888')
            
            # Plot P-δ curve
            self.ax_pd.plot(delta_mm, P_kN, 'c-', linewidth=2, label='P-δ')
            
            # Mark peak
            if len(P_kN) > 0:
                imax = int(np.argmax(np.abs(P_kN)))
                self.ax_pd.plot(delta_mm[imax], P_kN[imax], 'ro', markersize=8)
                self.ax_pd.annotate(f'P_max={P_kN[imax]:.1f} kN', 
                                   xy=(delta_mm[imax], P_kN[imax]),
                                   xytext=(5, 5), textcoords='offset points',
                                   color='#ff6b6b', fontsize=9)
            
            self.ax_pd.legend(loc='lower right', facecolor='#1a1a1a', 
                             labelcolor='#888', edgecolor='#444')
            
            # Update reactions plot if available
            self.ax_moment.clear()
            self.ax_moment.set_facecolor('#0a0a0a')
            self.ax_moment.tick_params(colors='#888')
            self.ax_moment.grid(True, alpha=0.2, color='#444')
            self.ax_moment.set_title("Support Reactions vs Deflection", color='#00d4ff', fontsize=11)
            self.ax_moment.set_xlabel("Deflection δ (mm)", color='#888')
            self.ax_moment.set_ylabel("Reaction R (kN)", color='#888')
            
            R_L = pdelta.get("R_Ly_kN", [])
            R_M = pdelta.get("R_My_kN", [])
            R_R = pdelta.get("R_Ry_kN", [])
            
            if R_L:
                self.ax_moment.plot(delta_mm, R_L, 'g-', linewidth=1.5, label='R_Left')
            if R_M:
                self.ax_moment.plot(delta_mm, R_M, 'r-', linewidth=1.5, label='R_Mid')
            if R_R:
                self.ax_moment.plot(delta_mm, R_R, 'b-', linewidth=1.5, label='R_Right')
            
            if R_L or R_M or R_R:
                self.ax_moment.legend(loc='best', facecolor='#1a1a1a', 
                                     labelcolor='#888', edgecolor='#444')
            
            # Update energy plot
            self.ax_energy.clear()
            self.ax_energy.set_facecolor('#0a0a0a')
            self.ax_energy.tick_params(colors='#888')
            self.ax_energy.grid(True, alpha=0.2, color='#444')
            self.ax_energy.set_title("Middle Support Reaction vs Total Load", color='#00d4ff', fontsize=11)
            self.ax_energy.set_xlabel("Total Load P_total (kN)", color='#888')
            self.ax_energy.set_ylabel("Middle Reaction R_mid (kN)", color='#888')
            
            if R_M and P_kN:
                self.ax_energy.plot(P_kN, R_M, 'm-', linewidth=2)
            
            # Refresh canvas
            
            # ---- Curvature κ vs P (all positive) ----
            try:
                if hasattr(self, "ax_kappa"):
                    self.ax_kappa.clear()
                    self.ax_kappa.set_facecolor('#0a0a0a')
                    self.ax_kappa.tick_params(colors='#888')
                    self.ax_kappa.grid(True, alpha=0.2, color='#444')
                    self.ax_kappa.set_title("Curvature at Critical Points (κ vs P)", color='#00d4ff', fontsize=11)
                    self.ax_kappa.set_xlabel("Total Load P_total (kN)", color='#888')
                    self.ax_kappa.set_ylabel("κ (1/mm)  (absolute, +)", color='#888')

                    monitor = self._current_results.get("monitor", {}) if hasattr(self, "_current_results") else {}
                    if isinstance(monitor, dict):
                        k_p0 = monitor.get("Kappa_P0R_1_per_mm", [])
                        k_sr = monitor.get("Kappa_SR_1_per_mm", [])
                        k_p1 = monitor.get("Kappa_P1R_1_per_mm", [])
                        if k_p0:
                            self.ax_kappa.plot(P_kN[:len(k_p0)], k_p0, linewidth=2, label="P0R (Joint Face)")
                        if k_sr:
                            self.ax_kappa.plot(P_kN[:len(k_sr)], k_sr, linewidth=2, label="SR (Midspan/Load)")
                        if k_p1:
                            self.ax_kappa.plot(P_kN[:len(k_p1)], k_p1, linewidth=2, label="P1R (Plate End in Concrete)")
                        if k_p0 or k_sr or k_p1:
                            self.ax_kappa.legend(loc="best", facecolor="#1a1a1a", labelcolor="#888", edgecolor="#444")
                    if hasattr(self, "kappa_canvas"):
                        self.kappa_canvas.draw_idle()
            except Exception as _e:
                print(f"[WARN] κ plot failed: {_e}")

            # ---- Rotations Rz vs P ----
            try:
                if hasattr(self, "ax_rot"):
                    self.ax_rot.clear()
                    self.ax_rot.set_facecolor('#0a0a0a')
                    self.ax_rot.tick_params(colors='#888')
                    self.ax_rot.grid(True, alpha=0.2, color='#444')
                    self.ax_rot.set_title("Rotations at Critical Points (Rz vs P)", color='#00d4ff', fontsize=11)
                    self.ax_rot.set_xlabel("Total Load P_total (kN)", color='#888')
                    self.ax_rot.set_ylabel("Rotation Rz (rad)", color='#888')

                    monitor = self._current_results.get("monitor", {}) if hasattr(self, "_current_results") else {}
                    if isinstance(monitor, dict):
                        r_ms = monitor.get("Rot_nMS_Rz_rad", [])
                        r_mid = monitor.get("Rot_midspan_Rz_rad", [])
                        r_p1 = monitor.get("Rot_P1R_conc_Rz_rad", [])
                        if r_ms:
                            self.ax_rot.plot(P_kN[:len(r_ms)], r_ms, linewidth=2, label="nMS (Middle Support)")
                        if r_mid:
                            self.ax_rot.plot(P_kN[:len(r_mid)], r_mid, linewidth=2, label="Midspan/Load")
                        if r_p1:
                            self.ax_rot.plot(P_kN[:len(r_p1)], r_p1, linewidth=2, label="Concrete under Plate End (P1R)")
                        if r_ms or r_mid or r_p1:
                            self.ax_rot.legend(loc="best", facecolor="#1a1a1a", labelcolor="#888", edgecolor="#444")
                    if hasattr(self, "rot_canvas"):
                        self.rot_canvas.draw_idle()
            except Exception as _e:
                print(f"[WARN] Rotation plot failed: {_e}")

            self.results_canvas.draw_idle()
            
            # Update summary with equilibrium check
            if len(P_kN) > 0:
                P_max = max(np.abs(P_kN))
                delta_at_max = delta_mm[int(np.argmax(np.abs(P_kN)))]
                
                # Equilibrium check at peak load
                equil_err = "N/A"
                if R_L and R_M and R_R and len(R_L) > 0:
                    imax = int(np.argmax(np.abs(P_kN)))
                    sum_R = abs(R_L[imax]) + abs(R_M[imax]) + abs(R_R[imax])
                    P_at_max = abs(P_kN[imax])
                    if P_at_max > 1e-6:
                        err_pct = abs(sum_R - P_at_max) / P_at_max * 100
                        if err_pct < 1.0:
                            equil_err = f"✅ {err_pct:.2f}%"
                        elif err_pct < 5.0:
                            equil_err = f"⚠️ {err_pct:.2f}%"
                        else:
                            equil_err = f"❌ {err_pct:.1f}%"
                
                summary = f"P_max = {P_max:.1f} kN\nδ @ P_max = {delta_at_max:.2f} mm\nSteps = {len(P_kN)}\nEquil. err: {equil_err}"
                self.summary_label.configure(text=summary)
            
        except Exception as e:
            print(f"[ERROR] Failed to update plots: {e}")
            import traceback
            traceback.print_exc()

    def _update_saved_list(self):
        """Update the saved analyses list in sidebar."""
        try:
            # Clear existing
            for widget in self.saved_list_frame.winfo_children():
                widget.destroy()
            
            # Add entries
            for name in sorted(self._saved_analyses.keys(), reverse=True):
                btn = ctk.CTkButton(
                    self.saved_list_frame, 
                    text=name, 
                    height=28,
                    font=("Arial", 10),
                    fg_color="#1e3a5f",
                    hover_color="#2a5298",
                    command=lambda n=name: self._load_saved_analysis(n)
                )
                btn.pack(fill="x", pady=2, padx=2)
        except Exception as e:
            print(f"[WARN] Could not update saved list: {e}")

    def _load_saved_analysis(self, name: str):
        """Load a previously saved analysis."""
        try:
            if name in self._saved_analyses:
                self._current_results = self._saved_analyses[name].copy()
                self._plot_results()
        except Exception as e:
            print(f"[ERROR] Failed to load analysis {name}: {e}")

    def _compute_mk_curves(self):
        """Compute M-κ curves for Hogging (composite) and Sagging (RC) sections."""
        try:
            # Get OpenSees executable path
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else ""
            if not exe_path:
                messagebox.showerror("M-κ Analysis", "Please set OpenSees executable path in the Analysis tab.")
                return
            
            from pathlib import Path
            if not Path(exe_path).exists():
                messagebox.showerror("M-κ Analysis", f"OpenSees executable not found:\n{exe_path}")
                return
            
            # Update status
            self.mk_status_label.configure(text="M-κ: Computing...")
            self.update_idletasks()
            
            # Collect parameters from GUI
            params = self._collect_params()
            
            # Extract section parameters
            composite_params = extract_composite_params_from_gui(params)
            rc_params = extract_rc_params_from_gui(params)
            
            # Create working directory
            import tempfile
            work_dir = Path(tempfile.mkdtemp(prefix="mk_analysis_"))
            
            # Run both analyses
            results = compute_both_mk(composite_params, rc_params, exe_path, work_dir)
            
            # Store results
            self._mk_results = results
            
            # Update plots
            self._update_mk_plots()
            
            # Update status with results
            hog_ok = results["hogging"]["success"]
            sag_ok = results["sagging"]["success"]
            
            status_parts = []
            if hog_ok:
                M_hog = results["hogging"]["M_max_kNm"]
                status_parts.append(f"Hog: M_max={M_hog:.1f} kN·m")
            else:
                status_parts.append(f"Hog: Failed ({results['hogging'].get('error', 'unknown')})")
            
            if sag_ok:
                M_sag = results["sagging"]["M_max_kNm"]
                status_parts.append(f"Sag: M_max={M_sag:.1f} kN·m")
            else:
                status_parts.append(f"Sag: Failed ({results['sagging'].get('error', 'unknown')})")
            
            self.mk_status_label.configure(text="M-κ: " + " | ".join(status_parts))
            
            if hog_ok or sag_ok:
                messagebox.showinfo("M-κ Analysis", 
                    f"M-κ Analysis completed!\n\n"
                    f"Hogging (Composite):\n"
                    f"  M_max = {results['hogging']['M_max_kNm']:.2f} kN·m\n"
                    f"  κ @ M_max = {results['hogging']['kappa_at_Mmax']:.2e} 1/mm\n\n"
                    f"Sagging (RC):\n"
                    f"  M_max = {results['sagging']['M_max_kNm']:.2f} kN·m\n"
                    f"  κ @ M_max = {results['sagging']['kappa_at_Mmax']:.2e} 1/mm\n\n"
                    f"Work folder: {work_dir}")
            else:
                messagebox.showwarning("M-κ Analysis", 
                    f"M-κ Analysis had issues:\n\n"
                    f"Hogging: {results['hogging'].get('error', 'OK')}\n"
                    f"Sagging: {results['sagging'].get('error', 'OK')}")
            
        except Exception as e:
            self.mk_status_label.configure(text=f"M-κ: Error - {str(e)[:50]}")
            messagebox.showerror("M-κ Analysis", f"M-κ Analysis failed:\n{e}")
            import traceback
            traceback.print_exc()

    def _update_mk_plots(self):
        """Update M-κ plots with Section Tool results AND 3D analysis results for comparison."""
        try:
            # Clear previous plots
            self.ax_mk_hog.clear()
            self.ax_mk_sag.clear()
            
            # Setup axes
            for ax in [self.ax_mk_hog, self.ax_mk_sag]:
                ax.set_facecolor('#0a0a0a')
                ax.tick_params(colors='#888')
                ax.grid(True, alpha=0.2, color='#444')
                ax.spines['bottom'].set_color('#444')
                ax.spines['top'].set_color('#444')
                ax.spines['left'].set_color('#444')
                ax.spines['right'].set_color('#444')
            
            self.ax_mk_hog.set_title("M-κ Hogging (Composite)", color='#ff6b6b', fontsize=11)
            self.ax_mk_hog.set_xlabel("κ (1/mm)", color='#888')
            self.ax_mk_hog.set_ylabel("M (kN·m)", color='#888')
            
            self.ax_mk_sag.set_title("M-κ Sagging (RC)", color='#4ecdc4', fontsize=11)
            self.ax_mk_sag.set_xlabel("κ (1/mm)", color='#888')
            self.ax_mk_sag.set_ylabel("M (kN·m)", color='#888')
            
            # ========== SECTION TOOL RESULTS (Theoretical - Red/Cyan solid) ==========
            # Plot Hogging curve from Section Tool
            if self._mk_results and self._mk_results.get("hogging"):
                hog = self._mk_results["hogging"]
                if hog.get("success") and len(hog.get("kappa", [])) > 0:
                    kappa = hog["kappa"]
                    moment = hog["moment"] / 1e6  # Convert N·mm to kN·m
                    self.ax_mk_hog.plot(kappa, moment, 'r-', linewidth=2.5, 
                                       label='Section Tool (نظري)')
                    
                    # Mark peak
                    imax = int(np.argmax(moment))
                    self.ax_mk_hog.plot(kappa[imax], moment[imax], 'ro', markersize=10)
                    self.ax_mk_hog.annotate(f'M_sec={moment[imax]:.1f}', 
                                           xy=(kappa[imax], moment[imax]),
                                           xytext=(5, 10), textcoords='offset points',
                                           color='#ff6b6b', fontsize=9)
            
            # Plot Sagging curve from Section Tool
            if self._mk_results and self._mk_results.get("sagging"):
                sag = self._mk_results["sagging"]
                if sag.get("success") and len(sag.get("kappa", [])) > 0:
                    kappa = sag["kappa"]
                    moment = sag["moment"] / 1e6  # Convert N·mm to kN·m
                    self.ax_mk_sag.plot(kappa, moment, 'c-', linewidth=2.5, 
                                       label='Section Tool (نظري)')
                    
                    imax = int(np.argmax(moment))
                    self.ax_mk_sag.plot(kappa[imax], moment[imax], 'co', markersize=10)
                    self.ax_mk_sag.annotate(f'M_sec={moment[imax]:.1f}', 
                                           xy=(kappa[imax], moment[imax]),
                                           xytext=(5, 10), textcoords='offset points',
                                           color='#4ecdc4', fontsize=9)
            
            # ========== 3D ANALYSIS RESULTS (Actual - Yellow dashed) ==========
            # Try to load 3D M-κ results if available
            run_dir = getattr(self, 'last_run_dir', None)
            if run_dir:
                try:
                    from pathlib import Path
                    from opensees.post_3d import read_mphi_3d
                    
                    mphi_3d = read_mphi_3d(Path(run_dir), make_positive=True)
                    
                    # Plot 3D Hogging
                    hog_3d = mphi_3d.get("hogging", {})
                    phi_3d = hog_3d.get("phi_1_per_mm", [])
                    M_3d = hog_3d.get("M_kNm", [])
                    
                    if len(phi_3d) > 5 and len(M_3d) > 5:
                        self.ax_mk_hog.plot(phi_3d, M_3d, 'y--', linewidth=2, 
                                           label='3D Analysis (فعلي)', alpha=0.9)
                        
                        # Mark 3D peak
                        imax_3d = int(np.argmax(M_3d))
                        self.ax_mk_hog.plot(phi_3d[imax_3d], M_3d[imax_3d], 'y^', 
                                           markersize=10)
                        self.ax_mk_hog.annotate(f'M_3D={M_3d[imax_3d]:.1f}', 
                                               xy=(phi_3d[imax_3d], M_3d[imax_3d]),
                                               xytext=(5, -15), textcoords='offset points',
                                               color='#ffd700', fontsize=9)
                    
                    # Plot 3D Sagging
                    sag_3d = mphi_3d.get("sagging", {})
                    phi_3d_s = sag_3d.get("phi_1_per_mm", [])
                    M_3d_s = sag_3d.get("M_kNm", [])
                    
                    if len(phi_3d_s) > 5 and len(M_3d_s) > 5:
                        self.ax_mk_sag.plot(phi_3d_s, M_3d_s, 'y--', linewidth=2, 
                                           label='3D Analysis (فعلي)', alpha=0.9)
                        
                        imax_3d_s = int(np.argmax(M_3d_s))
                        self.ax_mk_sag.plot(phi_3d_s[imax_3d_s], M_3d_s[imax_3d_s], 'y^', 
                                           markersize=10)
                        self.ax_mk_sag.annotate(f'M_3D={M_3d_s[imax_3d_s]:.1f}', 
                                               xy=(phi_3d_s[imax_3d_s], M_3d_s[imax_3d_s]),
                                               xytext=(5, -15), textcoords='offset points',
                                               color='#ffd700', fontsize=9)
                    
                except Exception as e:
                    print(f"[INFO] Could not load 3D M-κ data: {e}")
            
            # Add legends
            self.ax_mk_hog.legend(loc='lower right', facecolor='#1a1a1a', 
                                 labelcolor='#888', edgecolor='#444', fontsize=8)
            self.ax_mk_sag.legend(loc='lower right', facecolor='#1a1a1a',
                                 labelcolor='#888', edgecolor='#444', fontsize=8)
            
            # Refresh canvas
            self.mk_canvas.draw_idle()
            
        except Exception as e:
            print(f"[ERROR] Failed to update M-κ plots: {e}")
            import traceback
            traceback.print_exc()

    def _verify_mk_curves(self):
        """Verify M-κ curves: compare Section Tool (theoretical) with 3D Analysis (actual)."""
        try:
            from pathlib import Path
            
            # Check if we have Section Tool results
            if not hasattr(self, '_mk_results') or not self._mk_results:
                messagebox.showwarning("M-κ Verification", 
                    "⚠️ يجب أولاً حساب منحنيات Section Tool\n\n"
                    "اضغط على 'Compute M-κ Curves' أولاً")
                return
            
            # Check if we have 3D run results
            run_dir = getattr(self, 'last_run_dir', None)
            if not run_dir:
                messagebox.showwarning("M-κ Verification", 
                    "⚠️ يجب أولاً تشغيل تحليل 3D\n\n"
                    "اضغط على 'Run Analysis' أولاً")
                return
            
            # Load 3D M-κ data
            from opensees.post_3d import read_mphi_3d
            mphi_3d = read_mphi_3d(Path(run_dir), make_positive=True)
            
            results_text = []
            results_text.append("=" * 50)
            results_text.append("تقرير التحقق من M-κ")
            results_text.append("=" * 50)
            
            # ========== HOGGING VERIFICATION ==========
            hog_grade = "--"
            hog_ei_match = 0
            hog_my_match = 0
            hog_mu_match = 0
            
            hog_sec = self._mk_results.get("hogging", {})
            hog_3d = mphi_3d.get("hogging", {})
            
            if hog_sec.get("success") and len(hog_3d.get("M_kNm", [])) > 5:
                k_sec = hog_sec["kappa"]
                M_sec = hog_sec["moment"] / 1e6  # to kN·m
                k_3d = hog_3d.get("phi_1_per_mm", [])
                M_3d = hog_3d.get("M_kNm", [])
                
                # Calculate EI (elastic stiffness) from initial slope
                def calc_EI(k, M, n_pts=10):
                    n = min(n_pts, len(k))
                    if n < 2:
                        return 0
                    k_arr = np.array([abs(k[i]) for i in range(n) if abs(k[i]) > 1e-12])
                    M_arr = np.array([abs(M[i]) for i in range(len(k_arr))])
                    if len(k_arr) < 2:
                        return 0
                    try:
                        slope, _ = np.polyfit(k_arr, M_arr, 1)
                        return slope
                    except:
                        return 0
                
                EI_sec = calc_EI(k_sec, M_sec)
                EI_3d = calc_EI(k_3d, M_3d)
                
                # Calculate Mu (ultimate moment)
                Mu_sec = max(abs(m) for m in M_sec) if len(M_sec) > 0 else 0
                Mu_3d = max(abs(m) for m in M_3d) if len(M_3d) > 0 else 0
                
                # Calculate My (yield moment - at 70% stiffness drop)
                def calc_My(k, M, EI):
                    if EI <= 0 or len(k) < 5:
                        return max(abs(m) for m in M) if M else 0
                    for i in range(2, len(k)-1):
                        if abs(k[i] - k[i-1]) < 1e-15:
                            continue
                        k_local = (abs(M[i]) - abs(M[i-1])) / (abs(k[i]) - abs(k[i-1]))
                        if k_local <= 0.7 * EI:
                            return abs(M[i])
                    return max(abs(m) for m in M) if M else 0
                
                My_sec = calc_My(k_sec, M_sec, EI_sec)
                My_3d = calc_My(k_3d, M_3d, EI_3d)
                
                # Calculate match percentages
                if EI_sec > 0:
                    hog_ei_match = 100 * (1 - abs(EI_3d - EI_sec) / EI_sec)
                    hog_ei_match = max(0, min(100, hog_ei_match))
                
                if My_sec > 0:
                    hog_my_match = 100 * (1 - abs(My_3d - My_sec) / My_sec)
                    hog_my_match = max(0, min(100, hog_my_match))
                
                if Mu_sec > 0:
                    hog_mu_match = 100 * (1 - abs(Mu_3d - Mu_sec) / Mu_sec)
                    hog_mu_match = max(0, min(100, hog_mu_match))
                
                # Grade
                avg_match = (hog_ei_match + hog_my_match + hog_mu_match) / 3
                if avg_match >= 90:
                    hog_grade = "EXCELLENT ✓✓"
                elif avg_match >= 80:
                    hog_grade = "GOOD ✓"
                elif avg_match >= 70:
                    hog_grade = "ACCEPTABLE ~"
                elif avg_match >= 50:
                    hog_grade = "WARNING ⚠"
                else:
                    hog_grade = "FAIL ✗"
                
                results_text.append("")
                results_text.append("【 HOGGING 】")
                results_text.append(f"  EI:  Section={EI_sec:.1f}  |  3D={EI_3d:.1f}  |  Match={hog_ei_match:.0f}%")
                results_text.append(f"  My:  Section={My_sec:.1f}  |  3D={My_3d:.1f}  |  Match={hog_my_match:.0f}%")
                results_text.append(f"  Mu:  Section={Mu_sec:.1f}  |  3D={Mu_3d:.1f}  |  Match={hog_mu_match:.0f}%")
                results_text.append(f"  Grade: {hog_grade}")
            else:
                results_text.append("")
                results_text.append("【 HOGGING 】 - No data available")
            
            # ========== SAGGING VERIFICATION ==========
            sag_grade = "--"
            sag_ei_match = 0
            sag_my_match = 0
            sag_mu_match = 0
            
            sag_sec = self._mk_results.get("sagging", {})
            sag_3d = mphi_3d.get("sagging", {})
            
            if sag_sec.get("success") and len(sag_3d.get("M_kNm", [])) > 5:
                k_sec = sag_sec["kappa"]
                M_sec = sag_sec["moment"] / 1e6
                k_3d = sag_3d.get("phi_1_per_mm", [])
                M_3d = sag_3d.get("M_kNm", [])
                
                EI_sec = calc_EI(k_sec, M_sec)
                EI_3d = calc_EI(k_3d, M_3d)
                
                Mu_sec = max(abs(m) for m in M_sec) if len(M_sec) > 0 else 0
                Mu_3d = max(abs(m) for m in M_3d) if len(M_3d) > 0 else 0
                
                My_sec = calc_My(k_sec, M_sec, EI_sec)
                My_3d = calc_My(k_3d, M_3d, EI_3d)
                
                if EI_sec > 0:
                    sag_ei_match = 100 * (1 - abs(EI_3d - EI_sec) / EI_sec)
                    sag_ei_match = max(0, min(100, sag_ei_match))
                
                if My_sec > 0:
                    sag_my_match = 100 * (1 - abs(My_3d - My_sec) / My_sec)
                    sag_my_match = max(0, min(100, sag_my_match))
                
                if Mu_sec > 0:
                    sag_mu_match = 100 * (1 - abs(Mu_3d - Mu_sec) / Mu_sec)
                    sag_mu_match = max(0, min(100, sag_mu_match))
                
                avg_match = (sag_ei_match + sag_my_match + sag_mu_match) / 3
                if avg_match >= 90:
                    sag_grade = "EXCELLENT ✓✓"
                elif avg_match >= 80:
                    sag_grade = "GOOD ✓"
                elif avg_match >= 70:
                    sag_grade = "ACCEPTABLE ~"
                elif avg_match >= 50:
                    sag_grade = "WARNING ⚠"
                else:
                    sag_grade = "FAIL ✗"
                
                results_text.append("")
                results_text.append("【 SAGGING 】")
                results_text.append(f"  EI:  Section={EI_sec:.1f}  |  3D={EI_3d:.1f}  |  Match={sag_ei_match:.0f}%")
                results_text.append(f"  My:  Section={My_sec:.1f}  |  3D={My_3d:.1f}  |  Match={sag_my_match:.0f}%")
                results_text.append(f"  Mu:  Section={Mu_sec:.1f}  |  3D={Mu_3d:.1f}  |  Match={sag_mu_match:.0f}%")
                results_text.append(f"  Grade: {sag_grade}")
            else:
                results_text.append("")
                results_text.append("【 SAGGING 】 - No data available")
            
            results_text.append("")
            results_text.append("=" * 50)
            
            # Update sidebar labels with average of both sections
            avg_ei = (hog_ei_match + sag_ei_match) / 2 if (hog_ei_match > 0 or sag_ei_match > 0) else 0
            avg_my = (hog_my_match + sag_my_match) / 2 if (hog_my_match > 0 or sag_my_match > 0) else 0
            avg_mu = (hog_mu_match + sag_mu_match) / 2 if (hog_mu_match > 0 or sag_mu_match > 0) else 0
            
            # Color based on match percentage
            def get_color(pct):
                if pct >= 85:
                    return "#00ff00"  # Green
                elif pct >= 70:
                    return "#ffd700"  # Yellow
                elif pct >= 50:
                    return "#ff8c00"  # Orange
                else:
                    return "#ff4444"  # Red
            
            self.mk_verify_ei_label.configure(text=f"EI: {avg_ei:.0f}%", text_color=get_color(avg_ei))
            self.mk_verify_my_label.configure(text=f"My: {avg_my:.0f}%", text_color=get_color(avg_my))
            self.mk_verify_mu_label.configure(text=f"Mu: {avg_mu:.0f}%", text_color=get_color(avg_mu))
            
            # Overall grade
            overall_avg = (avg_ei + avg_my + avg_mu) / 3
            if overall_avg >= 85:
                grade_text = "EXCELLENT ✓✓"
                grade_color = "#00ff00"
            elif overall_avg >= 75:
                grade_text = "GOOD ✓"
                grade_color = "#7fff00"
            elif overall_avg >= 65:
                grade_text = "ACCEPTABLE ~"
                grade_color = "#ffd700"
            elif overall_avg >= 50:
                grade_text = "WARNING ⚠"
                grade_color = "#ff8c00"
            else:
                grade_text = "FAIL ✗"
                grade_color = "#ff4444"
            
            self.mk_verify_grade_label.configure(text=f"Grade: {grade_text}", text_color=grade_color)
            
            # Update plots to show comparison
            self._update_mk_plots()
            
            # Show detailed report
            report_text = "\n".join(results_text)
            messagebox.showinfo("M-κ Verification Report", report_text)
            
        except Exception as e:
            messagebox.showerror("M-κ Verification Error", f"فشل التحقق:\n{e}")
            import traceback
            traceback.print_exc()

    def _open_interactive_3d_plotly(self):
        """Open FeView: interactive Plotly viewer (if available) with a safe embedded fallback."""
        try:
            run_dir = getattr(self, "last_run_dir", None)
            if not run_dir:
                messagebox.showwarning("3D Viewer", "No analysis results yet. Run an analysis first.")
                return

            from pathlib import Path
            runp = Path(run_dir)
            if not runp.exists():
                messagebox.showerror("3D Viewer", f"Run directory not found:\n{run_dir}")
                return

            # Check if visualization files exist
            from viewer.plotly_viewer import check_viz_files, build_and_open
            ok, msg = check_viz_files(runp)
            
            if not ok:
                messagebox.showwarning(
                    "3D Viewer",
                    f"Visualization files not found.\n\n{msg}\n\n"
                    "To enable 3D visualization:\n"
                    "1. Go to 'Analysis' tab\n"
                    "2. Check 'Enable Viz Export'\n"
                    "3. Set 'Record interval dT' to 1 or higher\n"
                    "4. Re-run the analysis"
                )
                return
            
            # Try Plotly viewer (opens browser with HTML)
            try:
                build_and_open(runp)
                return
            except Exception as e_plotly:
                # Fallback: embedded Matplotlib viewer
                try:
                    import tkinter as tk
                    from viewer.embedded_fe_viewer import EmbeddedFEViewer
                    win = tk.Toplevel(self)
                    win.title("FeView (Embedded)")
                    win.geometry("1100x750")
                    EmbeddedFEViewer(win, runp)
                    return
                except Exception as e_emb:
                    messagebox.showerror(
                        "3D Viewer",
                        "Failed to open 3D viewer.\n\n"
                        f"Plotly error: {e_plotly}\n\nEmbedded viewer error: {e_emb}"
                    )
        except Exception as e:
            messagebox.showerror("3D Viewer", f"Error: {e}")


    def _find_zero_numeric_paths(self, obj, prefix=""):
        """Recursively find any numeric values equal to 0 inside nested dict/list structures.
        Booleans are ignored (because bool is a subclass of int in Python).
        Returns a list of dotted paths, e.g.:
          materials.confinement.spacing_mm
          rebar_layers[0].dia_mm
        """
        paths = []

        def _walk(x, p):
            # Ignore booleans explicitly
            if isinstance(x, bool) or x is None:
                return
            # Numbers
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                if float(x) == 0.0:
                    paths.append(p if p else "<root>")
                return
            # Dict
            if isinstance(x, dict):
                for k, v in x.items():
                    kk = str(k)
                    np = f"{p}.{kk}" if p else kk
                    _walk(v, np)
                return
            # List / tuple
            if isinstance(x, (list, tuple)):
                for i, v in enumerate(x):
                    np = f"{p}[{i}]" if p else f"[{i}]"
                    _walk(v, np)
                return
            # Other types: ignore (strings, etc.)
            return

        _walk(obj, prefix)
        # Sort for stable display
        return sorted(set(paths))

    def _parse_int_list(self, text, default=None, allowed=None):
        """Parse a comma/space-separated list of ints.
        - default: list returned if parsing yields nothing/invalid
        - allowed: optional set/tuple of allowed values (e.g., {1,2})
        """
        if default is None:
            default = []
        try:
            raw = str(text).strip()
            if not raw:
                return list(default)
            parts = [p for p in re.split(r"[\s,]+", raw) if p]
            vals = [int(p) for p in parts]
        except Exception:
            return list(default)
        if allowed is not None:
            vals = [v for v in vals if v in allowed]
        return vals if vals else list(default)

    def _get_layers(self, layers_opt, n1, d1, n2, d2, length, comp_n, comp_d, comp_len):
        L = self._safe_int(layers_opt.get(), 1)
        layers = [(self._safe_float(d1.get(), 16), max(1, self._safe_int(n1.get(), 3)))]
        if L == 2: 
            layers.append((self._safe_float(d2.get(), 16), max(1, self._safe_int(n2.get(), 2))))
        return layers, self._safe_float(length.get(), 2000), self._safe_int(comp_n.get(), 2), self._safe_float(comp_d.get(), 12), self._safe_float(comp_len.get(), 800)

    def _stirrup_positions_left(self, x_support, x_joint, s_support, s_joint):
        """
        Stirrup spacing in the left span:
        x_support < x_joint (support on the left, joint on the right)
        """
        if x_joint <= x_support or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_support + x_joint) / 2.0
        pts = set()
        
        # From support: 50, 100, then every s_support
        pts.add(x_support + 50)
        pts.add(x_support + 100)
        x = x_support + 100 + s_support
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_support
        
        # From joint: 50, then every s_joint
        pts.add(x_joint - 50)
        x = x_joint - 50 - s_joint
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_joint
        
        return np.array(sorted([p for p in pts if x_support <= p <= x_joint]))
    
    def _stirrup_positions_right(self, x_joint, x_support, s_support, s_joint):
        """
        Stirrup spacing in the right span:
        x_joint < x_support (joint on the left, support on the right)
        """
        if x_support <= x_joint or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_joint + x_support) / 2.0
        pts = set()
        
        # From joint: 50, then every s_joint
        pts.add(x_joint + 50)
        x = x_joint + 50 + s_joint
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_joint
        
        # From support: 50, 100, then every s_support
        pts.add(x_support - 50)
        pts.add(x_support - 100)
        x = x_support - 100 - s_support
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_support
        
        return np.array(sorted([p for p in pts if x_joint <= p <= x_support]))

    # ========== DRAW ==========
    def draw_3d(self):
        try:
            self._sync_figsize_to_canvas()

            # Read values with safe conversion
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            gap =  10.0  # FIXED GAP (mm) for preview
            span = self._safe_float(self.in_span.get(), 5000)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            edge_x = self._safe_float(self.in_edge_x.get(), 50)
            pitch_x = self._safe_float(self.in_pitch_x.get(), 100)
            gage_y = self._safe_float(self.in_gage_y.get(), 80)
            try:
                pattern = [int(x.strip()) for x in self.in_pattern.get().split(",") if x.strip().isdigit()]
                if not pattern:
                    pattern = [2, 2, 2, 2]
            except:
                pattern = [2, 2, 2, 2]
            side_bolt_d = self._safe_float(self.in_side_bolt_d.get(), 16)
            embed = self._safe_float(self.in_embed.get(), 150)
            top_edge_x = self._safe_float(self.in_top_edge_x.get(), 60)
            top_pitch_x = self._safe_float(self.in_top_pitch_x.get(), 120)
            top_gage_z = self._safe_float(self.in_top_gage_z.get(), 140)
            try:
                top_pattern = [int(x.strip()) for x in self.in_top_pattern.get().split(",") if x.strip().lstrip("-").isdigit()]
                if not top_pattern:
                    top_pattern = [2, 1, 2]
            except:
                top_pattern = [2, 1, 2]
            top_bolt_d = self._safe_float(self.in_top_bolt_d.get(), 20)
            cover = self._safe_float(self.in_cover.get(), 35)
            stir_d = 0.0  # removed in v21
            stir_s_support = 100.0  # default (inputs removed)
            stir_s_joint = 150.0  # default (inputs removed)
            layer_gap = self._safe_float(self.in_layer_gap.get(), 30)

            hog_layers, hog_L, hog_comp_n, hog_comp_d, hog_comp_L = self._get_layers(self.in_hog_layers, self.in_hog_n1, self.in_hog_d1, self.in_hog_n2, self.in_hog_d2, self.in_hog_length, self.in_hog_comp_n, self.in_hog_comp_d, self.in_hog_comp_len)
            sag_layers, sag_L, sag_comp_n, sag_comp_d, sag_comp_L = self._get_layers(self.in_sag_layers, self.in_sag_n1, self.in_sag_d1, self.in_sag_n2, self.in_sag_d2, self.in_sag_length, self.in_sag_comp_n, self.in_sag_comp_d, self.in_sag_comp_len)
            elev = 18.0  # default (camera UI removed)
            azim = -65.0  # default (camera UI removed)
            qp = self._quality_params()
            n_theta, n_arc, use_simple, stirrup_simple = qp["n_theta"], qp["n_arc"], qp["use_simple"], qp["stirrup_simple"]

            # Preserve current camera before redraw (so edits won't reset zoom)
            self.saved_view = None
            if getattr(self, '_view_initialized', False):
                try:
                    self.saved_view = (self.ax.elev, self.ax.azim, self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d())
                except Exception:
                    self.saved_view = None

            # Clear
            self.ax.clear()
            pal = _get_view_palette()
            self.ax.set_facecolor(pal["bg"])
            self.ax.grid(False)
            try:
                bg = pal["pane"]
                for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                    try:
                        axis.pane.set_facecolor(bg)
                        axis.pane.set_edgecolor((0, 0, 0, 0))
                    except:
                        pass
                    try:
                        axis._axinfo['grid']['color'] = (0, 0, 0, 0)
                    except:
                        pass
            except:
                pass

            y0, y1, z0, z1 = -H/2, H/2, -b/2, b/2
            left_x0, left_x1 = -span, -gap/2
            right_x0, right_x1 = gap/2, span

            # Concrete (Abaqus-like: light grey, more transparent to see bolts)
            add_cuboid(self.ax, left_x0, left_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])
            add_cuboid(self.ax, right_x0, right_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])

            # Plates - more transparent to see bolts through them
            plate_x0, plate_x1 = -p_len/2, p_len/2
            steel = pal["steel"]
            # Very transparent (0.40) so bolts show through
            plate_alpha = 0.40 if ABAQUS_STYLE else 0.35
            add_cuboid(self.ax, plate_x0, plate_x1, y1, y1+top_t, z0, z1, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z0-side_t, z0, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z1, z1+side_t, steel, plate_alpha, edge_color=pal["edge"])

            # Visual aid: show the "effective" required half-length based on bolt/anchor patterns
            # so if the user enters a plate length longer than needed it is obvious in the view.
            try:
                req_side = (gap/2 + edge_x + max(0, len(pattern)-1)*pitch_x)
                req_top = (gap/2 + top_edge_x + max(0, len(top_pattern)-1)*top_pitch_x)
                req_half = max(req_side, req_top) + max(20.0, 0.5*max(side_bolt_d, top_bolt_d))
                if req_half < (p_len/2 - 1e-6):
                    y_vis = y1 + top_t + (0.15*top_t + 2.0)
                    z_vis0, z_vis1 = z0 - 0.15*side_t, z1 + 0.15*side_t
                    xA, xB = -req_half, req_half
                    # dashed frame indicating where fastener lines end
                    X0, Z0, Y0v = p3(xA, y_vis, z_vis0)
                    X1, Z1, Y1v = p3(xA, y_vis, z_vis1)
                    X2, Z2, Y2v = p3(xB, y_vis, z_vis0)
                    X3, Z3, Y3v = p3(xB, y_vis, z_vis1)
                    self.ax.plot([X0, X1], [Z0, Z1], [Y0v, Y1v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X2, X3], [Z2, Z3], [Y2v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X0, X2], [Z0, Z2], [Y0v, Y2v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X1, X3], [Z1, Z3], [Y1v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
            except Exception:
                pass

            P = self.PROTRUDE
            # Real bolt dimensions (no scaling)
            r_side = side_bolt_d / 2.0
            r_nut = side_bolt_d / 2.0 * 1.5  # Nut is 1.5x bolt diameter
            nut_len = side_bolt_d * 0.8
            # Bolts extend through the plates
            z_sh0, z_sh1 = z0 - side_t - P, z1 + side_t + P

            def _centered_positions(n: int, spacing: float):
                """Return n positions centered around 0 with adjacent spacing."""
                try:
                    n = int(n)
                except Exception:
                    return []
                if n <= 0:
                    return []
                if n == 1:
                    return [0.0]
                # positions: (i - (n-1)/2) * spacing
                mid = 0.5 * (n - 1)
                return [float((i - mid) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(pattern):
                    x = side * (gap/2 + edge_x + i*pitch_x)
                    if abs(x) > p_len/2 - 1e-6: continue
                    for yy in _centered_positions(num, gage_y):
                        # Web bolts: force high contrast in Abaqus-style view
                        add_cylinder_z(self.ax, z_sh0, z_sh1, x, yy, r_side, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_z(self.ax, z_sh0, z_sh0+nut_len, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)
                            add_cylinder_z(self.ax, z_sh1-nut_len, z_sh1, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)

            # Top anchors - real dimensions
            r_top = top_bolt_d / 2.0
            r_head = top_bolt_d / 2.0 * 1.5
            head_len = top_bolt_d * 0.8
            y_plate_top, y_sh_top, y_sh_bot = y1 + top_t, y1 + top_t + P, y1 + top_t - embed

            # Top anchors: symmetric about the joint center. Pattern values are number of anchors
            # on the same x-line, distributed in Z symmetrically about z=0 using top_gage_z.

            def _centered_positions_z(n: int, spacing: float):
                if n <= 0:
                    return []
                if n == 1 or spacing <= 0:
                    return [0.0]
                half = 0.5 * (n - 1)
                return [float((i - half) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(top_pattern):
                    x = side * (gap/2 + top_edge_x + i*top_pitch_x)
                    if abs(x) > p_len/2 - 1e-6:
                        continue
                    z_list = _centered_positions_z(int(num), float(top_gage_z))
                    for zz in z_list:
                        # Anchors: dark + visible (avoid blending with background)
                        add_cylinder_y(self.ax, y_sh_bot, y_sh_top, x, zz, r_top, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_y(self.ax, y_plate_top, y_plate_top+head_len, x, zz, r_head, pal["fastener_head"], 1.0, n_theta)

            # Stirrups
            r_st = max(0.7, stir_d/2)
            yB, yT, zL, zR = y0+cover+stir_d/2, y1-cover-stir_d/2, z0+cover+stir_d/2, z1-cover-stir_d/2
            rf = max(0, min(max(2*stir_d, 10), 0.45*(yT-yB), 0.45*(zR-zL)))

            def stirrup_pts(xc):
                if use_simple: return [(xc,yB,zL), (xc,yB,zR), (xc,yT,zR), (xc,yT,zL), (xc,yB,zL)]
                pts = [(xc, yB, zL+rf), (xc, yB, zR-rf)]
                for th in np.linspace(-np.pi/2, 0, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT-rf, zR))
                for th in np.linspace(0, np.pi/2, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT, zL+rf))
                for th in np.linspace(np.pi/2, np.pi, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB+rf, zL))
                for th in np.linspace(np.pi, 3*np.pi/2, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB, zL+rf))
                return pts

            def draw_stirrups_left(x_support, x_joint):
                """Draw stirrups in the left span"""
                xs = self._stirrup_positions_left(x_support, x_joint, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            def draw_stirrups_right(x_joint, x_support):
                """Draw stirrups in the right span"""
                xs = self._stirrup_positions_right(x_joint, x_support, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            # Left span: left_x0 = support, left_x1 = joint
            draw_stirrups_left(left_x0, left_x1)
            # Right span: right_x0 = joint, right_x1 = support
            draw_stirrups_right(right_x0, right_x1)

            # Longitudinal bars
            def draw_layers(xa, xb, is_top, layers, color):
                if xb <= xa or not layers: return
                offsets, d_prev = [], None
                for k, (d, n) in enumerate(layers):
                    # 'cover' is clear cover to bar surface (layer-1).
                    # 'layer_gap' is clear distance between bar surfaces (vertical).
                    offsets.append(cover + d/2 if k == 0 else cover + d_prev + layer_gap + d/2)
                    d_prev = d
                for (d, n), off in zip(layers, offsets):
                    if n <= 0 or d <= 0: continue
                    r, y = max(0.7, d/2), (y1-off) if is_top else (y0+off)
                    for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                        add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.98 if ABAQUS_STYLE else 0.93, n_theta, use_simple)

            def draw_face(xa, xb, is_top, n, d, color):
                if xb <= xa or n <= 0 or d <= 0: return
                r, off = max(0.7, d/2), cover + d/2
                y = (y1-off) if is_top else (y0+off)
                for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                    add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.93, n_theta, use_simple)

            xL_hog_a, xL_hog_b = max(left_x0+cover, left_x1-cover-hog_L), left_x1-cover
            xR_hog_a, xR_hog_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_L)
            xL_sag_a, xL_sag_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_L)
            xR_sag_a, xR_sag_b = max(right_x0+cover, right_x1-cover-sag_L), right_x1-cover

            # Set compression zone length to tension zone length if not specified
            if hog_comp_L <= 0:
                hog_comp_L = hog_L
            if sag_comp_L <= 0:
                sag_comp_L = sag_L

            xL_hogc_a, xL_hogc_b = max(left_x0+cover, left_x1-cover-hog_comp_L), left_x1-cover
            xR_hogc_a, xR_hogc_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_comp_L)
            xL_sagc_a, xL_sagc_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_comp_L)
            xR_sagc_a, xR_sagc_b = max(right_x0+cover, right_x1-cover-sag_comp_L), right_x1-cover

            draw_layers(xL_hog_a, xL_hog_b, True, hog_layers, pal["rebar"])
            draw_layers(xR_hog_a, xR_hog_b, True, hog_layers, pal["rebar"])
            draw_face(xL_hogc_a, xL_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_face(xR_hogc_a, xR_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_layers(xL_sag_a, xL_sag_b, False, sag_layers, pal["rebar"])
            draw_layers(xR_sag_a, xR_sag_b, False, sag_layers, pal["rebar"])
            draw_face(xL_sagc_a, xL_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])
            draw_face(xR_sagc_a, xR_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])

            # View
            self.ax.view_init(elev=elev, azim=azim)
            x_min, x_max = left_x0-140, right_x1+140
            y_min, y_max = y0-160, y1+top_t+P+220
            z_min, z_max = z0-side_t-P-220, z1+side_t+P+220
            
            # Make equal aspect ratio - same scale in all directions
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            # Center and expand each axis to max_range
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self._base_limits = ((x_min, x_max), (z_min, z_max), (y_min, y_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(z_min, z_max); self.ax.set_zlim(y_min, y_max)
            else:
                self._base_limits = ((x_min, x_max), (y_min, y_max), (z_min, z_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(y_min, y_max); self.ax.set_zlim(z_min, z_max)
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor('C')
                except:
                    pass
            except:
                pass
            try:
                # Equal aspect ratio - 1mm = 1mm in all directions
                self.ax.set_box_aspect((1, 1, 1))
            except:
                pass
            self.ax.set_axis_off()
            if not getattr(self, '_view_initialized', False):
                self._view_initialized = True

            # Update orientation triad (corner axes)
            try:
                self._draw_axes_triad(elev, azim)
            except Exception:
                pass
            self.canvas.draw_idle()

        except Exception as e:
            print(f"Draw error: {e}")
            import traceback; traceback.print_exc()

    # ---------- OpenSees displacement-control UI helpers ----------
    def _toggle_os_advanced(self):
        """Show/hide advanced numerical inputs (UI only)."""
        self._os_adv_visible = not getattr(self, "_os_adv_visible", False)
        for fr in getattr(self, "_os_adv_rows", []):
            try:
                if self._os_adv_visible and (not getattr(self, "var_os_auto_num", None) or not self.var_os_auto_num.get()):
                    fr.pack(fill="x", padx=8, pady=3)
                else:
                    fr.pack_forget()
            except Exception:
                pass
        self._schedule_redraw()

    def _on_os_auto_num_changed(self):
        """Auto on: hide advanced and use recommended values. Auto off: allow advanced."""
        auto = True
        try:
            auto = bool(self.var_os_auto_num.get())
        except Exception:
            auto = True

        if auto:
            self._os_adv_visible = False
            for fr in getattr(self, "_os_adv_rows", []):
                try:
                    fr.pack_forget()
                except Exception:
                    pass

        try:
            state = "disabled" if auto else "normal"
            self.os_duinc.configure(state=state)
            self.os_tol.configure(state=state)
            self.os_maxiter.configure(state=state)
        except Exception:
            pass

        self._update_os_num_label()
        self._schedule_redraw()
    def _compute_os_num_settings(self):
        """Compute effective Arc-Length solver settings.

        In Arc-Length mode, the GUI fields keep their historical names but meanings are:
        - Stop Limit δ (mm): stop criterion only
        - Init. Arc Radius (mm): initial arc-length radius s0
        """
        target = self._safe_float(self.os_dutarget.get(), 30.0)
        auto = bool(self.var_os_auto_num.get()) if hasattr(self, "var_os_auto_num") else True
        preset = "Batch / AI (Robust)"
        if hasattr(self, "os_preset_var"):
            try:
                preset = str(self.os_preset_var.get())
            except Exception:
                preset = "Batch / AI (Robust)"

        if auto:
            if "Thesis" in preset:
                dU_abs, tol, max_iter = 0.1, 1.0e-6, 50
            else:
                dU_abs, tol, max_iter = 0.5, 1.0e-4, 100
        else:
            dU_abs = abs(self._safe_float(self.os_duinc.get(), 0.5))
            tol = float(self._safe_float(self.os_tol.get(), 1.0e-4))
            max_iter = int(max(1, round(self._safe_float(self.os_maxiter.get(), 100))))

        # Keep sign of the current Arc Radius input (if user wants negative direction displayed)
        cur_du = self._safe_float(self.os_duinc.get(), -dU_abs)
        sign = -1.0 if cur_du < 0 else 1.0
        dU_inc = sign * dU_abs

        # For Arc-Length, tcl_builder enforces a large minimum max_steps.
        # Here we estimate steps for display purposes only.
        if dU_abs > 1e-12:
            max_steps = int(max(60, min(5000, round(abs(target) / dU_abs) * 2)))
        else:
            max_steps = 5000

        return float(dU_inc), int(max_steps), float(tol), int(max_iter)

    def _update_os_num_label(self):
        """Update label showing effective solver settings."""
        try:
            dU_inc, max_steps, tol, max_iter = self._compute_os_num_settings()
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(
                    text=f"s0={abs(dU_inc):.3g} mm | tol={tol:.1e} | iter={max_iter} | steps≈{max_steps}"
                )
        except Exception:
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(text="solver settings: (invalid input)")

    # ----------------------------------------------------------------------
    # Samples / Dataset Generator (AI-ready, deterministic grid)
    # ----------------------------------------------------------------------
    def _build_samples_tab(self):
        parent = self.samples_scroll

        # Header
        ctk.CTkLabel(
            parent, text="🧪 Deterministic Dataset Generator",
            font=("Arial", 16, "bold"), text_color="#00d4ff"
        ).pack(anchor="w", padx=10, pady=(10, 6))

        info = (
            "• Generates structured (non-random) grids for AI datasets.\n"
            "• Bolt / anchor layout is copied AS-IS from your current inputs (no auto-design, no code checks).\n"
            "• Output: Excel (.xlsx) in ./datasets, ready for batch OpenSees runs."
        )
        ctk.CTkLabel(parent, text=info, justify="left", text_color="#c7d5e0").pack(anchor="w", padx=10, pady=(0, 10))

        # internal tabview: Generator + Analysis Hub
        self.samples_tabs = ctk.CTkTabview(
            parent,
            fg_color="#16213e",
            segmented_button_fg_color="#0f3460",
            segmented_button_selected_color="#00d4ff",
            segmented_button_selected_hover_color="#00a8cc",
            text_color="#ffffff"
        )
        self.samples_tabs.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.samples_tab_gen = self.samples_tabs.add("1) Generator")
        self.samples_tab_hub = self.samples_tabs.add("2) Analysis Hub")

        # -------- Generator UI --------
        gen = self.samples_tab_gen

        box = ctk.CTkFrame(gen, fg_color="#0f3460")
        box.pack(fill="x", padx=8, pady=8)

        # Checkboxes rows
        self._sg_vars_b = {}
        self._sg_vars_h = {}
        self._sg_vars_fc = {}

        def _row(parent_frame):
            fr = ctk.CTkFrame(parent_frame, fg_color="transparent")
            fr.pack(fill="x", padx=10, pady=6)
            return fr

        r1 = _row(box)
        ctk.CTkLabel(r1, text="Widths b (mm):", text_color="#ffffff").pack(side="left")
        for v in [150, 200, 250, 300]:
            var = tk.BooleanVar(value=True)
            var.trace_add("write", lambda *_: self._samples_update_count())
            self._sg_vars_b[v] = var
            ctk.CTkCheckBox(r1, text=str(v), variable=var, text_color="#ffffff").pack(side="left", padx=8)

        r2 = _row(box)
        ctk.CTkLabel(r2, text="Depths h (mm):", text_color="#ffffff").pack(side="left")
        for v in [300, 400, 500, 600]:
            var = tk.BooleanVar(value=True)
            var.trace_add("write", lambda *_: self._samples_update_count())
            self._sg_vars_h[v] = var
            ctk.CTkCheckBox(r2, text=str(v), variable=var, text_color="#ffffff").pack(side="left", padx=8)

        r3 = _row(box)
        ctk.CTkLabel(r3, text="Concrete fc (MPa):", text_color="#ffffff").pack(side="left")
        for v in [25, 30, 40, 50]:
            var = tk.BooleanVar(value=True)
            var.trace_add("write", lambda *_: self._samples_update_count())
            self._sg_vars_fc[v] = var
            ctk.CTkCheckBox(r3, text=str(v), variable=var, text_color="#ffffff").pack(side="left", padx=8)

        # Sample count preview
        r3b = _row(box)
        ctk.CTkLabel(r3b, text="Planned samples:", text_color="#a0a0a0").pack(side="left")
        self.sg_count_label = ctk.CTkLabel(r3b, text="0", text_color="#00d4ff", font=("Arial", 12, "bold"))
        self.sg_count_label.pack(side="left", padx=(10, 0))

        # Rules row
        r4 = _row(box)
        ctk.CTkLabel(r4, text="Rules (expressions):", text_color="#ffffff").pack(side="left")
        self.sg_span_rule = ctk.CTkEntry(r4, width=140)
        self.sg_span_rule.insert(0, "12*h")
        self.sg_span_rule.pack(side="left", padx=6)
        self.sg_plate_len_rule = ctk.CTkEntry(r4, width=140)
        self.sg_plate_len_rule.insert(0, "1.25*h")
        self.sg_plate_len_rule.pack(side="left", padx=6)
        self.sg_t_top_rule = ctk.CTkEntry(r4, width=120)
        self.sg_t_top_rule.insert(0, "")  # empty => use GUI value
        self.sg_t_top_rule.pack(side="left", padx=6)
        self.sg_t_side_rule = ctk.CTkEntry(r4, width=120)
        self.sg_t_side_rule.insert(0, "")  # empty => use GUI value
        self.sg_t_side_rule.pack(side="left", padx=6)

        # Name + actions
        r5 = _row(box)
        ctk.CTkLabel(r5, text="Model name:", text_color="#ffffff").pack(side="left")
        self.sg_name = ctk.CTkEntry(r5, width=220)
        self.sg_name.insert(0, "Study")
        self.sg_name.pack(side="left", padx=8)

        self.sg_snap_market = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(r5, text="Snap plate thickness to market list", variable=self.sg_snap_market, text_color="#ffffff").pack(side="left", padx=10)

        self.btn_sg_generate = ctk.CTkButton(
            r5, text="Generate Excel", fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            command=self._samples_generate_csv
        )
        self.btn_sg_generate.pack(side="right", padx=6)

        # Log
        self.sg_log = tk.Text(gen, height=8, background="#0a0a0a", foreground="#c7d5e0")
        self.sg_log.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # -------- Hub UI --------
        hub = self.samples_tab_hub

        top = ctk.CTkFrame(hub, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(10, 6))

        ctk.CTkLabel(top, text="Select dataset CSV:", text_color="#ffffff").pack(side="left")
        self.sg_file_var = tk.StringVar(value="")
        self.sg_file_combo = ttk.Combobox(top, textvariable=self.sg_file_var, width=55, state="readonly")
        self.sg_file_combo.pack(side="left", padx=8)

        ctk.CTkButton(top, text="🔄", width=40, command=self._samples_refresh_files).pack(side="left", padx=4)
        ctk.CTkButton(top, text="Load", width=80, command=self._samples_load_csv).pack(side="left", padx=6)

        # Run Batch (OpenSees) - Study workflow action button (visible in this tab only)
        self.btn_sg_run_batch = ctk.CTkButton(
            top, text="▶ Run Batch (OpenSees)", fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            command=self._samples_run_batch
        )
        self.btn_sg_run_batch.pack(side="right")

        # treeview (ttk) inside ctk frame
        tree_frame = ctk.CTkFrame(hub, fg_color="#0a0a0a")
        tree_frame.pack(fill="both", expand=True, padx=10, pady=8)

        columns = ("ID", "b_mm", "h_mm", "fc_MPa", "plate_length_mm", "t_top_mm", "t_side_mm", "top_pattern")
        self.sg_tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=12)
        for c in columns:
            self.sg_tree.heading(c, text=c)
            self.sg_tree.column(c, width=110, anchor="center")
        self.sg_tree.pack(fill="both", expand=True, padx=6, pady=6)

        self._samples_refresh_files()

    def _sg_log_msg(self, msg: str):
        try:
            self.sg_log.insert("end", msg + "\n")
            self.sg_log.see("end")
        except Exception:
            pass

    def _samples_refresh_files(self):
        try:
            import os
            os.makedirs("datasets", exist_ok=True)
            files = [f for f in os.listdir("datasets") if f.lower().endswith((".xlsx", ".csv"))]
            files.sort()
            self.sg_file_combo["values"] = files
            if files and not self.sg_file_var.get():
                self.sg_file_var.set(files[-1])
        except Exception:
            pass

    def _samples_update_count(self):
        """Update planned sample count label based on selected grids."""
        try:
            nb = sum(1 for _, v in getattr(self, "_sg_vars_b", {}).items() if v.get())
            nh = sum(1 for _, v in getattr(self, "_sg_vars_h", {}).items() if v.get())
            nfc = sum(1 for _, v in getattr(self, "_sg_vars_fc", {}).items() if v.get())
            n = nb * nh * nfc
            if hasattr(self, "sg_count_label") and self.sg_count_label:
                self.sg_count_label.configure(text=str(n))
        except Exception:
            pass



    def _samples_generate_csv(self):
        try:
            sel_b = [float(k) for k, v in self._sg_vars_b.items() if v.get()]
            sel_h = [float(k) for k, v in self._sg_vars_h.items() if v.get()]
            sel_fc = [float(k) for k, v in self._sg_vars_fc.items() if v.get()]
            if not sel_b or not sel_h or not sel_fc:
                messagebox.showerror("Generator", "Select at least one value from b, h, and fc.")
                return

            # Copy bolt/anchor inputs AS-IS from current GUI entries (no modification).
            top_bolt_d = self._safe_float(getattr(self, "in_t_d", None).get() if hasattr(self, "in_t_d") else "", 16.0)
            top_pitch = self._safe_float(getattr(self, "in_t_pitch", None).get() if hasattr(self, "in_t_pitch") else "", 90.0)
            top_gage = self._safe_float(getattr(self, "in_t_gage", None).get() if hasattr(self, "in_t_gage") else "", 60.0)
            top_edge = self._safe_float(getattr(self, "in_t_edge", None).get() if hasattr(self, "in_t_edge") else "", 50.0)
            top_pat_raw = getattr(self, "in_t_pattern", None).get() if hasattr(self, "in_t_pattern") else "2,2,2"
            top_cols = self._safe_int(getattr(self, "in_t_cols", None).get() if hasattr(self, "in_t_cols") else "", 2)

            fixed = FixedConnectionInputs(
                top_bolt_d=top_bolt_d,
                top_pitch_x=top_pitch,
                top_gage_y=top_gage,
                top_edge_y=top_edge,
                top_pattern_raw=str(top_pat_raw),
                top_cols=int(top_cols),
            )

            # Plate thickness rules: empty => use GUI plate thickness.
            gui_t_top = self._safe_float(getattr(self, "in_top_t", None).get() if hasattr(self, "in_top_t") else "", 10.0)
            gui_t_side = self._safe_float(getattr(self, "in_side_t", None).get() if hasattr(self, "in_side_t") else "", 8.0)

            span_rule = (self.sg_span_rule.get() or "").strip()
            plate_len_rule = (self.sg_plate_len_rule.get() or "").strip()

            t_top_rule = (self.sg_t_top_rule.get() or "").strip()
            t_side_rule = (self.sg_t_side_rule.get() or "").strip()

            # If empty, lock to GUI values by injecting constant expression
            if not t_top_rule:
                t_top_rule = str(gui_t_top)
            if not t_side_rule:
                t_side_rule = str(gui_t_side)

            name = (self.sg_name.get() or "Study").strip()

            self._sg_log_msg("Running deterministic generator ...")
            eng = DatasetDesignEngine()
            out_path, n = eng.generate(
                widths_b=sel_b,
                depths_h=sel_h,
                fc_list=sel_fc,
                spans_rule=span_rule,
                plate_len_rule=plate_len_rule,
                t_top_rule=t_top_rule,
                t_side_rule=t_side_rule,
                fixed_conn=fixed,
                model_name=name,
                out_dir="datasets",
                snap_plate_to_market=bool(self.sg_snap_market.get()),
                out_format="xlsx")
            self._sg_log_msg(f"✅ Saved: {out_path}  (cases: {n})")
            self._samples_refresh_files()
            # set combo to new file
            import os
            self.sg_file_var.set(os.path.basename(out_path))
            messagebox.showinfo("Generator", f"Generated {n} cases\n{out_path}")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Generator", f"Failed:\n{e}")

    def _samples_load_csv(self):
        try:
            import os
            fname = (self.sg_file_var.get() or "").strip()
            if not fname:
                return
            path = os.path.join("datasets", fname)
            if not os.path.isfile(path):
                messagebox.showerror("Load", f"File not found:\n{path}")
                return

            df = (pd.read_excel(path, sheet_name='Samples') if path.lower().endswith('.xlsx') else pd.read_csv(path))
            # clear
            for iid in self.sg_tree.get_children():
                self.sg_tree.delete(iid)

            # show first 300 rows for responsiveness
            cols = ["ID","b_mm","h_mm","fc_MPa","plate_length_mm","t_top_mm","t_side_mm","top_pattern"]
            for _, r in df.head(300).iterrows():
                vals = [r.get(c, "") for c in cols]
                self.sg_tree.insert("", "end", values=vals)

            messagebox.showinfo("Load", f"Loaded {len(df)} cases (showing up to 300).")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Load", f"Failed:\n{e}")

    def _samples_run_batch(self):
        """Run OpenSees sequentially for the selected CSV.

        This uses the existing single-run pipeline, but overrides the params
        per-row. Results are written under ./results_doe/<csv_name>/<ID>/...
        """
        try:
            import os
            fname = (self.sg_file_var.get() or "").strip()
            if not fname:
                messagebox.showwarning("Batch", "Select a dataset Excel file first.")
                return
            csv_path = os.path.join("datasets", fname)
            if not os.path.isfile(csv_path):
                messagebox.showerror("Batch", f"File not found:\n{csv_path}")
                return

            df = (pd.read_excel(csv_path, sheet_name='Samples') if csv_path.lower().endswith('.xlsx') else pd.read_csv(csv_path))
            if df.empty:
                messagebox.showwarning("Batch", "Dataset is empty.")
                return

            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else ""
            if not exe_path:
                messagebox.showerror("Batch", "OpenSees executable path is empty.")
                return

            # Base params from current GUI (keeps all non-study settings untouched).
            base = self._collect_params()

            out_root = os.path.join(os.getcwd(), "results_doe", os.path.splitext(fname)[0])
            os.makedirs(out_root, exist_ok=True)

            self._sg_log_msg(f"▶ Batch start: {len(df)} cases")
            self._sg_log_msg(f"Results: {out_root}")

            # Run in a background thread to keep UI responsive
            def worker():
                from opensees.runner_3d import run_opensees_case
                ok = 0
                fail = 0
                for _, r in df.iterrows():
                    cid = str(r.get("ID", "")).strip() or "case"
                    try:
                        params = {
                            "beam": dict(base["beam"]),
                            "plate": dict(base["plate"]),
                            "connection": dict(base["connection"]),
                            "materials": dict(base["materials"]),
                            "analysis": dict(base["analysis"]),
                        }

                        # Override study parameters
                        params["beam"]["b"] = float(r.get("b_mm", params["beam"]["b"]))
                        params["beam"]["h"] = float(r.get("h_mm", params["beam"]["h"]))
                        params["beam"]["span"] = float(r.get("span_mm", params["beam"]["span"]))
                        params["materials"]["fc"] = float(r.get("fc_MPa", params["materials"]["fc"]))
                        params["plate"]["plate_length"] = float(r.get("plate_length_mm", params["plate"]["plate_length"]))
                        params["plate"]["t_top"] = float(r.get("t_top_mm", params["plate"]["t_top"]))
                        params["plate"]["t_side"] = float(r.get("t_side_mm", params["plate"]["t_side"]))

                        # Copy top anchors inputs EXACTLY as stored
                        try:
                            top = dict(params["connection"].get("top", {}))
                            top["bolt_d"] = float(r.get("top_bolt_d_mm", top.get("bolt_d", 16.0)))
                            top["pitch_x"] = float(r.get("top_pitch_x_mm", top.get("pitch_x", 90.0)))
                            top["gage_y"] = float(r.get("top_gage_y_mm", top.get("gage_y", 60.0)))
                            top["edge_y"] = float(r.get("top_edge_y_mm", top.get("edge_y", 50.0)))
                            # pattern: parse csv string
                            pat_raw = str(r.get("top_pattern", "2,2,2"))
                            top["pattern"] = self._parse_int_list(pat_raw, default=[2,2,2])
                            top["cols"] = int(r.get("top_cols", top.get("cols", 2)))
                            params["connection"]["top"] = top
                        except Exception:
                            pass

                        results_root = os.path.join(out_root, cid)
                        run_opensees_case(params, exe_path=exe_path, results_root=results_root)
                        ok += 1
                        self._sg_log_msg(f"✅ {cid}")
                    except Exception as e:
                        fail += 1
                        self._sg_log_msg(f"❌ {cid}: {e}")

                self._sg_log_msg(f"Batch done. OK={ok}, Fail={fail}")


                # Consolidate to an Excel results file (inputs + key outputs)
                try:
                    from openpyxl import Workbook
                    import glob, json, os

                    results_rows = []
                    for _, r in df.iterrows():
                        cid = str(r.get("ID", "")).strip()
                        if not cid:
                            continue
                        case_dir = os.path.join(out_root, cid)
                        run_dirs = sorted(glob.glob(os.path.join(case_dir, "run_*")))
                        if not run_dirs:
                            continue
                        run_dir = run_dirs[-1]
                        summary_path = os.path.join(run_dir, "result_summary.json")
                        summ = {}
                        if os.path.isfile(summary_path):
                            try:
                                with open(summary_path, "r", encoding="utf-8") as f:
                                    summ = json.load(f) or {}
                            except Exception:
                                summ = {}
                        results_rows.append({
                            "ID": cid,
                            "P_max_kN": summ.get("P_max_kN") or summ.get("peak_P_kN"),
                            "delta_max_mm": summ.get("delta_max_mm") or summ.get("peak_delta_mm"),
                            "R_L_kN": summ.get("R_L_kN"),
                            "R_M_kN": summ.get("R_M_kN"),
                            "R_R_kN": summ.get("R_R_kN"),
                            "bolt_slip_max_mm": summ.get("bolt_slip_max_mm"),
                        })

                    base_name = os.path.splitext(os.path.basename(csv_path))[0]
                    out_xlsx = os.path.join(out_root, f"{base_name}_results.xlsx")

                    wb = Workbook()
                    ws1 = wb.active
                    ws1.title = "Samples"
                    ws1.append(list(df.columns))
                    for _, r in df.iterrows():
                        ws1.append([r.get(c, "") for c in df.columns])

                    ws2 = wb.create_sheet("Results")
                    out_cols = ["ID","P_max_kN","delta_max_mm","R_L_kN","R_M_kN","R_R_kN","bolt_slip_max_mm"]
                    ws2.append(out_cols)
                    for rr in results_rows:
                        ws2.append([rr.get(c, "") for c in out_cols])

                    wb.save(out_xlsx)
                    self._sg_log_msg(f"📦 Results workbook: {out_xlsx}")
                except Exception as e:
                    self._sg_log_msg(f"⚠️ Could not write results workbook: {e}")

            threading.Thread(target=worker, daemon=True).start()

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Batch", f"Failed:\n{e}")

    def _build_ai_tab(self):
        """Build the AI calibration tab (inverse analysis vs experimental CSV)."""
        # State
        self.ai_exp_csv_var = tk.StringVar(value="")
        self.ai_trials_var = tk.StringVar(value="30")
        self.ai_clean_var = tk.BooleanVar(value=True)
        self.ai_running = False

        # Header
        title = ctk.CTkLabel(
            self.ai_scroll,
            text="AI-Based Inverse Analysis (Calibration)",
            font=("Arial", 16, "bold"),
            text_color="#00d4ff",
        )
        title.pack(anchor="w", padx=12, pady=(12, 6))

        info = ctk.CTkLabel(
            self.ai_scroll,
            text="Calibrate model parameters to match an experimental Load–Deflection curve (CSV: disp_mm, load_kN).",
            font=("Arial", 12),
            text_color="#a0a0a0",
            wraplength=330,
            justify="left",
        )
        info.pack(anchor="w", padx=12, pady=(0, 10))

        # CSV selection
        csv_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#16213e", corner_radius=10)
        csv_frame.pack(fill="x", padx=12, pady=(0, 10))

        ctk.CTkLabel(csv_frame, text="Experimental CSV", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )

        row = ctk.CTkFrame(csv_frame, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 10))

        self.ai_csv_entry = ctk.CTkEntry(row, textvariable=self.ai_exp_csv_var, height=34)
        self.ai_csv_entry.pack(side="left", fill="x", expand=True)

        btn_browse = ctk.CTkButton(
            row,
            text="Browse...",
            width=100,
            height=34,
            fg_color="#0f3460",
            hover_color="#00a8cc",
            command=self._browse_ai_csv,
        )
        btn_browse.pack(side="left", padx=(10, 0))

        # Settings + parameter selection
        settings_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#16213e", corner_radius=10)
        settings_frame.pack(fill="x", padx=12, pady=(0, 10))

        ctk.CTkLabel(settings_frame, text="Calibration Setup", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )

        set_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        set_row.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(set_row, text="Trials", font=("Arial", 12), text_color="#a0a0a0").pack(side="left")
        self.ai_trials_entry = ctk.CTkEntry(set_row, textvariable=self.ai_trials_var, width=80, height=30)
        self.ai_trials_entry.pack(side="left", padx=(10, 0))
        self.ai_clean_chk = ctk.CTkCheckBox(
            set_row, text="Clean temp results", variable=self.ai_clean_var, onvalue=True, offvalue=False
        )
        self.ai_clean_chk.pack(side="left", padx=(18, 0))

        # Default values from current UI params
        try:
            base = self._collect_params()
        except Exception:
            base = {}

        def _get_nested(dct, path, default=0.0):
            cur = dct
            for k in path.split("."):
                if not isinstance(cur, dict) or k not in cur:
                    return default
                cur = cur[k]
            return cur

        param_defs = [
            {"label": "Concrete compressive strength fc (MPa)", "path": "materials.fc", "log": False, "kind": "float"},
            {"label": "Bolt stiffness factor (0.10 to 1.00)", "path": "connection.bolt_stiffness_factor", "log": False, "kind": "float", "low_default": 0.10, "high_default": 1.00},
            {"label": "Top anchor shear factor (0.00 to 1.00)", "path": "connection.top_anchors.shear_factor", "log": False, "kind": "float", "low_default": 0.00, "high_default": 1.00},
            {"label": "Web bolt rows (longitudinal) - design variable", "path": "connection.web_bolts.n_rows", "log": False, "kind": "web_bolt_rows", "low_default": 1, "high_default": 12},
        ]

        self.ai_param_rows = []
        for pd in param_defs:
            kind = (pd.get("kind") or "float").lower()

            # Determine a current value to build default bounds for the UI
            if kind in ("web_bolt_rows", "bolt_rows"):
                pat = _get_nested(base, "connection.web_bolts.pattern", []) or []
                try:
                    cur_val = int(len(pat)) if isinstance(pat, (list, tuple)) else int(pat)
                except Exception:
                    cur_val = 4
                cur_val = max(1, cur_val)
                low0 = int(pd.get("low_default", max(1, cur_val // 2)))
                high0 = int(pd.get("high_default", max(low0 + 1, cur_val * 2)))
            else:
                try:
                    cur_val = float(_get_nested(base, pd["path"], 0.0) or 0.0)
                except Exception:
                    cur_val = 0.0

                if cur_val <= 0.0:
                    if pd["path"] == "materials.fc":
                        cur_val = 30.0
                    elif pd["path"] in ("connection.bolt_stiffness_factor", "connection.top_anchors.shear_factor"):
                        cur_val = 1.0
                    else:
                        cur_val = 1.0

                if pd["path"] in ("connection.bolt_stiffness_factor", "connection.top_anchors.shear_factor"):
                    low0 = float(pd.get("low_default", 0.10))
                    high0 = float(pd.get("high_default", 1.00))
                else:
                    low0 = 0.7 * cur_val
                    high0 = 1.3 * cur_val
                    if bool(pd.get("log", False)):
                        low0 = max(low0, cur_val * 0.2)
                        high0 = max(high0, cur_val * 2.0)

            rowf = ctk.CTkFrame(settings_frame, fg_color="transparent")
            rowf.pack(fill="x", padx=12, pady=(0, 6))

            var_on = tk.BooleanVar(value=False)
            chk = ctk.CTkCheckBox(rowf, text=pd["label"], variable=var_on, onvalue=True, offvalue=False)
            chk.pack(side="left")

            e_low = ctk.CTkEntry(rowf, width=95, height=28)
            e_low.insert(0, str(int(low0)) if kind in ("web_bolt_rows","bolt_rows","int") else f"{low0:.6g}")
            e_low.pack(side="left", padx=(12, 0))

            e_high = ctk.CTkEntry(rowf, width=95, height=28)
            e_high.insert(0, str(int(high0)) if kind in ("web_bolt_rows","bolt_rows","int") else f"{high0:.6g}")
            e_high.pack(side="left", padx=(8, 0))

            ctk.CTkLabel(rowf, text="min / max", font=("Arial", 12), text_color="#777").pack(side="left", padx=(8, 0))

            self.ai_param_rows.append({"var": var_on, "low": e_low, "high": e_high, "path": pd["path"], "log": pd["log"], "kind": kind})

        # Start button
        btn_row = ctk.CTkFrame(self.ai_scroll, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 8))

        self.ai_btn_start = ctk.CTkButton(
            btn_row,
            text="Start Calibration",
            height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00d4ff",
            hover_color="#00a8cc",
            text_color="#000",
            command=self._start_ai_calibration,
        )
        self.ai_btn_start.pack(side="left")

        self.ai_status_lbl = ctk.CTkLabel(btn_row, text="", font=("Arial", 12), text_color="#a0a0a0")
        self.ai_status_lbl.pack(side="left", padx=(12, 0))

        # Log box
        log_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#0f3460", corner_radius=10)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        ctk.CTkLabel(log_frame, text="Calibration Log", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )
        self.ai_logbox = ctk.CTkTextbox(log_frame, height=220, wrap="word")
        self.ai_logbox.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.ai_logbox.insert("end", "Ready.\n")

    def _browse_ai_csv(self):
        """Select an experimental CSV file."""
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Select Experimental CSV",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
        )
        if path:
            self.ai_exp_csv_var.set(path)

    def _ai_log(self, msg: str):
        """Thread-safe log appending."""
        def _append():
            try:
                self.ai_logbox.insert("end", msg.rstrip() + "\n")
                self.ai_logbox.see("end")
            except Exception:
                pass
        self.after(0, _append)

    def _start_ai_calibration(self):
        """Start Optuna-based calibration in a background thread."""
        if getattr(self, "ai_running", False):
            messagebox.showinfo("AI Calibration", "Calibration is already running.")
            return

        csv_path = (self.ai_exp_csv_var.get() or "").strip()
        if not csv_path:
            messagebox.showerror("AI Calibration", "Please select an experimental CSV file.")
            return
        if not os.path.isfile(csv_path):
            messagebox.showerror("AI Calibration", f"CSV file not found:\n{csv_path}")
            return

        # Gather selected parameters
        specs = []
        for row in getattr(self, "ai_param_rows", []):
            try:
                if not bool(row["var"].get()):
                    continue
                low = float(row["low"].get())
                high = float(row["high"].get())
                if low == high:
                    continue
                if low > high:
                    low, high = high, low
                specs.append(ParamSpec(path=row["path"], low=low, high=high, log=bool(row["log"]), kind=str(row.get("kind","float"))))
            except Exception:
                continue

        if not specs:
            messagebox.showerror("AI Calibration", "Please enable at least one parameter to calibrate.")
            return

        try:
            n_trials = int(float(self.ai_trials_var.get()))
        except Exception:
            n_trials = 30
        n_trials = max(1, min(500, n_trials))

        # Base params from current UI
        try:
            base_params = self._collect_params()
        except Exception as e:
            messagebox.showerror("AI Calibration", f"Failed to collect model parameters.\n{e}")
            return

        exe_path = None
        try:
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else None
            if exe_path == "":
                exe_path = None
        except Exception:
            exe_path = None

        self.ai_running = True
        try:
            self.ai_btn_start.configure(state="disabled")
        except Exception:
            pass
        try:
            self.ai_status_lbl.configure(text="Running...")
        except Exception:
            pass

        self._ai_log(f"CSV: {csv_path}")
        self._ai_log(f"Model: {base_params.get('analysis', {}).get('model_dim', 'Auto')}")
        self._ai_log(f"Trials: {n_trials}")
        self._ai_log("Parameters:")
        for s in specs:
            self._ai_log(f"  - {s.path}: [{s.low:g}, {s.high:g}] (log={s.log})")

        def _worker():
            try:
                analyzer = InverseAnalyzer(
                    base_params=base_params,
                    experimental_csv_path=csv_path,
                    param_specs=specs,
                    exe_path=exe_path,
                    results_root=os.path.join("temp_calib"),
                    log_cb=self._ai_log,
                    clean_results=bool(self.ai_clean_var.get()),
                )
                best_params, best_rmse = analyzer.run(n_trials=n_trials)
                self._ai_log("")
                self._ai_log("Best parameters:")
                for k, v in best_params.items():
                    self._ai_log(f"  {k} = {v:.6g}")
                self._ai_log(f"Best RMSE: {best_rmse:.6g}")

                def _done_ok():
                    self.ai_status_lbl.configure(text="Done")
                self.after(0, _done_ok)
            except Exception as e:
                tb = traceback.format_exc()
                self._ai_log("")
                self._ai_log("Calibration failed:")
                self._ai_log(str(e))
                self._ai_log(tb)

                def _done_fail():
                    try:
                        self.ai_status_lbl.configure(text="Failed")
                    except Exception:
                        pass
                self.after(0, _done_fail)
            finally:
                def _reset():
                    self.ai_running = False
                    try:
                        self.ai_btn_start.configure(state="normal")
                    except Exception:
                        pass
                self.after(0, _reset)

        threading.Thread(target=_worker, daemon=True).start()