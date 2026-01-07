# -*- coding: utf-8 -*-
"""JGJ 145-2004 helper formulas (post-installed fastenings in concrete).

Units convention used throughout this module:
- Length: mm
- Stress: MPa (= N/mm^2)
- Force: N

This is intentionally minimal: it provides hard geometry guardrails (Clause 8)
and characteristic resistances for basic steel / concrete cone modes (Clause 6).
"""

from __future__ import annotations

import math
from typing import Tuple, Dict


class JGJ145:
    """Minimal implementation of JGJ 145-2004 checks used by this project."""

    @staticmethod
    def _as_mm2(d_nom_mm: float) -> float:
        d = max(float(d_nom_mm), 0.0)
        return math.pi * (d ** 2) / 4.0

    @staticmethod
    def _norm_type(anchor_type: str | None) -> str:
        t = str(anchor_type or "expansion").strip().lower()
        if t in ("chem", "chemical", "bonded", "adhesive", "epoxy", "rebar", "plant", "anchoring_rebar"):
            return "chemical"
        if t in ("undercut", "undercut_anchor"):
            return "undercut"
        return "expansion"

    @staticmethod
    def validate_geometry(
        h_conc: float,
        h_ef: float,
        spacing_min: float,
        edge_min: float,
        d_nom: float,
        anchor_type: str = "expansion",
    ) -> Tuple[bool, str]:
        """Hard geometry guardrails (Clause 8).

        Returns (True, "OK") if valid, else (False, reason).
        """
        h_conc = float(h_conc)
        h_ef = float(h_ef)
        spacing_min = float(spacing_min)
        edge_min = float(edge_min)
        d_nom = float(d_nom)

        a_type = JGJ145._norm_type(anchor_type)

        # Clause 8.0.1 - concrete thickness
        if h_conc < 100.0:
            return False, f"Concrete thickness {h_conc:.1f} < 100 mm (Clause 8.0.1)"

        if a_type == "chemical":
            h_req = h_ef + 2.0 * d_nom
        else:
            h_req = 1.5 * h_ef

        if h_conc < h_req:
            return False, f"Concrete thickness {h_conc:.1f} < required {h_req:.1f} mm (Clause 8.0.1)"

        # Clause 8.0.2 - spacing / edge distance
        if a_type == "chemical":
            s_req = 5.0 * d_nom
            c_req = 5.0 * d_nom
        elif a_type == "undercut":
            s_req = 8.0 * d_nom
            c_req = 10.0 * d_nom
        else:  # expansion
            s_req = 10.0 * d_nom
            c_req = 12.0 * d_nom

        if spacing_min < s_req:
            return False, f"Spacing {spacing_min:.1f} < required {s_req:.1f} mm ({a_type}) (Clause 8.0.2)"
        if edge_min < c_req:
            return False, f"Edge distance {edge_min:.1f} < required {c_req:.1f} mm ({a_type}) (Clause 8.0.2)"

        return True, "OK"

    @staticmethod
    def calc_tension_components(
        d_nom: float,
        f_stk: float,
        f_cu: float,
        h_ef: float,
        anchor_type: str = "expansion",
    ) -> Dict[str, float | str]:
        """Clause 6.1 - characteristic tension components (N).

        Returns a dict:
            - N_Rk_s: steel failure component (N)
            - N_Rk_c: concrete cone component (N)
            - Governing: 'Steel' or 'Concrete_Cone'
        """
        d_nom = float(d_nom)
        f_stk = float(f_stk)
        f_cu = float(f_cu)
        h_ef = float(h_ef)

        A_s = JGJ145._as_mm2(d_nom)

        # Clause 6.1.2 - steel
        N_Rk_s = A_s * f_stk

        # Clause 6.1.4 - concrete cone (cube strength)
        N_Rk_c = 7.0 * math.sqrt(max(f_cu, 0.0)) * (max(h_ef, 0.0) ** 1.5)

        governing = "Steel" if N_Rk_s <= N_Rk_c else "Concrete_Cone"
        return {
            "N_Rk_s": float(N_Rk_s),
            "N_Rk_c": float(N_Rk_c),
            "Governing": governing,
        }

    @staticmethod
    def calc_tension_capacity(
        d_nom: float,
        f_stk: float,
        f_cu: float,
        h_ef: float,
        anchor_type: str = "expansion",
    ) -> float:
        """Clause 6.1 - characteristic tension resistance (N)."""
        comp = JGJ145.calc_tension_components(d_nom, f_stk, f_cu, h_ef, anchor_type=anchor_type)
        return float(min(comp["N_Rk_s"], comp["N_Rk_c"]))

    @staticmethod
    def calc_shear_capacity(d_nom: float, f_stk: float) -> float:
        """Clause 6.2.2 - steel shear resistance (N): V_Rk,s = 0.5 * A_s * f_stk."""
        d_nom = float(d_nom)
        f_stk = float(f_stk)
        A_s = JGJ145._as_mm2(d_nom)
        return float(0.5 * A_s * f_stk)
