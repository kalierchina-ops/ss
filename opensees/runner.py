# -*- coding: utf-8 -*-
"""OpenSees run utilities for the 3D bridge-joint model.

This module:
- Locates the OpenSees executable
- Resolves TCL_LIBRARY when available
- Runs the 3D model and returns post-processed results

Public API:
- OpenSeesNotFound
- run_opensees_case
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

from .runner_3d import run_opensees_3d


class OpenSeesNotFound(Exception):
    """Raised when OpenSees executable cannot be located."""


def _has_consecutive_duplicate_parts(p: Path) -> bool:
    parts = [str(x).lower() for x in p.parts]
    for i in range(1, len(parts)):
        if parts[i] == parts[i - 1]:
            return True
    return False


def _windows_path_guard(root: Path, results_dir: Path) -> None:
    if os.name != "nt":
        return
    if len(str(results_dir)) > 200 or _has_consecutive_duplicate_parts(root):
        raise RuntimeError(
            "Windows path issue detected. Your project path is too deep for Tcl I/O.\n\n"
            "Fix:\n"
            "  1) Extract the ZIP to a short path (example):  B:\\BridgeJoint\\\n"
            "  2) Run from that extracted folder (not from inside results).\n\n"
            f"Detected project root:\n  {root}\n"
            f"Detected results dir:\n  {results_dir}\n"
        )


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_cfg_opensees_exe(cfg_path: Path) -> Optional[Path]:
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    exe: Optional[str] = None
    if isinstance(cfg, dict):
        exe = (cfg.get("opensees") or {}).get("exe")
        if not exe:
            exe = cfg.get("opensees_exe")

    if not exe:
        return None
    return Path(str(exe)).expanduser()


def _find_opensees_exe(root: Path, exe_path: Optional[str] = None) -> Path:
    # 0) user-provided
    if exe_path:
        p = Path(exe_path).expanduser()
        if p.exists():
            return p

    # 1) config.json
    cfg_exe = _read_cfg_opensees_exe(root / "inputs" / "config.json")
    if cfg_exe and cfg_exe.exists():
        return cfg_exe

    # 2) bundled / local common locations
    candidates = [
        root / "opensees" / "OpenSees.exe",
        root / "opensees" / "bin" / "OpenSees.exe",
        root / "OpenSees" / "OpenSees.exe",
        root / "OpenSees" / "bin" / "OpenSees.exe",
        root / "bin" / "OpenSees.exe",
        root / "OpenSees.exe",
    ]
    for c in candidates:
        if c.exists():
            print(f"[OpenSees] Found: {c}")
            return c

    # 3) PATH
    which = shutil.which("OpenSees.exe") or shutil.which("OpenSees")
    if which:
        return Path(which)

    raise OpenSeesNotFound(
        "OpenSees executable not found.\n"
        "Fix options:\n"
        "  A) Put OpenSees folder in project:\n"
        "     - <project>/opensees/OpenSees.exe\n"
        "     - <project>/opensees/lib/tcl8.6/init.tcl\n"
        "  B) Or set path in inputs/config.json (opensees.exe)\n"
        "  C) Or add OpenSees to your system PATH."
    )


def _infer_opensees_root_and_tcl_library(exe: Path) -> Tuple[Path, Optional[Path]]:
    exe = exe.resolve()

    opensees_root = exe.parent
    if exe.parent.name.lower() == "bin":
        opensees_root = exe.parent.parent

    lib_root = opensees_root / "lib"
    tcl_lib: Optional[Path] = None
    if lib_root.exists():
        for cand in sorted(lib_root.glob("tcl8.6*")):
            if (cand / "init.tcl").exists():
                tcl_lib = cand
                break
        if tcl_lib is None:
            cand = lib_root / "tcl8.6"
            if (cand / "init.tcl").exists():
                tcl_lib = cand

    return opensees_root, tcl_lib


def run_opensees(
    tcl_relpath: str,
    *,
    required_outputs: Optional[list[str]] = None,
    stdout_name: str = "opensees_stdout.txt",
    stderr_name: str = "opensees_stderr.txt",
) -> None:
    """Run an OpenSees Tcl script and verify expected outputs."""
    root = project_root()
    exe = _find_opensees_exe(root)
    opensees_root, tcl_library = _infer_opensees_root_and_tcl_library(exe)

    tcl = (root / tcl_relpath).resolve()
    if not tcl.exists():
        raise FileNotFoundError(f"Tcl model not found: {tcl}")

    results_dir = (root / "results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    _windows_path_guard(root, results_dir)

    if required_outputs is None:
        required_outputs = ["curve_disp.out", "curve_load.out"]

    for fn in set(required_outputs + [stdout_name, stderr_name]):
        p = results_dir / fn
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    stdout_path = results_dir / stdout_name
    stderr_path = results_dir / stderr_name
    try:
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
    except Exception:
        pass

    env = os.environ.copy()
    env["RESULTS_DIR"] = str(results_dir)
    env["TCL_DIR"] = str((root / "tcl").resolve())
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)

    proc = subprocess.run(
        [str(exe), str(tcl)],
        cwd=str(opensees_root),
        env=env,
        capture_output=True,
        text=True,
    )

    stdout_path.write_text(proc.stdout or "", encoding="utf-8", errors="ignore")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8", errors="ignore")

    if proc.returncode != 0:
        raise RuntimeError(
            f"OpenSees failed (return code {proc.returncode}).\n\nCheck:\n  {stdout_path}\n  {stderr_path}"
        )

    missing = [
        f
        for f in required_outputs
        if not (results_dir / f).exists() or (results_dir / f).stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(
            "OpenSees ran, but required output files were not created (or empty):\n"
            + "\n".join(missing)
            + "\n\nCheck:\n  "
            + str(stdout_path)
            + "\n  "
            + str(stderr_path)
        )


def run_opensees_case(params: dict, exe_path: Optional[str] = None, results_root: str = "results") -> dict:
    """Build and run the 3D OpenSees analysis for the bridge-joint model."""

    root = project_root()
    exe = _find_opensees_exe(root, exe_path)
    opensees_root, tcl_library = _infer_opensees_root_and_tcl_library(exe)

    print(f"[OpenSees] Executable: {exe}")
    print(f"[OpenSees] Root folder: {opensees_root}")
    print(f"[OpenSees] TCL_LIBRARY: {tcl_library}")
    # SANITIZE_PARAMS_V4
    # بعض النسخ القديمة كانت تمرّر params كـ tuple (مثلاً: (params, build_info)).
    # لتفادي خطأ: 'tuple' object has no attribute 'get'، نحولها إلى dict هنا.
    if params is None:
        params = {}
    elif not isinstance(params, dict) and isinstance(params, (tuple, list)) and len(params) > 0 and isinstance(params[0], dict):
        params = params[0]



    if "analysis" not in params or params["analysis"] is None:
        params["analysis"] = {}
    params["analysis"]["model_dim"] = "3D"

    print("[OpenSees] Using 3D Analysis (ndm=3, ndf=6)")
    return run_opensees_3d(
        params=params,
        exe_path=exe,
        results_root=results_root,
        tcl_library=tcl_library,
    )
