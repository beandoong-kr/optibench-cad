#!/usr/bin/env python3
"""
OptiBench CAD v1.5 — Free, Zero-Dependency Local MCP Server (mcp_server.py)
===========================================================================
Implements the Model Context Protocol (MCP, JSON-RPC 2.0 over stdio) using only
the Python standard library so any MCP-compatible AI client (Codex CLI, Claude,
Cursor, or local agents) can inspect, design, physics-verify, and export optical
bench layouts at zero server cost.

Live Browser Sync:
  If `server.py` is running locally (default http://127.0.0.1:8785, override via
  OPTIBENCH_URL), every edit made through MCP is mirrored to `/api/live-scene`
  so the open browser CAD canvas updates automatically in real time.
  If `server.py` is not running, the MCP server operates in standalone in-memory
  mode and explicitly reports `"live_server_online": false`.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import copilot_engine as ce
import exporters
import physics_engine as pe
import presets as presets_mod

OPTIBENCH_URL = os.environ.get("OPTIBENCH_URL", "http://127.0.0.1:8785").rstrip("/")
PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "optibench-cad-mcp", "version": "2.1.0"}


def _export_root() -> Path:
    """Return the confined export directory for MCP file writes."""
    raw = os.environ.get("OPTIBENCH_EXPORT_DIR", "").strip()
    return (Path(raw) if raw else (Path.cwd() / "_exports")).resolve()


def _resolve_confined_export_path(raw_path: str) -> Path:
    """Resolve `raw_path` and ensure it stays strictly inside `_export_root()`."""
    root = _export_root()
    p = Path(raw_path)
    cand = (p if p.is_absolute() else (root / p)).resolve()
    if not cand.is_relative_to(root):
        raise ValueError(
            f"output_path must resolve inside confined export directory '{root}' (override via OPTIBENCH_EXPORT_DIR)."
        )
    return cand


class LiveBridge:
    """Syncs MCP scene state with the local OptiBench CAD HTTP server when running."""

    def __init__(self, base_url: str = OPTIBENCH_URL) -> None:
        self.base_url = base_url
        self.online: bool = False
        self._local_scene: Dict[str, Any] = copy.deepcopy(presets_mod.list_presets()[0])

    def get_scene(self) -> Dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/live-scene", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data.get("scene"), dict):
                    self._local_scene = data["scene"]
                    self.online = True
                    return copy.deepcopy(self._local_scene)
        except Exception:
            self.online = False
        return copy.deepcopy(self._local_scene)

    def push_scene(self, scene: Dict[str, Any], note: str = "MCP edit") -> bool:
        self._local_scene = copy.deepcopy(scene)
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/live-scene",
                data=json.dumps({"scene": scene, "updated_by": "mcp", "note": note}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                ok = resp.status == 200
                self.online = ok
                return ok
        except Exception:
            self.online = False
            return False


BRIDGE = LiveBridge()

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_presets",
        "description": "List all built-in textbook optical bench presets (id, name, description).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_live_scene",
        "description": "Return the current optical bench Scene JSON and live physics/LIDT audit summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "load_preset",
        "description": "Load one of the seven built-in textbook presets ('4f', 'oap', 'mach', 'ao', 'grating', 'etalon', 'pbs') into the live CAD canvas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Preset id or keyword ('4f', 'oap', 'mach', 'ao', 'grating', 'etalon', 'pbs')."}
            },
            "required": ["preset"],
        },
    },
    {
        "name": "run_natural_command",
        "description": "Execute an English natural-language CAD instruction (offline parser) and physics-verify the resulting optical table.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Natural-language CAD command (e.g. 'set wavelength 532 nm', 'add lens at 600,400 f=150', 'fix safety')."}
            },
            "required": ["command"],
        },
    },
    {
        "name": "apply_cad_actions",
        "description": "Apply one or more structured optical CAD actions (set_table, set_laser, add_element, update_element, auto_aim, flip_normal, delete_element, snap_standard_efl, add_steering_pair, optimize_layout, fix_safety) and immediately run full Gaussian ABCD + mechanical clearance + Alignment DOF + LIDT verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "description": "List of action objects with 'op' field.",
                    "items": {"type": "object"},
                },
                "note": {"type": "string", "description": "Short description shown in live CAD UI."},
            },
            "required": ["actions"],
        },
    },
    {
        "name": "trace_and_audit",
        "description": "Run exact vector reflection, M^2 Gaussian q-parameter ABCD propagation, clear-aperture clipping, mechanical mount/beam-edge clearance audit, standard catalog EFL check, and LIDT safety audit on the current scene.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "compute_focal_psf",
        "description": "Compute 128x128 2D-FFT focal-plane diffraction PSF metrics (Strehl ratio, RMS WFE, Airy radius, EE50/EE80) for a focusing optic in the current scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "element_id": {"type": "string", "description": "Optional id of a lens, focusing_mirror, or oap."}
            },
        },
    },
    {
        "name": "run_tolerance_analysis",
        "description": "Run deterministic per-element alignment sensitivity tornado and Monte Carlo angular/positional perturbation tolerance audit on the current scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "detector_id": {"type": "string", "description": "Optional target detector element id."},
                "sigma_angle_deg": {"type": "number", "description": "Monte Carlo angular jitter 1-sigma in deg (default: 0.02)."},
                "sigma_pos_mm": {"type": "number", "description": "Monte Carlo position jitter 1-sigma in mm (default: 0.25)."},
                "n_trials": {"type": "integer", "description": "Number of Monte Carlo trials (10..500, default: 100)."},
            },
        },
    },
    {
        "name": "analyze_polychromatic_dispersion",
        "description": "Trace a polychromatic multi-wavelength ray fan across [lambda_0 - dlam/2 .. lambda_0 + dlam/2] to compute lateral/angular chromatic dispersion, singlet focal shift, spatial chirp, pulse-front tilt (PFT), Coddington oblique astigmatism, and converging-cone filter IndWFE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bandwidth_nm": {"type": "number", "description": "Optional spectral span in nm (defaults to source bandwidth or transform-limited pulse FWHM)."},
                "n_waves": {"type": "integer", "description": "Number of spectral rays (3, 5, or 7; default 5)."},
                "detector_id": {"type": "string", "description": "Optional target detector element id."},
            },
        },
    },
    {
        "name": "optimize_layout",
        "description": "Run the deterministic fail-closed optical layout optimizer on the live bench: 'compress_gdd' (Treacy grating-pair slant separation -> 0 fs^2), 'dm_strehl' (closed-loop DM Zernike conjugation on fixed pupil -> Strehl ~1.0), 'target_beam_diameter' (2-lens relay f2 & confocal spacing), or 'beam_walk' (analytical 2-mirror kinematic beam walking into near/far targets).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "enum": ["compress_gdd", "dm_strehl", "target_beam_diameter", "beam_walk"], "description": "Optimization objective."},
                "target_dia_mm": {"type": "number", "description": "Target exit beam diameter in mm (required when goal='target_beam_diameter')."},
                "snap_efl": {"type": "boolean", "description": "Snap tuned relay focal length f2 to nearest standard metric catalog EFL (default false)."},
                "detector_id": {"type": "string", "description": "Optional target detector or focusing optic id."},
                "mirror_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2, "description": "Optional [m1_id, m2_id] steering mirror pair for goal='beam_walk'."},
                "target_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2, "description": "Optional [near_id, far_id] alignment reference targets for goal='beam_walk'."},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "export_layout",
        "description": "Export the current optical bench layout as SVG, AutoCAD R12 DXF, or BOM CSV text (optionally saving inside OPTIBENCH_EXPORT_DIR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "format": {"type": "string", "enum": ["svg", "dxf", "bom"], "description": "Export format."},
                "theme": {"type": "string", "enum": ["paper", "dark"], "description": "Theme for SVG export (default: paper)."},
                "output_path": {"type": "string", "description": "Optional filename or path confined inside OPTIBENCH_EXPORT_DIR."},
            },
            "required": ["format"],
        },
    },
]


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "list_presets":
        items = [{"id": p["id"], "name": p["name"], "description": p["description"]} for p in presets_mod.list_presets()]
        return {"presets": items}

    if name == "get_live_scene":
        sc = BRIDGE.get_scene()
        ver = ce.verify_scene_physics(sc)
        return {
            "live_server_online": BRIDGE.online,
            "scene": sc,
            "verification": {k: v for k, v in ver.items() if k != "trace"},
        }

    if name == "load_preset":
        sc = BRIDGE.get_scene()
        new_sc, log = ce.apply_actions(sc, [{"op": "load_preset", "preset": str(args.get("preset", ""))}])
        synced = BRIDGE.push_scene(new_sc, note="; ".join(log))
        ver = ce.verify_scene_physics(new_sc)
        return {"synced_to_browser": synced, "action_log": log, "verification": {k: v for k, v in ver.items() if k != "trace"}}

    if name == "run_natural_command":
        sc = BRIDGE.get_scene()
        res = ce.run_copilot(str(args.get("command", "")), sc, mode="local")
        log_lines = list(res.get("action_log") or [])
        opt_aborted = any(
            ln.startswith("Optimization failed:")
            or ln.startswith("Optimization aborted")
            or ln.startswith("Steering pair insertion aborted")
            for ln in log_lines
        )
        should_sync = bool(res.get("actions")) and (res.get("applied") is not False) and not opt_aborted
        synced = BRIDGE.push_scene(res["scene"], note=str(args.get("command", ""))[:80]) if should_sync else False
        return {
            "ok": res["ok"] and not opt_aborted,
            "committed": should_sync,
            "synced_to_browser": synced,
            "explanation": res.get("explanation"),
            "action_log": log_lines,
            "verification": res.get("verification"),
        }

    if name == "apply_cad_actions":
        sc = BRIDGE.get_scene()
        actions = list(args.get("actions") or [])
        new_sc, log = ce.apply_actions(sc, actions)
        opt_aborted = any(
            ln.startswith("Optimization failed:")
            or ln.startswith("Optimization aborted")
            or ln.startswith("Steering pair insertion aborted")
            for ln in log
        )
        if opt_aborted:
            ver = ce.verify_scene_physics(sc)
            return {
                "ok": False,
                "committed": False,
                "synced_to_browser": False,
                "action_log": log,
                "verification": {k: v for k, v in ver.items() if k != "trace"},
                "elements_count": len(sc.get("elements") or []),
            }
        synced = BRIDGE.push_scene(new_sc, note=str(args.get("note") or "MCP apply_cad_actions")[:80])
        ver = ce.verify_scene_physics(new_sc)
        return {
            "ok": True,
            "committed": True,
            "synced_to_browser": synced,
            "action_log": log,
            "verification": {k: v for k, v in ver.items() if k != "trace"},
            "elements_count": len(new_sc.get("elements") or []),
        }

    if name == "trace_and_audit":
        sc = BRIDGE.get_scene()
        ver = ce.verify_scene_physics(sc)
        return {
            "live_server_online": BRIDGE.online,
            "verification": {k: v for k, v in ver.items() if k != "trace"},
            "hits": ver["trace"].get("hits") or [],
        }

    if name == "compute_focal_psf":
        sc = BRIDGE.get_scene()
        elems = sc.get("elements") or []
        eid = args.get("element_id")
        el = next((e for e in elems if e.get("id") == eid), None) if eid else None
        if el is None:
            el = next((e for e in elems if e.get("type") in ("lens", "focusing_mirror", "oap")), None)
        if el is None:
            return {"error": "No focusing optic (lens, focusing_mirror, or oap) in scene"}
        tr = pe.trace_scene(sc)
        hit = next((h for h in (tr.get("hits") or []) if h.get("element_id") == el.get("id")), {})
        psf = pe.render_focal_psf_preview(hit, el)
        return {"element_id": el.get("id"), "label": el.get("label"), "metrics": psf["metrics"]}

    if name == "run_tolerance_analysis":
        sc = BRIDGE.get_scene()
        tol = pe.run_tolerance_analysis(
            sc,
            detector_id=args.get("detector_id"),
            sigma_angle_deg=args.get("sigma_angle_deg", 0.02),
            sigma_pos_mm=args.get("sigma_pos_mm", 0.25),
            n_trials=args.get("n_trials", 100),
            seed=args.get("seed", 42),
        )
        # Keep MCP response compact (omit raw scatter points array unless needed)
        if "monte_carlo" in tol:
            tol = copy.deepcopy(tol)
            tol["monte_carlo"].pop("samples", None)
        return {"live_server_online": BRIDGE.online, **tol}

    if name == "analyze_polychromatic_dispersion":
        sc = BRIDGE.get_scene()
        try:
            poly = pe.trace_polychromatic_fan(
                sc,
                bandwidth_nm=args.get("bandwidth_nm"),
                n_waves=args.get("n_waves", 5),
                detector_id=args.get("detector_id"),
            )
        except ValueError as exc:
            return {"error": str(exc)}
        poly_compact = {k: v for k, v in poly.items() if k != "fan_segments"}
        return {"live_server_online": BRIDGE.online, **poly_compact}

    if name == "optimize_layout":
        sc = BRIDGE.get_scene()
        try:
            snap_flag = pe.parse_bool_flag(args.get("snap_efl"), default=False)
            res = pe.optimize_scene(
                sc,
                goal=str(args.get("goal") or ""),
                target_dia_mm=args.get("target_dia_mm"),
                snap_efl=snap_flag,
                detector_id=args.get("detector_id"),
                mirror_ids=args.get("mirror_ids"),
                target_ids=args.get("target_ids"),
            )
        except ValueError as exc:
            return {"error": str(exc)}
        synced = False
        should_commit = bool(res.get("ok")) and bool(res.get("converged"))
        if should_commit:
            synced = BRIDGE.push_scene(res["scene"], note=f"MCP optimize_layout ({res.get('goal')})")
        compact = {k: v for k, v in res.items() if k not in ("scene", "trace", "psf_after")}
        return {"live_server_online": BRIDGE.online, "synced_to_browser": synced, "committed": should_commit, **compact}

    if name == "export_layout":
        fmt = str(args.get("format") or "svg").lower()
        sc = BRIDGE.get_scene()
        tr = pe.trace_scene(sc)
        if fmt == "svg":
            content = exporters.export_publication_svg(sc, tr, theme=str(args.get("theme") or "paper"), include_profile=True)
        elif fmt == "dxf":
            content = exporters.export_dxf(sc, tr)
        elif fmt == "bom":
            content = exporters.export_bom_csv(tr, sc)
        else:
            return {"error": f"Unsupported format '{fmt}'"}
        out_p = args.get("output_path")
        if out_p:
            try:
                safe_p = _resolve_confined_export_path(str(out_p))
            except ValueError as exc:
                return {"error": str(exc)}
            safe_p.parent.mkdir(parents=True, exist_ok=True)
            safe_p.write_text(content, encoding="utf-8")
            return {"format": fmt, "saved_to": str(safe_p), "bytes": len(content.encode("utf-8"))}
        return {"format": fmt, "bytes": len(content.encode("utf-8")), "preview": content[:2000]}

    return {"error": f"Unknown tool '{name}'"}


def dispatch_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            out = handle_tool_call(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                    "isError": "error" in out,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    """Line-delimited JSON-RPC 2.0 MCP stdio loop."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        reply = dispatch_rpc(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
