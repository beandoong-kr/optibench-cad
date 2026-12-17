#!/usr/bin/env python3
"""
OptiBench CAD v2.1.0 — Precision Optical Bench CAD Backend Server
================================================================
Zero external web-framework dependencies (Python stdlib ThreadingHTTPServer).
Default endpoint: http://127.0.0.1:8785

API Endpoints:
  GET  /                         -> static/index.html
  GET  /static/<file>            -> static assets (CSS/JS)
  GET  /api/health               -> backend health & module availability
  GET  /api/presets              -> 7 standard textbook optical bench presets
  GET  /api/live-scene           -> current live scene (with ?since=<ver> for MCP sync)
  POST /api/live-scene           -> push updated live scene (browser or MCP server)
  POST /api/copilot              -> natural-language optical design & physics verification
  POST /api/trace                -> ray-trace & Gaussian ABCD propagation (trace_scene)
  POST /api/focal-psf            -> live 128x128 2D-FFT focal-plane PSF & Strehl preview
  POST /api/tolerance            -> alignment sensitivity tornado & Monte Carlo tolerance audit
  POST /api/beam-compare         -> raw-data 8/16-bit TIFF/PNG/CSV Gaussian & annular beam comparison
  POST /api/polychromatic        -> multi-wavelength chromatic dispersion, Coddington astigmatism & PFT audit
  POST /api/optimize             -> deterministic fail-closed layout optimizer (GDD, DM Strehl, relay diameter, 2-mirror beam walk)
  POST /api/export/svg           -> publication vector SVG download
  POST /api/export/png           -> 300-DPI Matplotlib PNG download
  POST /api/export/dxf           -> AutoCAD/SolidWorks ASCII DXF download
  POST /api/export/bom           -> UTF-8 BOM CSV Bill of Materials download
"""

from __future__ import annotations

import copy
import importlib.resources as importlib_resources
import json
import mimetypes
import os
import re
import sys
import threading
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent


def _resolve_static_dir() -> Path:
    local = BASE_DIR / "static"
    if (local / "index.html").is_file():
        return local
    try:
        pkg_dir = Path(str(importlib_resources.files("optibench_cad_static")))
        if (pkg_dir / "index.html").is_file():
            return pkg_dir
    except Exception:
        pass
    return local


STATIC_DIR = _resolve_static_dir()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

HOST = os.environ.get("OPTIBENCH_HOST", "127.0.0.1")
PORT = int(os.environ.get("OPTIBENCH_PORT", "8785"))
MAX_POST_BYTES = 2 * 1024 * 1024  # 2 MiB default JSON request cap
MAX_BEAM_COMPARE_POST_BYTES = 6 * 1024 * 1024  # 6 MiB cap for base64 16-bit TIFF uploads on /api/beam-compare
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_LIVE_LOCK = threading.Lock()
_LIVE_STATE: Dict[str, Any] = {
    "version": 0,
    "scene": None,
    "updated_by": "init",
    "note": "",
}


def _ensure_live_scene() -> Dict[str, Any]:
    with _LIVE_LOCK:
        if _LIVE_STATE["scene"] is None:
            p_list = _load_presets()
            _LIVE_STATE["scene"] = copy.deepcopy(p_list[0]["scene"]) if p_list else {
                "name": "OptiBench Scene",
                "table": {"width_mm": 1200.0, "height_mm": 600.0, "grid_mm": 25.0},
                "elements": [],
            }
            _LIVE_STATE["version"] = 1
        return {
            "version": _LIVE_STATE["version"],
            "scene": copy.deepcopy(_LIVE_STATE["scene"]),
            "updated_by": _LIVE_STATE["updated_by"],
            "note": _LIVE_STATE["note"],
        }


def _set_live_scene(scene: Dict[str, Any], updated_by: str = "ui", note: str = "") -> int:
    with _LIVE_LOCK:
        _LIVE_STATE["scene"] = copy.deepcopy(scene)
        _LIVE_STATE["version"] = int(_LIVE_STATE["version"]) + 1
        _LIVE_STATE["updated_by"] = str(updated_by or "ui")
        _LIVE_STATE["note"] = str(note or "")
        return int(_LIVE_STATE["version"])


def _safe_filename(name: str, ext: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "optibench").strip()).strip("_")
    if not slug:
        slug = "optibench"
    return f"{slug[:64]}.{ext.lstrip('.')}"


def _load_presets() -> List[Dict[str, Any]]:
    import presets as presets_mod  # type: ignore

    if hasattr(presets_mod, "list_presets"):
        raw = presets_mod.list_presets()
    elif hasattr(presets_mod, "get_presets"):
        raw = presets_mod.get_presets()
    elif hasattr(presets_mod, "get_all_presets"):
        raw = presets_mod.get_all_presets()
    elif hasattr(presets_mod, "PRESETS"):
        p = presets_mod.PRESETS
        if isinstance(p, dict):
            raw = []
            for k, v in p.items():
                if callable(v):
                    v = v()
                if isinstance(v, dict) and "scene" in v:
                    raw.append({"id": k, **v})
                elif isinstance(v, dict):
                    raw.append({"id": k, "name": v.get("name", k), "description": v.get("description", ""), "scene": v})
        else:
            raw = list(p)
    else:
        raw = []

    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if callable(item):
            item = item()
        if not isinstance(item, dict):
            continue
        if "scene" in item and isinstance(item["scene"], dict):
            sc = item["scene"]
            normalized.append({
                "id": str(item.get("id") or f"preset_{idx+1}"),
                "name": str(item.get("name") or sc.get("name") or f"Preset {idx+1}"),
                "description": str(item.get("description") or sc.get("description") or ""),
                "scene": sc,
            })
        elif "elements" in item:
            normalized.append({
                "id": str(item.get("id") or f"preset_{idx+1}"),
                "name": str(item.get("name") or f"Preset {idx+1}"),
                "description": str(item.get("description") or ""),
                "scene": item,
            })
    return normalized


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds MAX_POST_BYTES."""


class CadHandler(BaseHTTPRequestHandler):
    server_version = "OptiBench-CAD/2.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # silent access log

    def _allowed_hostnames(self) -> set[str]:
        allowed = set(LOOPBACK_HOSTS)
        try:
            srv_host = str(self.server.server_address[0]).strip().lower()
            if srv_host and srv_host not in ("0.0.0.0", "::"):
                allowed.add(srv_host)
        except Exception:
            pass
        return allowed

    def _server_port(self) -> int:
        try:
            return int(self.server.server_address[1])
        except Exception:
            return PORT

    def _check_host_header(self) -> bool:
        """Protect against DNS rebinding by allowing only local/bound Host headers."""
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return True
        try:
            parsed = urllib.parse.urlsplit(f"//{host_hdr}")
            hostname = (parsed.hostname or "").lower()
        except Exception:
            hostname = ""
        if hostname not in self._allowed_hostnames():
            self._send_json({"ok": False, "error": "Forbidden Host header"}, 403)
            return False
        return True

    def _drain_small_body(self) -> None:
        """Drain tiny unread POST bodies (<= 4 KiB) before sending 403/415 to avoid Windows TCP RST races."""
        try:
            length = int((self.headers.get("Content-Length") or "0").strip())
            if 0 < length <= 4096:
                self.rfile.read(length)
        except Exception:
            pass

    def _check_post_security(self) -> bool:
        """Enforce localhost Origin, Sec-Fetch-Site, and application/json Content-Type on POST."""
        if not self._check_host_header():
            return False
        sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_site == "cross-site":
            self._drain_small_body()
            self._send_json({"ok": False, "error": "Cross-site POST requests are forbidden"}, 403)
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                self._drain_small_body()
                self._send_json({"ok": False, "error": "Null Origin POST requests are forbidden"}, 403)
                return False
            try:
                p_org = urllib.parse.urlparse(origin)
                org_host = (p_org.hostname or "").lower()
                org_port = p_org.port
            except Exception:
                org_host, org_port = "", None
            if (
                p_org.scheme not in ("http", "https")
                or org_host not in self._allowed_hostnames()
                or (org_port is not None and org_port != self._server_port())
            ):
                self._drain_small_body()
                self._send_json({"ok": False, "error": "Cross-origin POST requests are forbidden"}, 403)
                return False
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._drain_small_body()
            self._send_json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            return False
        return True

    def _send_error_json(self, exc: Exception, status: int = 500) -> None:
        if os.environ.get("OPTIBENCH_DEBUG") == "1":
            traceback.print_exc(file=sys.stderr)
        msg = "Internal server error" if status >= 500 else str(exc)
        self._send_json({"ok": False, "error": msg}, status)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = 200,
        download_name: Optional[str] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json_body(self, max_bytes: int = MAX_POST_BYTES) -> Dict[str, Any]:
        raw_len = (self.headers.get("Content-Length") or "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length > max_bytes:
            raise _PayloadTooLargeError(f"Request payload exceeds {max_bytes} byte limit")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        if not self._check_host_header():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            idx = STATIC_DIR / "index.html"
            if not idx.is_file():
                self._send_error_json(FileNotFoundError("static/index.html missing"), 500)
                return
            self._send_bytes(idx.read_bytes(), "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = urllib.parse.unquote(path[len("/static/"):]).lstrip("/\\")
            try:
                root_res = STATIC_DIR.resolve()
                target = (STATIC_DIR / rel).resolve()
                if not target.is_relative_to(root_res) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif target.suffix == ".svg":
                    ctype = "image/svg+xml; charset=utf-8"
                self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/health":
            mods = {}
            for m in ("physics_engine", "presets", "exporters", "copilot_engine", "mcp_server"):
                try:
                    __import__(m)
                    mods[m] = True
                except Exception:
                    mods[m] = False
            codex_ready = False
            try:
                import copilot_engine as _ce  # type: ignore
                codex_ready = _ce.find_codex_command() is not None
            except Exception:
                codex_ready = False
            self._send_json({
                "ok": True,
                "app": "OptiBench CAD v2.1.0",
                "version": "2.1.0",
                "port": self._server_port(),
                "modules": mods,
                "codex_cli_available": codex_ready,
            })
            return

        if path == "/api/presets":
            try:
                self._send_json({"presets": _load_presets()})
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/live-scene":
            try:
                qs = urllib.parse.parse_qs(parsed.query)
                since_raw = (qs.get("since") or [None])[0]
                snap = _ensure_live_scene()
                if since_raw is not None:
                    try:
                        since_ver = int(since_raw)
                        if snap["version"] <= since_ver:
                            self._send_json({"changed": False, "version": snap["version"]})
                            return
                    except ValueError:
                        pass
                self._send_json({"changed": True, **snap})
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._check_post_security():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        max_bytes = MAX_BEAM_COMPARE_POST_BYTES if path == "/api/beam-compare" else MAX_POST_BYTES
        try:
            body = self._read_json_body(max_bytes=max_bytes)
        except _PayloadTooLargeError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 413)
            return
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON body: {exc}"}, 400)
            return

        if path == "/api/live-scene":
            try:
                scene = body.get("scene") if isinstance(body.get("scene"), dict) else body
                if not isinstance(scene, dict) or not isinstance(scene.get("elements"), list):
                    self._send_json({"error": "Valid scene object with elements[] required"}, 400)
                    return
                ver = _set_live_scene(
                    scene,
                    updated_by=str(body.get("updated_by") or "ui"),
                    note=str(body.get("note") or ""),
                )
                self._send_json({"ok": True, "version": ver})
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/copilot":
            try:
                import copilot_engine  # type: ignore

                prompt = str(body.get("prompt") or "")
                mode = str(body.get("mode") or "local")
                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                else:
                    scene = _ensure_live_scene()["scene"]
                import physics_engine  # type: ignore
                physics_engine.validate_scene_structure_and_finiteness(scene)
                llm_cfg = body.get("llm_config") if isinstance(body.get("llm_config"), dict) else {}
                direct_acts = body.get("actions") if isinstance(body.get("actions"), list) else None
                res = copilot_engine.run_copilot(
                    prompt=prompt,
                    scene=scene,
                    mode=mode,
                    llm_config=llm_cfg,
                    direct_actions=direct_acts,
                )
                if res.get("ok") and res.get("applied", True) and res.get("actions"):
                    ver = _set_live_scene(res["scene"], updated_by="copilot", note=prompt[:80])
                    res["live_version"] = ver
                self._send_json(res, status=200 if res.get("ok") else 400)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/trace":
            try:
                import physics_engine  # type: ignore

                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                else:
                    scene = body
                physics_engine.validate_scene_structure_and_finiteness(scene)
                result = physics_engine.trace_scene(scene)
                self._send_json(result)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/focal-psf":
            try:
                import physics_engine  # type: ignore

                scene = body.get("scene")
                element_id = body.get("element_id")
                element = body.get("element")
                hit_info = body.get("hit")
                focus_types = ("lens", "focusing_mirror", "oap")

                if isinstance(scene, dict):
                    physics_engine.validate_scene_structure_and_finiteness(scene)
                    elems = scene.get("elements") or []
                    if element is None:
                        if element_id:
                            element = next((e for e in elems if e.get("id") == element_id), None)
                        if element is None:
                            element = next((e for e in elems if e.get("type") in focus_types), None)
                    trace = physics_engine.trace_scene(scene)
                    if hit_info is None and element is not None:
                        eid = element.get("id")
                        hit_info = next(
                            (h for h in (trace.get("hits") or []) if h.get("element_id") == eid and h.get("branch") == "main"),
                            None,
                        )
                        if hit_info is None:
                            hit_info = next(
                                (h for h in (trace.get("hits") or []) if h.get("element_id") == eid),
                                {},
                            )

                if element is None:
                    self._send_json({"error": "No focusing optic (lens, focusing_mirror, or oap) found in scene"}, 404)
                    return

                preview = physics_engine.render_focal_psf_preview(hit_info or {}, element)
                payload = {
                    "element_id": element.get("id"),
                    "label": element.get("label", "Focusing Optic"),
                    "png_base64": preview.get("png_base64", ""),
                    "metrics": preview.get("metrics") or {},
                    "hit": hit_info or {},
                }
                self._send_json(payload)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/tolerance":
            try:
                import physics_engine  # type: ignore

                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                else:
                    scene = _ensure_live_scene()["scene"]
                physics_engine.validate_scene_structure_and_finiteness(scene)
                res = physics_engine.run_tolerance_analysis(
                    scene,
                    detector_id=body.get("detector_id"),
                    sigma_angle_deg=body.get("sigma_angle_deg", 0.02),
                    sigma_pos_mm=body.get("sigma_pos_mm", 0.25),
                    delta_angle_deg=body.get("delta_angle_deg", 0.05),
                    delta_pos_mm=body.get("delta_pos_mm", 0.50),
                    n_trials=body.get("n_trials", 100),
                    seed=body.get("seed", 42),
                )
                if "error" in res:
                    self._send_json({"ok": False, "error": res["error"]}, 400)
                    return
                self._send_json({"ok": True, **res})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/beam-compare":
            try:
                import physics_engine  # type: ignore

                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                    physics_engine.validate_scene_structure_and_finiteness(scene)
                else:
                    scene = None
                det_id = body.get("detector_id")
                sim_dx = body.get("sim_dia_x_mm")
                sim_dy = body.get("sim_dia_y_mm")
                sim_hole = body.get("sim_hole_dia_mm")
                raw_pm = body.get("profile_mode")
                if raw_pm is None or raw_pm == "":
                    profile_mode = "gaussian"
                elif isinstance(raw_pm, str):
                    profile_mode = raw_pm.strip().lower()
                else:
                    raise ValueError("Field 'profile_mode' must be a string ('gaussian' or 'annular').")
                det_info: Dict[str, Any] = {}
                if scene is not None:
                    tr = physics_engine.trace_scene(scene, include_profile=False, include_mech=False)
                    tr_hits = tr.get("hits") or []
                    tr_segs = tr.get("segments") or []
                    els = scene.get("elements") or []
                    el_by_id = {str(e.get("id") or ""): e for e in els if isinstance(e, dict)}
                    det = physics_engine._pick_primary_detector(els, tr_hits, detector_id=det_id)
                    dh = None
                    if det is not None:
                        did = str(det.get("id") or "")
                        dh = physics_engine._find_detector_hit(tr_hits, did)
                        det_info = {"id": did, "label": str(det.get("label") or did)}
                        if dh is not None:
                            if sim_dx is None and sim_dy is None:
                                sim_dx = dh.get("beam_dia_mm")
                                sim_dy = dh.get("beam_dia_mm")
                            elif sim_dx is None:
                                sim_dx = dh.get("beam_dia_mm")
                    if sim_hole is None and profile_mode == "annular":
                        seg_by_to_hit = {s.get("to_hit_idx"): s for s in tr_segs if s.get("to_hit_idx") is not None}
                        hm_hit = None
                        if dh is not None and dh in tr_hits:
                            parent_idx, _ = physics_engine._trace_hit_ancestors(tr_segs, tr_hits)
                            cur = tr_hits.index(dh)
                            seen_a: set[int] = set()
                            while cur is not None and cur not in seen_a:
                                seen_a.add(cur)
                                in_s = seg_by_to_hit.get(cur)
                                p_idx = parent_idx[cur]
                                if in_s is not None and p_idx is not None:
                                    port = str(in_s.get("hole_port") or "")
                                    if port == "annular":
                                        hm_hit = tr_hits[p_idx]
                                        break
                                    if port == "core":
                                        # Detector is on transmitted solid central-core port -> no hole
                                        hm_hit = None
                                        sim_hole = 0.0
                                        break
                                cur = p_idx
                        else:
                            for h_cur in reversed(tr_hits):
                                if str(h_cur.get("type") or "") == "hole_mirror" and h_cur.get("status") != "BLOCKED":
                                    hm_hit = h_cur
                                    break
                        if hm_hit is not None and hm_hit.get("hole_dia_projected_mm") is not None:
                            sim_hole = float(hm_hit["hole_dia_projected_mm"])
                res = physics_engine.analyze_measured_beam_profile(
                    image_base64=body.get("image_base64"),
                    csv_text=body.get("csv_text"),
                    pixel_um=body.get("pixel_um", 5.5),
                    sim_dia_x_mm=sim_dx,
                    sim_dia_y_mm=sim_dy,
                    sample_mode=physics_engine.parse_bool_flag(body.get("sample_mode"), default=False),
                    sample_seed=body.get("sample_seed", 7),
                    profile_mode=profile_mode,
                    sim_hole_dia_mm=sim_hole,
                )
                self._send_json({"ok": True, "detector": det_info, **res})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/polychromatic":
            try:
                import physics_engine  # type: ignore

                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                else:
                    scene = _ensure_live_scene()["scene"]
                physics_engine.validate_scene_structure_and_finiteness(scene)
                res = physics_engine.trace_polychromatic_fan(
                    scene,
                    bandwidth_nm=body.get("bandwidth_nm"),
                    n_waves=body.get("n_waves", 5),
                    detector_id=body.get("detector_id"),
                )
                if "error" in res:
                    self._send_json({"ok": False, "error": res["error"]}, 400)
                    return
                self._send_json({"ok": True, **res})
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/optimize":
            try:
                import physics_engine  # type: ignore

                if "scene" in body and body["scene"] is not None:
                    if not isinstance(body["scene"], dict):
                        raise ValueError("Field 'scene' must be a JSON object.")
                    scene = body["scene"]
                else:
                    scene = _ensure_live_scene()["scene"]
                goal = body.get("goal")
                if not goal or not isinstance(goal, str):
                    raise ValueError("Missing required string field 'goal' (compress_gdd, dm_strehl, target_beam_diameter, or beam_walk).")
                snap_flag = physics_engine.parse_bool_flag(body.get("snap_efl"), default=False)
                res = physics_engine.optimize_scene(
                    scene,
                    goal=goal,
                    target_dia_mm=body.get("target_dia_mm"),
                    snap_efl=snap_flag,
                    detector_id=body.get("detector_id"),
                    mirror_ids=body.get("mirror_ids"),
                    target_ids=body.get("target_ids"),
                )
                self._send_json(res, 200)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/export/svg":
            try:
                import exporters  # type: ignore
                import physics_engine  # type: ignore

                scene = body.get("scene") if isinstance(body.get("scene"), dict) else body
                theme = str(body.get("theme") or "paper")
                include_profile = bool(body.get("include_profile", True))
                trace = physics_engine.trace_scene(scene)
                svg_out = exporters.export_publication_svg(scene, trace, theme=theme, include_profile=include_profile)
                raw = svg_out.encode("utf-8") if isinstance(svg_out, str) else bytes(svg_out)
                fname = _safe_filename(f"{scene.get('name', 'optibench')}_{theme}", "svg")
                self._send_bytes(raw, "image/svg+xml; charset=utf-8", download_name=fname)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/export/png":
            try:
                import exporters  # type: ignore
                import physics_engine  # type: ignore

                scene = body.get("scene") if isinstance(body.get("scene"), dict) else body
                theme = str(body.get("theme") or "paper")
                dpi = int(body.get("dpi") or 300)
                dpi = max(72, min(600, dpi))
                trace = physics_engine.trace_scene(scene)
                png_bytes = exporters.export_publication_png(scene, trace, theme=theme, dpi=dpi)
                fname = _safe_filename(f"{scene.get('name', 'optibench')}_{theme}_{dpi}dpi", "png")
                self._send_bytes(bytes(png_bytes), "image/png", download_name=fname)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/export/dxf":
            try:
                import exporters  # type: ignore
                import physics_engine  # type: ignore

                scene = body.get("scene") if isinstance(body.get("scene"), dict) else body
                trace = physics_engine.trace_scene(scene)
                dxf_out = exporters.export_dxf(scene, trace)
                raw = dxf_out.encode("utf-8") if isinstance(dxf_out, str) else bytes(dxf_out)
                fname = _safe_filename(scene.get("name", "optibench"), "dxf")
                self._send_bytes(raw, "application/dxf; charset=utf-8", download_name=fname)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        if path == "/api/export/bom":
            try:
                import exporters  # type: ignore
                import physics_engine  # type: ignore

                scene = body.get("scene") if isinstance(body.get("scene"), dict) else body
                trace = physics_engine.trace_scene(scene)
                csv_out = exporters.export_bom_csv(trace, scene)
                if isinstance(csv_out, str):
                    if not csv_out.startswith("\ufeff"):
                        csv_out = "\ufeff" + csv_out
                    raw = csv_out.encode("utf-8")
                else:
                    raw = bytes(csv_out)
                fname = _safe_filename(f"{scene.get('name', 'optibench')}_BOM", "csv")
                self._send_bytes(raw, "text/csv; charset=utf-8", download_name=fname)
            except Exception as exc:
                self._send_error_json(exc, 500)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="OptiBench CAD v2.1 Local Web Server")
    parser.add_argument("--host", default=HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=PORT, help="Bind port (default: 8785)")
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), CadHandler)
    print(f"[OptiBench CAD] Server listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
