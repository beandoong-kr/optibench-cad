#!/usr/bin/env python3
"""
OptiBench CAD v1.5 — Natural-Language Optical CAD Copilot Engine (copilot_engine.py)
====================================================================================
Translates natural-language optical bench instructions into structured, deterministic
CAD mutations, executes `physics_engine.trace_scene` immediately to verify every change
(reflection law, opaque rear-surface blocking, clear-aperture clipping, B-integral,
and LIDT safety), and runs a fail-closed Physics Verification Repair Loop for LLM backends.

Supported modes (zero external web/SDK dependencies; Python stdlib only):
  1. "local"     : Zero-cost offline natural-language parser (works with no API key)
  2. "codex_cli" : Local authenticated Codex CLI in read-only ephemeral mode
  3. "openai"    : Any OpenAI-compatible /chat/completions endpoint
                   (OpenAI API, local Ollama http://127.0.0.1:11434/v1, LM Studio, vLLM)
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import physics_engine as pe
import presets as presets_mod

_VALID_REASONING_EFFORTS = frozenset({"low", "medium", "high"})
_VALID_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_SPEC: Dict[str, Dict[str, Any]] = {
    "laser_source":      {"dia": 40.0,  "ca": 25.0,  "thick": 60.0, "f": None,  "lidt": 99.0},
    "flat_mirror":       {"dia": 50.8,  "ca": 45.0,  "thick": 9.5,  "f": None,  "lidt": 1.0},
    "d_mirror":          {"dia": 50.8,  "ca": 25.4,  "thick": 6.0,  "f": None,  "lidt": 1.0},
    "focusing_mirror":   {"dia": 50.8,  "ca": 45.0,  "thick": 10.0, "f": 500.0, "lidt": 1.0},
    "oap":               {"dia": 76.2,  "ca": 70.0,  "thick": 16.0, "f": 250.0, "lidt": 1.0},
    "deformable_mirror": {"dia": 50.0,  "ca": 44.0,  "thick": 14.0, "f": None,  "lidt": 0.8},
    "grating":           {"dia": 76.2,  "ca": 68.0,  "thick": 12.0, "f": None,  "lidt": 0.6},
    "hole_mirror":       {"dia": 50.8,  "ca": 45.0,  "thick": 9.5,  "f": None,  "lidt": 1.0},
    "lens":              {"dia": 50.8,  "ca": 45.0,  "thick": 8.0,  "f": 200.0, "lidt": 1.5},
    "prism":             {"dia": 40.0,  "ca": 34.0,  "thick": 20.0, "f": None,  "lidt": 2.0},
    "beamsplitter":      {"dia": 50.8,  "ca": 45.0,  "thick": 6.0,  "f": None,  "lidt": 0.8},
    "pbs":               {"dia": 25.4,  "ca": 22.0,  "thick": 25.4, "f": None,  "lidt": 1.0},
    "waveplate":         {"dia": 25.4,  "ca": 22.0,  "thick": 2.0,  "f": None,  "lidt": 2.0},
    "filter":            {"dia": 50.8,  "ca": 45.0,  "thick": 5.0,  "f": None,  "lidt": 0.6},
    "etalon":            {"dia": 38.1,  "ca": 32.0,  "thick": 4.0,  "f": None,  "lidt": 1.0},
    "aperture":          {"dia": 50.8,  "ca": 25.0,  "thick": 4.0,  "f": None,  "lidt": 5.0},
    "camera":            {"dia": 36.0,  "ca": 24.0,  "thick": 22.0, "f": None,  "lidt": 0.1},
    "target":            {"dia": 40.0,  "ca": 35.0,  "thick": 16.0, "f": None,  "lidt": 999.0},
    "chamber":           {"dia": 300.0, "ca": 300.0, "thick": 4.0,  "f": None,  "lidt": 99.0},
}

TYPE_ALIASES: Dict[str, str] = {
    "laser": "laser_source",
    "source": "laser_source",
    "laser_source": "laser_source",
    "mirror": "flat_mirror",
    "flat mirror": "flat_mirror",
    "flat_mirror": "flat_mirror",
    "d_mirror": "d_mirror",
    "d-mirror": "d_mirror",
    "d mirror": "d_mirror",
    "d-cut": "d_mirror",
    "dcut": "d_mirror",
    "pickoff": "d_mirror",
    "pickoff mirror": "d_mirror",
    "pbs": "pbs",
    "polarizing beamsplitter": "pbs",
    "polarizing beam splitter": "pbs",
    "waveplate": "waveplate",
    "wave plate": "waveplate",
    "qwp": "waveplate",
    "hwp": "waveplate",
    "retarder": "waveplate",
    "concave mirror": "focusing_mirror",
    "focusing mirror": "focusing_mirror",
    "spherical mirror": "focusing_mirror",
    "focusing_mirror": "focusing_mirror",
    "oap": "oap",
    "parabolic mirror": "oap",
    "dm": "deformable_mirror",
    "deformable mirror": "deformable_mirror",
    "deformable_mirror": "deformable_mirror",
    "grating": "grating",
    "diffraction grating": "grating",
    "hole mirror": "hole_mirror",
    "hole_mirror": "hole_mirror",
    "annular mirror": "hole_mirror",
    "prism": "prism",
    "dispersing prism": "prism",
    "lens": "lens",
    "objective": "lens",
    "bs": "beamsplitter",
    "beamsplitter": "beamsplitter",
    "beam splitter": "beamsplitter",
    "splitter": "beamsplitter",
    "filter": "filter",
    "window": "filter",
    "etalon": "etalon",
    "fabry-perot": "etalon",
    "fabry perot": "etalon",
    "iris": "aperture",
    "pinhole": "aperture",
    "aperture": "aperture",
    "camera": "camera",
    "cmos": "camera",
    "sensor": "camera",
    "wfs": "camera",
    "target": "target",
    "dump": "target",
    "beam dump": "target",
    "chamber": "chamber",
    "vacuum chamber": "chamber",
}


def _f(val: Any, default: float) -> float:
    """Safely convert JSON values to a finite float, treating None/bool/empty/NaN/Inf as default."""
    if val is None or val == "" or isinstance(val, bool):
        return float(default)
    try:
        v = float(val)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _is_nonfinite_raw(val: Any) -> bool:
    return pe.is_nonfinite_raw(val)


def _find_nonfinite_in_obj(obj: Any, path: str = "") -> List[str]:
    found: List[str] = []
    if _is_nonfinite_raw(obj):
        found.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            found.extend(_find_nonfinite_in_obj(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_nonfinite_in_obj(v, f"{path}[{i}]"))
    return found


def _find_element(
    elements: List[Dict[str, Any]], query: str, allow_fuzzy: bool = True
) -> Optional[Dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return None
    # 1. Exact ID match
    for el in elements:
        if str(el.get("id", "")).lower() == q:
            return el
    # 2. Exact label match
    for el in elements:
        if str(el.get("label", "")).lower() == q:
            return el
    if not allow_fuzzy:
        return None
    # 3. Substring on ID or label
    for el in elements:
        if q in str(el.get("id", "")).lower() or q in str(el.get("label", "")).lower():
            return el
    # 4. Type alias match (first matching element)
    alias_t = TYPE_ALIASES.get(q)
    if alias_t:
        for el in elements:
            if el.get("type") == alias_t:
                return el
    return None


def _unique_id(elements: List[Dict[str, Any]], prefix: str) -> str:
    used = {str(e.get("id", "")) for e in elements}
    idx = 1
    while f"{prefix}_{idx}" in used:
        idx += 1
    return f"{prefix}_{idx}"


def _incoming_dir_at_element(scene: Dict[str, Any], element_id: str) -> float:
    """Return exact incoming ray direction (deg) at `element_id` from live trace."""
    elems = scene.get("elements") or []
    target_el = next((e for e in elems if e.get("id") == element_id), None)
    trace = pe.trace_scene(scene)
    segs = trace.get("segments") or []
    hits = trace.get("hits") or []

    # 1. Match exact first hit point of this element against segment endpoints (x2, y2)
    el_hit = next((h for h in hits if h.get("element_id") == element_id and h.get("branch") == "main"), None)
    if el_hit is None:
        el_hit = next((h for h in hits if h.get("element_id") == element_id), None)
    if el_hit is not None:
        hx, hy = _f(el_hit.get("x"), 0.0), _f(el_hit.get("y"), 0.0)
        best_seg = None
        best_dist = 1e9
        for seg in segs:
            d = math.hypot(_f(seg.get("x2"), 0.0) - hx, _f(seg.get("y2"), 0.0) - hy)
            if d < best_dist:
                best_dist = d
                best_seg = seg
        if best_seg is not None and best_dist < 1.0:
            if best_seg.get("dir_deg") is not None:
                return pe.normalize_angle_deg(_f(best_seg.get("dir_deg"), 0.0))
            dx = _f(best_seg.get("x2"), 0.0) - _f(best_seg.get("x1"), 0.0)
            dy = _f(best_seg.get("y2"), 0.0) - _f(best_seg.get("y1"), 0.0)
            if math.hypot(dx, dy) > 1e-6:
                return pe.normalize_angle_deg(math.degrees(math.atan2(dy, dx)))

    # 2. Match by target_label on segments
    if target_el is not None:
        lbl = str(target_el.get("label") or "")
        for seg in segs:
            if lbl and seg.get("target_label") == lbl and seg.get("dir_deg") is not None:
                return pe.normalize_angle_deg(_f(seg.get("dir_deg"), 0.0))

    # 3. Fallback to laser source direction
    src = next((e for e in elems if e.get("type") == "laser_source"), None)
    return _f(src.get("angle_deg"), 0.0) if src else 0.0


def verify_scene_physics(scene: Dict[str, Any]) -> Dict[str, Any]:
    """Run exact ray-trace & Gaussian ABCD audit and return pass/issue report including missed detectors."""
    trace = pe.trace_scene(scene)
    hits = trace.get("hits") or []
    summary = trace.get("summary") or {}
    elems = scene.get("elements") or []
    el_by_id_ver = {str(e.get("id") or ""): e for e in elems if isinstance(e, dict) and e.get("id")}
    hit_ids = {str(h.get("element_id") or "") for h in hits}

    issues: List[str] = []
    optical_dangers = 0
    for h in hits:
        st = h.get("status", "OK")
        et = h.get("type", "")
        lbl = h.get("label") or h.get("element_id")
        if st == "BLOCKED":
            if et == "aperture":
                issues.append(f"BLOCKED aperture hit on '{lbl}' ({h.get('element_id')}) — beam struck opaque rim outside clear aperture.")
            else:
                issues.append(f"BLOCKED rear-side hit on '{lbl}' ({h.get('element_id')}) — rotate normal by 180 deg.")
        elif st == "DANGER" and not pe.is_intentional_focus_target_hit(h, el_by_id_ver.get(str(h.get("element_id") or ""))):
            optical_dangers += 1
            lidt_pct = _f(h.get("lidt_pct"), 0.0)
            ca_pct = _f(h.get("ca_fill_pct"), 0.0)
            b_rad = _f(h.get("b_integral_rad"), 0.0)
            if lidt_pct >= 100.0:
                if h.get("cw"):
                    issues.append(
                        f"DANGER CW irradiance exceeded on '{lbl}' ({h.get('element_id')}): "
                        f"{h.get('peak_irradiance_w_cm2', 0):.3g} W/cm^2 ({lidt_pct:.1f}% of CW limit)."
                    )
                else:
                    issues.append(
                        f"DANGER LIDT exceeded on '{lbl}' ({h.get('element_id')}): "
                        f"{h.get('peak_fluence_j_cm2', 0):.3g} J/cm^2 ({lidt_pct:.1f}% of LIDT)."
                    )
            elif ca_pct >= 125.0:
                issues.append(
                    f"DANGER Clear-aperture clipping on '{lbl}' ({h.get('element_id')}): "
                    f"effective footprint fills {ca_pct:.1f}% of clear aperture."
                )
            elif b_rad >= 3.0:
                issues.append(
                    f"DANGER High nonlinear B-integral on '{lbl}' ({h.get('element_id')}): "
                    f"cumulative B = {b_rad:.2f} rad (>= 3 rad self-focusing regime)."
                )
            else:
                notes = "; ".join(h.get("notes") or []) or "Optical danger threshold exceeded."
                issues.append(f"DANGER on '{lbl}' ({h.get('element_id')}): {notes}")
        elif st == "WARN":
            notes = "; ".join(h.get("notes") or [])
            issues.append(f"WARN on '{lbl}' ({h.get('element_id')}): {notes}")

    # Detect retro-reflection (ray bouncing back onto an already-visited optic on the same branch),
    # exempting intentional polarization-switched double-pass isolator hits (PBS + QWP)
    seen_by_branch: Dict[str, List[Tuple[str, str, str]]] = {}
    retro_source_mirrors: List[str] = []
    for h in hits:
        br = str(h.get("branch") or "main")
        eid = str(h.get("element_id") or "")
        etype = str(h.get("type") or "")
        pol_l = str(h.get("pol_label") or "P")
        seq = seen_by_branch.setdefault(br, [])
        prev_match = next((item for item in seq if item[0] == eid), None)
        if eid and prev_match is not None:
            if etype in ("waveplate", "pbs") and prev_match[2] != pol_l:
                continue
            prev_id = seq[-1][0] if seq else ""
            if prev_id and prev_id != eid and prev_id not in retro_source_mirrors:
                retro_source_mirrors.append(prev_id)
                issues.append(
                    f"RETRO-REFLECTION detected: beam bounced from '{prev_id}' back onto already-visited '{eid}' — check angle of '{prev_id}' with auto_aim."
                )
        elif eid:
            seq.append((eid, etype, pol_l))

    # Detect unhit detectors (camera / target) and unhit inline optics (missed beam alignment!)
    unhit_detectors: List[str] = []
    unhit_optics: List[str] = []
    has_source = any(e.get("type") == "laser_source" for e in elems)
    if has_source:
        for el in elems:
            eid = str(el.get("id") or "")
            et = str(el.get("type") or "")
            lbl = str(el.get("label") or eid)
            if eid in hit_ids:
                continue
            if et in ("camera", "target"):
                unhit_detectors.append(eid)
                issues.append(f"MISSED detector '{lbl}' ({eid}) received 0 rays — check upstream mirror angles with auto_aim.")
            elif et in ("lens", "aperture", "beamsplitter", "pbs", "waveplate", "oap", "focusing_mirror", "flat_mirror", "d_mirror", "deformable_mirror", "grating", "prism", "hole_mirror", "etalon", "filter"):
                unhit_optics.append(eid)
                issues.append(f"MISSED optic '{lbl}' ({eid}) received 0 rays.")

    # Mechanical mount collisions, passing beam-edge clearances, ghost hazards, and non-standard catalog EFLs
    mech = trace.get("mechanical_audit") or {}
    mount_collisions = mech.get("mount_collisions") or []
    beam_clearances = mech.get("beam_clearances") or []
    nonstandard_efl = mech.get("nonstandard_efl") or []
    ghost_hazards = mech.get("ghost_hazards") or []
    alignment_dof = mech.get("alignment_dof") or []

    mount_coll_cnt = 0
    for c in mount_collisions:
        if c.get("severity") == "COLLISION":
            mount_coll_cnt += 1
            issues.append(
                f"MOUNT COLLISION between '{c['a_label']}' ({c['a_id']}) and '{c['b_label']}' ({c['b_id']}): "
                f"physical overlap {-float(c['gap_mm']):.1f} mm."
            )
        else:
            issues.append(
                f"TIGHT MOUNT spacing between '{c['a_label']}' ({c['a_id']}) and '{c['b_label']}' ({c['b_id']}): "
                f"{float(c['gap_mm']):.1f} mm gap (< 8 mm)."
            )

    beam_clip_cnt = 0
    for b in beam_clearances:
        if b.get("severity") == "CLIP":
            beam_clip_cnt += 1
            issues.append(
                f"BEAM EDGE CLIP near '{b['element_label']}' ({b['element_id']}): "
                f"clearance {float(b['clearance_mm']):.2f} mm (beam radius w={float(b['beam_radius_mm']):.2f} mm)."
            )
        else:
            issues.append(
                f"TIGHT BEAM CLEARANCE near '{b['element_label']}' ({b['element_id']}): "
                f"{float(b['clearance_mm']):.2f} mm edge gap (< 5 mm)."
            )

    ghost_danger_cnt = 0
    for g in ghost_hazards:
        issues.append(f"GHOST {g['severity']}: {g['message']}")
        if g.get("severity") == "DANGER":
            ghost_danger_cnt += 1

    if _f(summary.get("max_b_integral_rad"), 0.0) >= 3.0 and not any("High nonlinear B-integral" in iss for iss in issues):
        optical_dangers += 1
        issues.append(
            f"DANGER High nonlinear B-integral along beam path: max B = {_f(summary.get('max_b_integral_rad'), 0.0):.2f} rad "
            f"(>= 3 rad self-focusing regime)."
        )

    passed = (
        int(summary.get("blocked_count", 0)) == 0
        and optical_dangers == 0
        and ghost_danger_cnt == 0
        and len(unhit_detectors) == 0
        and mount_coll_cnt == 0
        and beam_clip_cnt == 0
    )
    return {
        "passed": passed,
        "blocked_count": int(summary.get("blocked_count", 0)),
        "optical_danger_count": optical_dangers,
        "warnings_count": int(summary.get("warnings_count", 0)),
        "unhit_detectors": unhit_detectors,
        "unhit_optics": unhit_optics,
        "retro_mirrors": retro_source_mirrors,
        "mount_collision_count": mount_coll_cnt,
        "tight_mount_count": int(summary.get("tight_mount_count", 0)),
        "beam_clearance_count": len(beam_clearances),
        "nonstandard_efl_count": len(nonstandard_efl),
        "ghost_hazard_count": len(ghost_hazards),
        "alignment_dof_issue_count": int(summary.get("alignment_dof_issue_count", 0)),
        "camera_undersampled_count": int(summary.get("camera_undersampled_count", 0)),
        "mount_collisions": mount_collisions,
        "beam_clearances": beam_clearances,
        "nonstandard_efl": nonstandard_efl,
        "ghost_hazards": ghost_hazards,
        "alignment_dof": alignment_dof,
        "total_opl_mm": summary.get("total_opl_mm", 0.0),
        "min_waist_um": summary.get("min_waist_um", 0.0),
        "max_intensity_w_cm2": summary.get("max_intensity_w_cm2", 0.0),
        "max_a0": summary.get("max_a0", 0.0),
        "total_gdd_fs2": summary.get("total_gdd_fs2", 0.0),
        "output_pulse_fs": summary.get("output_pulse_fs", 0.0),
        "max_b_integral_rad": summary.get("max_b_integral_rad", 0.0),
        "issues": issues,
        "trace": trace,
    }


def _fmt_pulse_duration(tau_fs: float) -> str:
    if tau_fs >= 1.0e6:
        return f"{tau_fs / 1.0e6:.2f} ns"
    if tau_fs >= 1.0e4:
        return f"{tau_fs / 1.0e3:.2f} ps"
    return f"{tau_fs:.1f} fs"


def _format_telemetry_line(ver: Dict[str, Any]) -> str:
    """Format a concise solver-verified telemetry line for audit & post-action transparency."""
    tr_sum = (ver.get("trace") or {}).get("summary") or {}
    opl = _f(tr_sum.get("total_opl_mm"), 0.0)
    min_d_um = 2.0 * _f(tr_sum.get("min_waist_um"), 0.0)
    gdd = _f(tr_sum.get("total_gdd_fs2"), 0.0)
    t_in = _f(tr_sum.get("initial_pulse_fs"), 0.0)
    t_out = _f(tr_sum.get("output_pulse_fs"), 0.0)
    b_max = _f(tr_sum.get("max_b_integral_rad"), 0.0)
    is_cw = bool(tr_sum.get("cw"))
    tau_part = "CW" if is_cw else f"{_fmt_pulse_duration(t_in)}->{_fmt_pulse_duration(t_out)}"
    return (
        f"Verified: OPL={opl:.1f} mm | Min 2w0={min_d_um:.1f} um | "
        f"GDD={gdd:+.1f} fs^2 | Pulse={tau_part} | Max B={b_max:.3f} rad"
    )


def _build_contextual_options(scene: Dict[str, Any], ver: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build helpful clickable engineering choices whenever issues or clear refinements exist."""
    opts: List[Dict[str, Any]] = []
    elems = scene.get("elements") or []
    hits = ver.get("trace", {}).get("hits") or []

    # 1. If a mirror is hit and downstream detectors are missed, offer one-click auto-aim
    #    on the farthest forward-path mirror (never a retro-reflected return bounce!).
    if ver.get("unhit_detectors"):
        unique_hit_mirrors: List[str] = []
        seen_ids: set[str] = set()
        for h in hits:
            eid = str(h.get("element_id") or "")
            if not eid:
                continue
            if eid in seen_ids:
                break  # stop before retro-reflected return bounces
            seen_ids.add(eid)
            if h.get("type") in pe.REFLECTIVE_TYPES:
                unique_hit_mirrors.append(eid)

        retro_mirrors = ver.get("retro_mirrors") or []
        missed_targets = ver.get("unhit_optics", []) + ver.get("unhit_detectors", [])
        target_mirror = retro_mirrors[0] if retro_mirrors else (unique_hit_mirrors[-1] if unique_hit_mirrors else "")
        if target_mirror and missed_targets:
            next_t = missed_targets[0]
            opts.append({
                "label": f"Auto-aim '{target_mirror}' -> '{next_t}'",
                "actions": [{"op": "auto_aim", "mirror": target_mirror, "aim_at": next_t}],
            })
            opts.append({
                "label": "Explain misalignment & suggest 2 layout options",
                "prompt": f"Explain why '{next_t}' is missed after '{target_mirror}' and give me 2-3 clickable design options before making further changes.",
            })

    # 2. Spectral filter / etalon tilt or converging-cone warnings -> targeted optical actions
    for h in hits:
        fa = h.get("filter_audit")
        if not isinstance(fa, dict):
            continue
        eid = str(h.get("element_id") or "")
        if fa.get("warn_tilt") and eid:
            opts.append({
                "label": f"Reset '{eid}' tilt to 0 deg (remove {fa['blueshift_nm']:+.2f} nm blueshift)",
                "actions": [{"op": "update_element", "target": eid, "angle_deg": 0.0}],
            })
            break
        if fa.get("warn_cone") and eid:
            opts.append({
                "label": f"Move '{eid}' to collimated section (avoid f/{fa['f_number_loc']:.0f} cone broadening)",
                "prompt": f"Explain why '{eid}' suffers cone broadening at f/{fa['f_number_loc']:.1f} and propose 2 clickable ways to relocate it to a collimated section.",
            })
            break

    # 3. Only offer fix_safety when fixable optical/mechanical safety issues actually exist
    has_fixable_safety = (
        ver.get("blocked_count", 0) > 0
        or ver.get("optical_danger_count", 0) > 0
        or ver.get("mount_collision_count", 0) > 0
        or any(
            h.get("status") == "WARN" and (_f(h.get("ca_fill_pct"), 0.0) > 85.0 or _f(h.get("lidt_pct"), 0.0) >= 50.0)
            for h in hits
        )
    )
    if has_fixable_safety:
        opts.append({
            "label": "Auto-fix safety / LIDT / blocked optics / collisions",
            "actions": [{"op": "fix_safety"}],
        })

    nonstd = ver.get("nonstandard_efl") or []
    if nonstd:
        first_ns = nonstd[0]
        sign_p = "+" if float(first_ns["delta_pct"]) >= 0 else ""
        if len(nonstd) == 1:
            opts.append({
                "label": f"Snap '{first_ns['id']}' to standard f={first_ns['nearest_mm']:g} mm ({sign_p}{first_ns['delta_pct']:.1f}%)",
                "actions": [{"op": "snap_standard_efl", "target": first_ns["id"], "reposition": True}],
            })
        else:
            opts.append({
                "label": f"Snap all {len(nonstd)} non-standard lenses to catalog EFL",
                "actions": [{"op": "snap_standard_efl", "target": "all", "reposition": True}],
            })

    dof_rows = ver.get("alignment_dof") or []
    under_dof = [r for r in dof_rows if r.get("status") == "UNDERDETERMINED"]
    if under_dof:
        opts.append({
            "label": f"Insert 2-mirror steering pair (M1+M2) before '{under_dof[0]['element_id']}'",
            "actions": [{"op": "add_steering_pair"}],
        })

    if (
        ver.get("mount_collision_count", 0) > 0
        or ver.get("tight_mount_count", 0) > 0
        or ver.get("beam_clearance_count", 0) > 0
    ):
        opts.append({
            "label": "Explain tight mounts / clearances & suggest spacing fixes",
            "prompt": "Explain all mechanical mount collisions or tight clearances in this layout and propose 2-3 clickable spacing options.",
        })

    if len(opts) < 2:
        if any(e.get("type") in ("lens", "focusing_mirror", "oap") for e in elems):
            opts.append({"label": "Audit dispersion, B-integral & 2D FFT PSF", "prompt": "check dispersion"})
            opts.append({
                "label": "Suggest compact layout or beam-size options",
                "prompt": "Explain current beam waist, GDD, and footprint trade-offs and propose 2-3 clickable optimization options without modifying the bench yet.",
            })
        else:
            opts.append({"label": "Audit dispersion, B-integral & clearances", "prompt": "check dispersion"})
            opts.append({
                "label": "Analyze beam splitting & propose 2 refinements",
                "prompt": "Explain the current optical path, dispersion, and beam-splitting trade-offs and propose 2-3 clickable design refinements.",
            })
    return opts[:3]


def apply_actions(scene: Dict[str, Any], actions: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    """Deterministically apply a list of structured CAD actions to a deep-copied scene."""
    sc = copy.deepcopy(scene)
    sc.setdefault("table", {"width_mm": 1200.0, "height_mm": 600.0, "grid_mm": 25.0})
    sc.setdefault("elements", [])
    log: List[str] = []

    for act in actions:
        if not isinstance(act, dict):
            continue
        op = str(act.get("op") or act.get("action") or "").strip().lower()
        elems = sc["elements"]

        if op == "load_preset":
            q = str(act.get("preset") or act.get("id") or "").strip().lower()
            all_p = presets_mod.list_presets()
            chosen = None
            for p in all_p:
                if q in p["id"].lower() or q in p["name"].lower():
                    chosen = p
                    break
            if chosen is None and all_p:
                if "4f" in q or "relay" in q or "filter" in q:
                    chosen = all_p[0]
                elif "oap" in q or "ultra" in q or "parab" in q:
                    chosen = all_p[1]
                elif "mach" in q or "interfer" in q or "mz" in q:
                    chosen = all_p[2]
                elif "ao" in q or "adapt" in q or "dm" in q:
                    chosen = all_p[3]
                elif ("grating" in q or "compress" in q or "dispers" in q) and len(all_p) > 4:
                    chosen = all_p[4]
                elif ("hole" in q or "annular" in q or "etalon" in q or "prism" in q) and len(all_p) > 5:
                    chosen = all_p[5]
                elif ("pbs" in q or "polar" in q or "isolator" in q or "qwp" in q or "dcut" in q or "d-cut" in q) and len(all_p) > 6:
                    chosen = all_p[6]
            if chosen is not None:
                sc = copy.deepcopy(chosen)
                log.append(f"Loaded preset '{chosen['name']}'")
            else:
                log.append(f"Preset '{q}' not found")

        elif op == "set_table":
            tbl = sc["table"]
            if "width_mm" in act:
                tbl["width_mm"] = max(200.0, float(act["width_mm"]))
            if "height_mm" in act:
                tbl["height_mm"] = max(200.0, float(act["height_mm"]))
            if "grid_mm" in act:
                tbl["grid_mm"] = max(5.0, float(act["grid_mm"]))
            if "hotspot_factor" in act and act["hotspot_factor"] is not None:
                tbl["hotspot_factor"] = float(min(10.0, max(1.0, float(act["hotspot_factor"]))))
            if "lidt_mode" in act and act["lidt_mode"] is not None:
                tbl["lidt_mode"] = pe.normalize_lidt_mode(act["lidt_mode"])
            if "s_on_1_factor" in act and act["s_on_1_factor"] is not None:
                tbl["s_on_1_factor"] = float(min(1.0, max(0.1, float(act["s_on_1_factor"]))))
            log.append(
                f"Table set to {tbl['width_mm']:g} x {tbl['height_mm']:g} mm "
                f"(grid {tbl['grid_mm']:g} mm, hotspot {tbl.get('hotspot_factor', 1.0):g}x, {tbl.get('lidt_mode', '1-on-1')})"
            )

        elif op == "set_laser":
            src = next((e for e in elems if e.get("type") == "laser_source"), None)
            if src is None:
                log.append("No laser_source element found in scene")
                continue
            p = src.setdefault("params", {})
            changed = []
            has_pulse_spec = (
                (act.get("energy_mj") is not None and _f(act.get("energy_mj"), 0.0) > 0.0)
                or (act.get("pulse_fs") is not None and _f(act.get("pulse_fs"), 0.0) > 0.0)
            )
            explicit_cw = act.get("cw")
            if explicit_cw is None and isinstance(act.get("params"), dict) and act["params"].get("cw") is not None:
                explicit_cw = act["params"]["cw"]

            if act.get("power_mw") is not None and explicit_cw is not False and not has_pulse_spec:
                pw_mw = max(_f(act.get("power_mw"), 1.0), 1e-6)
                p["power_mw"] = pw_mw
                p["cw"] = True
                p["rep_hz"] = 0.0
                p["pulse_fs"] = 1.0e9
                p["energy_mj"] = 0.0
                changed.append(f"CW power={pw_mw:g} mW")
            elif act.get("power_mw") is not None:
                pw_mw = max(_f(act.get("power_mw"), 1.0), 1e-6)
                p["power_mw"] = pw_mw
                changed.append(f"avg power={pw_mw:g} mW")

            for k in ("wavelength_nm", "bandwidth_nm", "energy_mj", "pulse_fs", "w0_mm", "z0_mm", "m2", "rep_hz", "initial_gdd_fs2"):
                if k in act and act[k] is not None:
                    p[k] = _f(act[k], p.get(k, 1.0) or 1.0)
                    changed.append(f"{k}={p[k]:g}")
            if explicit_cw is not None:
                p["cw"] = bool(explicit_cw)
                changed.append(f"cw={p['cw']}")
            elif has_pulse_spec:
                p["cw"] = False
            if "angle_deg" in act and act["angle_deg"] is not None:
                src["angle_deg"] = pe.normalize_angle_deg(_f(act["angle_deg"], 0.0))
                changed.append(f"angle={src['angle_deg']:g} deg")
            if act.get("polarization"):
                p["polarization"] = str(act["polarization"]).strip().upper()
                changed.append(f"pol={p['polarization']}")
            if act.get("label"):
                src["label"] = str(act["label"])
                changed.append(f"label='{src['label']}'")
            if act.get("part_hint"):
                p["part_hint"] = str(act["part_hint"])
                changed.append(f"part='{p['part_hint']}'")
            if isinstance(act.get("params"), dict):
                for pk, pv in act["params"].items():
                    if pv is None:
                        continue
                    p[pk] = pv
                    changed.append(f"{pk}={pv}")
            log.append(f"Updated laser '{src['id']}': {', '.join(changed) or 'no changes'}")

        elif op == "add_element":
            raw_t = str(act.get("type") or "flat_mirror").strip().lower()
            etype = TYPE_ALIASES.get(raw_t, raw_t)
            if etype not in DEFAULT_SPEC:
                log.append(f"Unknown element type '{raw_t}'")
                continue
            spec = DEFAULT_SPEC[etype]
            eid = str(act.get("id") or _unique_id(elems, etype[:4]))
            tbl = sc["table"]
            x = _f(act.get("x"), tbl["width_mm"] * 0.5)
            y = _f(act.get("y"), tbl["height_mm"] * 0.5)
            ang = _f(act.get("angle_deg"), 135.0 if etype in pe.REFLECTIVE_TYPES else 0.0)
            fl_raw = act.get("focal_length_mm") if act.get("focal_length_mm") is not None else spec["f"]
            fl = _f(fl_raw, 0.0) if fl_raw is not None else None
            raw_p = act.get("params")
            if raw_p is not None and not isinstance(raw_p, dict):
                raise ValueError("Field 'params' in add_element must be a dict.")
            params = {k: v for k, v in (raw_p or {}).items() if v is not None}
            if etype == "beamsplitter":
                r_pct = _f(params.get("R_pct") if params.get("R_pct") is not None else act.get("R_pct"), 50.0)
                params["R_pct"] = r_pct
                params["T_pct"] = _f(params.get("T_pct"), max(0.0, 100.0 - r_pct))
            elif etype == "pbs":
                params.setdefault("T_p_pct", 98.0)
                params.setdefault("R_s_pct", 99.5)
                params.setdefault("extinction_ratio", 1000.0)
                params.setdefault("material", "bk7")
            elif etype == "waveplate":
                ret_default = "hwp" if "hwp" in raw_t else "qwp"
                params.setdefault("retarder", ret_default)
                params.setdefault("fast_axis_deg", 22.5 if ret_default == "hwp" else 45.0)
                params.setdefault("transmission_pct", 99.5)
                params.setdefault("material", "fused_silica")
            elif etype == "d_mirror":
                params.setdefault("reflectivity_pct", 99.5)
                params.setdefault("cut_fraction", 0.5)
                params.setdefault("cut_side", 1)
            elif etype == "oap":
                params.setdefault("efl_mm", fl or 250.0)
                params.setdefault("oaa_deg", 90.0)
                params.setdefault("deflect_sign", -1)
            elif etype == "grating":
                params.setdefault("groove_density_lpmm", _f(act.get("groove_density_lpmm"), 1200.0))
                params.setdefault("order", int(round(_f(act.get("order"), 1))))
                params.setdefault("reflectivity_pct", 92.0)
            elif etype == "prism":
                params.setdefault("apex_deg", _f(act.get("apex_deg"), 60.0))
                params.setdefault("material", str(act.get("material") or "fused_silica"))
                params.setdefault("deflect_sign", int(round(_f(act.get("deflect_sign"), -1))))
            elif etype == "hole_mirror":
                params.setdefault("hole_dia_mm", _f(act.get("hole_dia_mm"), 10.0))
                params.setdefault("reflectivity_pct", 99.5)
            elif etype == "etalon":
                params.setdefault("thickness_um", _f(act.get("thickness_um"), 75.0))
                params.setdefault("n_eff", _f(act.get("n_eff"), 1.46))
                params.setdefault("reflectivity_pct", _f(act.get("reflectivity_pct"), 92.0))
                params.setdefault("material", str(act.get("material") or "fused_silica"))
            el = {
                "id": eid,
                "type": etype,
                "label": str(act.get("label") or f"{etype.replace('_', ' ').title()} ({eid})"),
                "x": round(x, 3),
                "y": round(y, 3),
                "angle_deg": round(pe.normalize_angle_deg(ang), 3),
                "diameter_mm": _f(act.get("diameter_mm"), spec["dia"]),
                "clear_aperture_mm": _f(act.get("clear_aperture_mm"), spec["ca"]),
                "thickness_mm": _f(act.get("thickness_mm"), spec["thick"]),
                "focal_length_mm": fl,
                "lidt_j_cm2": _f(act.get("lidt_j_cm2"), spec["lidt"]),
                "params": params,
            }
            elems.append(el)
            log.append(f"Added {etype} '{el['label']}' (id={eid}) at ({el['x']:g}, {el['y']:g}) mm")

        elif op == "update_element":
            target_q = str(act.get("target") or act.get("id") or "")
            el = _find_element(elems, target_q)
            if el is None:
                log.append(f"Element '{target_q}' not found")
                continue
            changed = []
            for k in ("x", "y", "angle_deg", "diameter_mm", "clear_aperture_mm", "thickness_mm", "focal_length_mm", "lidt_j_cm2"):
                if k in act and act[k] is not None:
                    val = _f(act[k], el.get(k) or 0.0)
                    if k == "angle_deg":
                        val = pe.normalize_angle_deg(val)
                    el[k] = round(val, 4)
                    changed.append(f"{k}={el[k]:g}")
            if act.get("dx") is not None:
                el["x"] = round(_f(el.get("x"), 0.0) + _f(act["dx"], 0.0), 4)
                changed.append(f"x={el['x']:g}")
            if act.get("dy") is not None:
                el["y"] = round(_f(el.get("y"), 0.0) + _f(act["dy"], 0.0), 4)
                changed.append(f"y={el['y']:g}")
            if act.get("polarization"):
                p = el.setdefault("params", {})
                p["polarization"] = str(act["polarization"]).strip().upper()
                changed.append(f"pol={p['polarization']}")
            if act.get("label"):
                el["label"] = str(act["label"])
                changed.append(f"label='{el['label']}'")
            raw_up = act.get("params")
            if raw_up is not None and not isinstance(raw_up, dict):
                raise ValueError("Field 'params' in update_element must be a dict.")
            if isinstance(raw_up, dict):
                p = el.setdefault("params", {})
                for pk, pv in raw_up.items():
                    if pv is None:
                        if pk == "pulse_fs":
                            p[pk] = 1.0e9
                            changed.append("pulse_fs=1e9 (CW)")
                        continue
                    p[pk] = pv
                    changed.append(f"{pk}={pv}")
            log.append(f"Updated '{el['id']}': {', '.join(changed) or 'no changes'}")

        elif op == "flip_normal":
            el = _find_element(elems, str(act.get("target") or act.get("id") or ""))
            if el is None:
                log.append("Target element not found for flip_normal")
                continue
            el["angle_deg"] = round(pe.normalize_angle_deg(float(el.get("angle_deg", 0.0)) + 180.0), 3)
            log.append(f"Flipped '{el['id']}' normal to {el['angle_deg']:g} deg")

        elif op == "auto_aim":
            src_el = _find_element(elems, str(act.get("mirror") or act.get("target") or act.get("id") or ""))
            dst_el = _find_element(elems, str(act.get("aim_at") or act.get("to") or ""))
            if src_el is None or dst_el is None:
                log.append("auto_aim requires valid 'mirror' and 'aim_at' elements")
                continue
            inc = _incoming_dir_at_element(sc, src_el["id"])
            new_ang = pe.compute_auto_aim_angle(inc, float(src_el["x"]), float(src_el["y"]), float(dst_el["x"]), float(dst_el["y"]))
            src_el["angle_deg"] = round(new_ang, 3)
            log.append(f"Auto-aimed '{src_el['id']}' -> '{dst_el['id']}' (angle={src_el['angle_deg']:g} deg)")

        elif op == "delete_element":
            el = _find_element(elems, str(act.get("target") or act.get("id") or ""), allow_fuzzy=False)
            if el is None:
                log.append("Target element not found for deletion (exact id or label required)")
                continue
            elems[:] = [e for e in elems if e.get("id") != el.get("id")]
            log.append(f"Deleted element '{el['id']}' ({el.get('label', '')})")

        elif op == "fix_safety":
            ver = verify_scene_physics(sc)
            fixed = 0
            unfixable_alerts = 0
            for h in ver["trace"].get("hits") or []:
                el = _find_element(elems, str(h.get("element_id") or ""))
                if el is None:
                    continue
                if h.get("status") == "BLOCKED":
                    el["angle_deg"] = round(pe.normalize_angle_deg(float(el.get("angle_deg", 0.0)) + 180.0), 3)
                    log.append(f"Auto-fixed BLOCKED rear hit on '{el['id']}' by flipping normal +180 deg")
                    fixed += 1
                elif h.get("status") == "WARN" and float(h.get("ca_fill_pct", 0.0)) > 85.0:
                    need_ca = round(float(h.get("beam_dia_mm", 20.0)) * 1.45, 1)
                    el["clear_aperture_mm"] = max(float(el.get("clear_aperture_mm", 25.0)), need_ca)
                    el["diameter_mm"] = max(float(el.get("diameter_mm", 30.0)), round(need_ca + 6.0, 1))
                    log.append(f"Auto-widened '{el['id']}' clear aperture to {el['clear_aperture_mm']:g} mm")
                    fixed += 1
                elif h.get("status") == "DANGER" and not pe.is_intentional_focus_target_hit(h, el):
                    if _f(h.get("ca_fill_pct"), 0.0) >= 125.0:
                        need_ca = round(_f(h.get("beam_dia_mm"), 20.0) * 1.45, 1)
                        el["clear_aperture_mm"] = max(_f(el.get("clear_aperture_mm"), 25.0), need_ca)
                        el["diameter_mm"] = max(_f(el.get("diameter_mm"), 30.0), round(need_ca + 6.0, 1))
                        log.append(f"Auto-widened '{el['id']}' clear aperture to {el['clear_aperture_mm']:g} mm")
                        fixed += 1
                    if _f(h.get("lidt_pct"), 0.0) >= 100.0:
                        unfixable_alerts += 1
                        log.append(
                            f"LIDT alert on '{el['id']}' ({_f(h.get('lidt_pct'), 0.0):.1f}% of spec) left intact — "
                            f"do not alter LIDT rating to silence alarms; expand beam diameter, reduce laser energy/power, "
                            f"or replace with a physically higher-LIDT optic."
                        )
                    if _f(h.get("b_integral_rad"), 0.0) >= 3.0:
                        unfixable_alerts += 1
                        log.append(
                            f"High B-integral ({_f(h.get('b_integral_rad'), 0.0):.2f} rad) on '{el['id']}' — "
                            f"use a thinner/pellicle optic, vacuum beam path, larger beam waist, or stretched pulse."
                        )

            # Also separate physically colliding mounts (gap < 0)
            tbl_w = _f(sc["table"].get("width_mm"), 1200.0)
            tbl_h = _f(sc["table"].get("height_mm"), 600.0)
            for c in ver.get("mount_collisions") or []:
                if c.get("severity") != "COLLISION":
                    continue
                ea = _find_element(elems, str(c.get("a_id") or ""))
                eb = _find_element(elems, str(c.get("b_id") or ""))
                if ea is None or eb is None:
                    continue
                dx = _f(eb.get("x"), 0.0) - _f(ea.get("x"), 0.0)
                dy = _f(eb.get("y"), 0.0) - _f(ea.get("y"), 0.0)
                dlen = math.hypot(dx, dy)
                ux, uy = (dx / dlen, dy / dlen) if dlen > 1e-4 else (1.0, 0.0)
                shift = abs(_f(c.get("gap_mm"), 0.0)) + 12.0
                eb["x"] = round(min(max(_f(eb.get("x"), 0.0) + ux * shift, 20.0), tbl_w - 20.0), 2)
                eb["y"] = round(min(max(_f(eb.get("y"), 0.0) + uy * shift, 20.0), tbl_h - 20.0), 2)
                log.append(f"Separated colliding '{eb['id']}' from '{ea['id']}' by {shift:.1f} mm to ({eb['x']:g}, {eb['y']:g})")
                fixed += 1

            if _f(ver.get("max_b_integral_rad"), 0.0) >= 3.0 and unfixable_alerts == 0:
                unfixable_alerts += 1
                log.append(
                    f"High free-space B-integral ({_f(ver.get('max_b_integral_rad'), 0.0):.2f} rad >= 3 rad) — "
                    f"enclose beam path in vacuum, expand beam waist w0, or reduce peak power."
                )

            if fixed == 0 and unfixable_alerts == 0:
                log.append("Safety check passed: no optical BLOCKED, clipping, collision, or LIDT violations to fix")

        elif op == "snap_standard_efl":
            tgt_q = str(act.get("target") or act.get("id") or "all").strip()
            reposition = bool(act.get("reposition", True))
            if tgt_q.lower() in ("all", "*", ""):
                targets = [e for e in elems if e.get("type") in pe.FOCUS_OPTIC_TYPES]
            else:
                one = _find_element(elems, tgt_q)
                targets = [one] if one is not None else []
            if not targets:
                log.append(f"No focusing optic found for snap_standard_efl ('{tgt_q}')")
                continue

            tr_before = pe.trace_scene(sc)
            segs_before = tr_before.get("segments") or []
            tbl = sc["table"]
            tw = _f(tbl.get("width_mm"), 1200.0)
            th = _f(tbl.get("height_mm"), 600.0)
            snapped_any = 0

            for el in targets:
                etype = str(el.get("type", ""))
                f_raw = el.get("focal_length_mm")
                if f_raw is None and etype == "oap":
                    f_raw = (el.get("params") or {}).get("efl_mm")
                if f_raw is None or abs(_f(f_raw, 0.0)) <= 1e-6:
                    continue
                f_old = float(f_raw)
                info = pe.snap_standard_efl(f_old)
                if info["is_standard"]:
                    continue
                f_new = float(info["nearest_mm"])
                df = f_new - f_old

                el["focal_length_mm"] = round(f_new, 3)
                p = el.setdefault("params", {})
                if etype == "oap" or "efl_mm" in p:
                    p["efl_mm"] = round(f_new, 3)

                # Update embedded focal length text in label if present (e.g. f=172.414 mm -> f=175 mm)
                lbl = str(el.get("label") or "")
                new_lbl = re.sub(
                    r"(f\s*=\s*)[+-]?[0-9]+(?:\.[0-9]+)?(\s*mm)",
                    rf"\g<1>{f_new:g}\g<2>",
                    lbl,
                    flags=re.IGNORECASE,
                )
                if new_lbl != lbl:
                    el["label"] = new_lbl

                shift_note = ""
                if reposition and abs(df) > 1e-4:
                    inc_seg = next((s for s in segs_before if s.get("to_id") == el.get("id")), None)
                    if inc_seg is not None:
                        ux = math.cos(math.radians(_f(inc_seg.get("dir_deg"), 0.0)))
                        uy = math.sin(math.radians(_f(inc_seg.get("dir_deg"), 0.0)))
                        # Check whether element sits ~1 focal length downstream of an internal waist or upstream aperture
                        wx, wy = _f(inc_seg.get("waist_x"), 0.0), _f(inc_seg.get("waist_y"), 0.0)
                        d_waist = math.hypot(_f(el.get("x"), 0.0) - wx, _f(el.get("y"), 0.0) - wy)
                        d_seg = _f(inc_seg.get("length_mm"), 0.0)
                        near_confocal = (
                            abs(d_waist - abs(f_old)) <= max(15.0, 0.20 * abs(f_old))
                            or abs(d_seg - abs(f_old)) <= max(15.0, 0.20 * abs(f_old))
                        )
                        if near_confocal:
                            nx = round(min(max(_f(el.get("x"), 0.0) + df * ux, 20.0), tw - 20.0), 3)
                            ny = round(min(max(_f(el.get("y"), 0.0) + df * uy, 20.0), th - 20.0), 3)
                            el["x"] = nx
                            el["y"] = ny
                            shift_note = f", shifted along beam by {df:+.2f} mm to ({nx:g}, {ny:g}) to preserve collimation"

                log.append(
                    f"Snapped '{el['id']}' EFL {f_old:g} mm -> standard {f_new:g} mm "
                    f"({info['delta_pct']:+.2f}%{shift_note})"
                )
                snapped_any += 1

            if snapped_any == 0:
                log.append("All focusing optics already use standard metric catalog focal lengths.")

        elif op == "add_steering_pair":
            src = next((e for e in elems if e.get("type") == "laser_source"), None)
            if src is None:
                log.append("Steering pair insertion aborted (fail-closed): no laser_source found in scene.")
                continue
            orig_ver_sp = verify_scene_physics(sc)
            tr_pre = orig_ver_sp["trace"]
            src_id = str(src.get("id") or "")
            seg0 = next(
                (s for s in (tr_pre.get("segments") or []) if s.get("branch") == "main" and str(s.get("from_id") or "") == src_id and s.get("to_id")),
                None,
            )
            if seg0 is None:
                log.append("Steering pair insertion aborted (fail-closed): source beam does not hit any downstream optic.")
                continue
            first_id = str(seg0.get("to_id") or "")
            first_el = next((e for e in elems if str(e.get("id") or "") == first_id), None)
            if first_el is None:
                log.append("Steering pair insertion aborted (fail-closed): first downstream optic not found.")
                continue

            tbl = sc["table"]
            tw = _f(tbl.get("width_mm"), 1200.0)
            th = _f(tbl.get("height_mm"), 600.0)
            s_ang = _f(src.get("angle_deg"), 0.0)
            u_vec = pe.deg2vec(s_ang)
            p_vec = pe.deg2vec(s_ang + 90.0)
            sx, sy = _f(src.get("x"), 0.0), _f(src.get("y"), 0.0)
            ex, ey = _f(first_el.get("x"), 0.0), _f(first_el.get("y"), 0.0)
            seg_len = float(seg0.get("length_mm", 0.0))
            w_src = max(_f((src.get("params") or {}).get("w0_mm"), 3.0), float(seg0.get("w1_mm", 0.0)), float(seg0.get("w2_mm", 0.0)), 0.5)
            # Size steering mirrors to hold projected 45-deg beam comfortably <= 75% CA fill
            req_ca = (2.0 * w_src * math.sqrt(2.0)) / 0.72
            std_sizes = [(38.1, 34.0), (50.8, 45.0), (76.2, 68.0), (101.6, 92.0)]
            chosen_sz = next((sz for sz in std_sizes if sz[1] >= req_ca), None)
            if chosen_sz is None:
                log.append(
                    f"Steering pair insertion aborted (fail-closed): beam diameter 2w={2.0*w_src:.1f} mm requires "
                    f"clear aperture {req_ca:.1f} mm exceeding standard 101.6 mm steering mirror catalog."
                )
                continue
            m_dia, m_ca = chosen_sz
            req_lever = act.get("lever_arm_mm")
            lever_cands = [float(req_lever)] if (req_lever is not None and 50.0 <= _f(req_lever, 0.0) <= 400.0) else [100.0, 125.0, 75.0]

            def _hits_by_root_source(tr_obj: Dict[str, Any]) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, set[str]], Dict[str, float]]:
                t_hits = tr_obj.get("hits") or []
                t_segs = tr_obj.get("segments") or []
                par_i, _ = pe._trace_hit_ancestors(t_segs, t_hits)
                seg_to = {
                    s["to_hit_idx"]: s for s in t_segs
                    if isinstance(s.get("to_hit_idx"), int) and not isinstance(s.get("to_hit_idx"), bool)
                }
                all_by_src: Dict[str, List[Tuple[str, str]]] = {}
                dets_by_src: Dict[str, set[str]] = {}
                for hi_k, hk in enumerate(t_hits):
                    if hk.get("status") == "BLOCKED" or not hk.get("element_id"):
                        continue
                    cur_k = hi_k
                    first_k = hi_k
                    seen_k: set[int] = set()
                    while isinstance(cur_k, int) and not isinstance(cur_k, bool) and 0 <= cur_k < len(t_hits) and cur_k not in seen_k:
                        seen_k.add(cur_k)
                        first_k = cur_k
                        cur_k = par_i[cur_k] if 0 <= cur_k < len(par_i) else None
                    s_root = seg_to.get(first_k)
                    r_sid = str(s_root.get("from_id") or "") if s_root is not None else ""
                    eid_k = str(hk["element_id"])
                    br_k = str(hk.get("branch") or "main")
                    all_by_src.setdefault(r_sid, []).append((eid_k, br_k))
                    if str(hk.get("type") or "") in ("camera", "target"):
                        dets_by_src.setdefault(r_sid, set()).add(eid_k)
                all_sids = {str(e.get("id") or "") for e in elems if e.get("type") == "laser_source" and e.get("id")}
                ret_by_src: Dict[str, float] = {sid_k: 0.0 for sid_k in all_sids}
                for seg_k in t_segs:
                    tid_k = str(seg_k.get("to_id") or "")
                    if tid_k in ret_by_src:
                        ret_by_src[tid_k] += float(seg_k.get("power_mw", 0.0) if seg_k.get("cw") else seg_k.get("energy_mj", 0.0))
                return all_by_src, dets_by_src, ret_by_src

            orig_all_by_src, orig_dets_by_src, base_ret_by_src = _hits_by_root_source(tr_pre)
            orig_all_src = orig_all_by_src.get(src_id, [])
            orig_retro_set = set(orig_ver_sp.get("retro_mirrors") or [])

            def _obb_inside_table(el_obj: Dict[str, Any], pad_mm: float = 2.0) -> bool:
                obb = pe._element_obb(el_obj)
                if obb is None:
                    return True
                for pt in obb["corners"]:
                    if not (pad_mm <= float(pt[0]) <= tw - pad_mm and pad_mm <= float(pt[1]) <= th - pad_mm):
                        return False
                return True

            inserted_ok = False
            m1_id = _unique_id(elems, "m_steer1")
            m2_id = _unique_id(elems + [{"id": m1_id}], "m_steer2")
            d_m2_cands = [d for d in (min(125.0, seg_len * 0.55), min(100.0, seg_len * 0.5), max(45.0, seg_len * 0.45)) if 40.0 <= d <= max(40.0, seg_len - 40.0)]
            if not d_m2_cands and seg_len >= 70.0:
                d_m2_cands = [seg_len * 0.5]

            for d_m2 in d_m2_cands:
                m2_x = ex - d_m2 * float(u_vec[0])
                m2_y = ey - d_m2 * float(u_vec[1])
                for lv in lever_cands:
                    for sgn in (1.0, -1.0):
                        m1_x = m2_x + sgn * lv * float(p_vec[0])
                        m1_y = m2_y + sgn * lv * float(p_vec[1])
                        nsx = sx + sgn * lv * float(p_vec[0])
                        nsy = sy + sgn * lv * float(p_vec[1])
                        ang_m1 = pe.compute_auto_aim_angle(s_ang, m1_x, m1_y, m2_x, m2_y)
                        dir_12 = pe.normalize_angle_deg(math.degrees(math.atan2(m2_y - m1_y, m2_x - m1_x)))
                        ang_m2 = pe.compute_auto_aim_angle(dir_12, m2_x, m2_y, ex, ey)
                        m1_el = {
                            "id": m1_id,
                            "type": "flat_mirror",
                            "label": "M1 (Steering)",
                            "x": round(m1_x, 3),
                            "y": round(m1_y, 3),
                            "angle_deg": round(ang_m1, 3),
                            "diameter_mm": m_dia,
                            "clear_aperture_mm": m_ca,
                            "thickness_mm": 9.5,
                            "focal_length_mm": None,
                            "lidt_j_cm2": 1.0,
                            "params": {"reflectivity_pct": 99.5, "part_hint": f"HR Steering Mirror Ø{m_dia:g} mm"},
                        }
                        m2_el = {
                            "id": m2_id,
                            "type": "flat_mirror",
                            "label": "M2 (Steering)",
                            "x": round(m2_x, 3),
                            "y": round(m2_y, 3),
                            "angle_deg": round(ang_m2, 3),
                            "diameter_mm": m_dia,
                            "clear_aperture_mm": m_ca,
                            "thickness_mm": 9.5,
                            "focal_length_mm": None,
                            "lidt_j_cm2": 1.0,
                            "params": {"reflectivity_pct": 99.5, "part_hint": f"HR Steering Mirror Ø{m_dia:g} mm"},
                        }
                        cand_sc = copy.deepcopy(sc)
                        cand_els = cand_sc["elements"]
                        src_idx = next(i for i, e in enumerate(cand_els) if str(e.get("id") or "") == src_id)
                        cand_els[src_idx]["x"] = round(nsx, 3)
                        cand_els[src_idx]["y"] = round(nsy, 3)
                        if not (
                            _obb_inside_table(cand_els[src_idx])
                            and _obb_inside_table(m1_el)
                            and _obb_inside_table(m2_el)
                        ):
                            continue
                        cand_els.insert(src_idx + 1, m1_el)
                        cand_els.insert(src_idx + 2, m2_el)
                        cand_ver_sp = verify_scene_physics(cand_sc)
                        tr_c = cand_ver_sp["trace"]
                        c_hits = tr_c.get("hits") or []
                        c_segs = tr_c.get("segments") or []

                        # Full per-element safety & collision-pair regression check
                        if pe._audit_optimizer_safety(tr_pre, tr_c, elements=cand_els):
                            continue
                        if orig_ver_sp["passed"] and not cand_ver_sp["passed"]:
                            continue

                        cand_all_by_src, cand_dets_by_src, cand_ret_by_src = _hits_by_root_source(tr_c)

                        # Verify M1, M2, and first_id are hit specifically by src_id (no cross-source substitution!)
                        cand_par_c, _ = pe._trace_hit_ancestors(c_segs, c_hits)
                        cand_seg_to_c = {
                            s["to_hit_idx"]: s for s in c_segs
                            if isinstance(s.get("to_hit_idx"), int) and not isinstance(s.get("to_hit_idx"), bool)
                        }

                        def _hit_for_src(target_eid: str) -> Optional[Dict[str, Any]]:
                            for hi_q, hq in enumerate(c_hits):
                                if str(hq.get("element_id") or "") != target_eid or hq.get("branch") != "main" or hq.get("status") == "BLOCKED":
                                    continue
                                cur_q = hi_q
                                first_q = hi_q
                                seen_q: set[int] = set()
                                while isinstance(cur_q, int) and not isinstance(cur_q, bool) and 0 <= cur_q < len(c_hits) and cur_q not in seen_q:
                                    seen_q.add(cur_q)
                                    first_q = cur_q
                                    cur_q = cand_par_c[cur_q] if 0 <= cur_q < len(cand_par_c) else None
                                sr_q = cand_seg_to_c.get(first_q)
                                if sr_q is not None and str(sr_q.get("from_id") or "") == src_id:
                                    return hq
                            return None

                        h_m1 = _hit_for_src(m1_id)
                        h_m2 = _hit_for_src(m2_id)
                        h_f1 = _hit_for_src(first_id)
                        if h_m1 is None or h_m2 is None or h_f1 is None:
                            continue
                        if (
                            h_m1.get("status") != "OK" or float(h_m1.get("ca_fill_pct_raw", h_m1.get("ca_fill_pct", 999.0))) > 85.0
                            or h_m2.get("status") != "OK" or float(h_m2.get("ca_fill_pct_raw", h_m2.get("ca_fill_pct", 999.0))) > 85.0
                        ):
                            continue
                        if math.hypot(float(h_f1["x"]) - ex, float(h_f1["y"]) - ey) > 0.5:
                            continue

                        # Preserve exact per-source hit lineage across ALL branches (main + split) for src_id
                        # AND preserve every other laser source's main/split lineage & exact detector set unchanged!
                        cand_all_src = cand_all_by_src.get(src_id, [])
                        req_src_seq = [(m1_id, "main"), (m2_id, "main")] + list(orig_all_src)
                        if cand_all_src != req_src_seq:
                            continue
                        if set(cand_all_by_src.keys()) != set(orig_all_by_src.keys()):
                            continue
                        other_broken = False
                        for osid, o_seq in orig_all_by_src.items():
                            if osid == src_id:
                                continue
                            if cand_all_by_src.get(osid, []) != o_seq:
                                other_broken = True
                                break
                        if other_broken or cand_dets_by_src != orig_dets_by_src:
                            continue

                        # Block ANY newly created return feedback into ANY laser source or retro-reflections
                        if any(cand_ret_by_src.get(sid_k, 0.0) > base_ret_by_src.get(sid_k, 0.0) + 1e-9 for sid_k in base_ret_by_src):
                            continue
                        if set(cand_ver_sp.get("retro_mirrors") or []) - orig_retro_set:
                            continue

                        sc = cand_sc
                        elems = sc["elements"]
                        log.append(
                            f"Inserted 2-mirror steering pair ({m1_id} at ({m1_el['x']:g}, {m1_el['y']:g}), "
                            f"{m2_id} at ({m2_el['x']:g}, {m2_el['y']:g}), {lv:g} mm lever arm) upstream of '{first_id}'."
                        )
                        inserted_ok = True
                        break
                    if inserted_ok:
                        break
                if inserted_ok:
                    break

            if not inserted_ok:
                log.append(
                    f"Steering pair insertion aborted (fail-closed): insufficient safe, collision-free table space between "
                    f"'{src_id}' and '{first_id}' preserving downstream alignment (separation {seg_len:.1f} mm)."
                )

        elif op == "optimize_layout":
            goal_str = str(act.get("goal") or "").strip()
            try:
                snap_flag = pe.parse_bool_flag(act.get("snap_efl"), default=False)
                opt_res = pe.optimize_scene(
                    sc,
                    goal=goal_str,
                    target_dia_mm=act.get("target_dia_mm"),
                    snap_efl=snap_flag,
                    detector_id=act.get("detector_id"),
                    mirror_ids=act.get("mirror_ids"),
                    target_ids=act.get("target_ids"),
                )
            except ValueError as exc:
                log.append(f"Optimization failed: {exc}")
                continue
            if opt_res.get("ok") and opt_res.get("converged"):
                sc = opt_res["scene"]
                elems = sc.setdefault("elements", [])
                log.append(str(opt_res.get("message") or f"Optimized layout ({opt_res.get('goal')})."))
            else:
                reason = opt_res.get("error") or opt_res.get("message") or "unable to converge"
                log.append(f"Optimization aborted (fail-closed): {reason}")

    return sc, log


def parse_offline_command(prompt: str, scene: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """
    Zero-cost deterministic English natural-language command parser so users can
    interact with OptiBench CAD immediately with no API key.
    """
    text = (prompt or "").strip()
    low = text.lower()
    actions: List[Dict[str, Any]] = []

    if not text or low in ("help", "?"):
        return [], (
            "Available offline commands:\n"
            "• load preset <4f | oap | mach-zehnder | ao | grating | etalon | pbs>\n"
            "• set table <W>x<H> | set hotspot <1.0-2.0> | set lidt mode <1-on-1|s-on-1>\n"
            "• set wavelength <nm> nm | set polarization <P|S|45|RCP|LCP> | set cw power <mW> mW | set energy <mJ> mJ | set pulse <fs> fs | set waist <mm> mm\n"
            "• add <lens|flat_mirror|d_mirror|oap|grating|prism|hole_mirror|pbs|qwp|hwp|etalon|beamsplitter|camera|aperture|filter> at <x>,<y> [f=<mm>]\n"
            "• move <id/label> to <x>,<y> | rotate <id/label> to <deg> | flip <id/label>\n"
            "• set <id/label> f=<mm> / material=<fused_silica|bk7|caf2|sapphire> / thickness=<mm> / defocus=<rad>\n"
            "• auto-aim <mirror> to <target> | delete <id/label> | add steering pair\n"
            "• snap efl [id/all] | optimize gdd | optimize dm | optimize beam <mm> [snap] | optimize beamwalk | check dof | check safety | check dispersion | check polychromatic | check ghosts | check tolerance | fix safety"
        )

    # 1. Preset switching
    m_pre = re.search(r"\b(?:load|switch|open)\s+(?:preset\s+)?(4f|relay|oap|ultrafast|mach[\s-]*zehnder|mz|interferometer|ao|adaptive|grating|compressor|dispersion|hole|annular|etalon|prism|pbs|polar\w*|isolator|qwp|d[\s-]*cut)", low)
    if m_pre:
        actions.append({"op": "load_preset", "preset": m_pre.group(1)})
        return actions, f"Switching to preset matching '{m_pre.group(1)}'."

    # 2. Deterministic layout optimizers (parse BEFORE generic 'snap efl' so 'optimize beam 12 mm snap efl' routes here!)
    if re.search(r"\b(?:optimize|zero|compress|minimize|tune)\s+(?:the\s+)?(?:gdd|compressor|pulse(?:\s+duration)?|dispersion)\b", low):
        actions.append({"op": "optimize_layout", "goal": "compress_gdd"})
        return actions, "Optimizing Treacy grating-pair slant separation for zero net GDD."
    if re.search(r"\b(?:optimize|close|maximize|conjugate)\s+(?:the\s+)?(?:dm|deformable\s+mirror|dm\s+loop|strehl|wavefront|ao\s+loop)\b", low):
        actions.append({"op": "optimize_layout", "goal": "dm_strehl"})
        return actions, "Running closed-loop deformable mirror Zernike conjugation on fixed pupil."
    if re.search(r"\b(?:check|audit|inspect)\s+(?:alignment\s+dof|dof|steering(?:\s+dof|\s+mirrors?)?|beam[\s_-]*walk)\b", low):
        ver_now = verify_scene_physics(scene)
        rows = ver_now.get("alignment_dof") or []
        if not rows:
            return [], "Alignment DOF audit: no alignment-critical optics (DM, OAP, grating, etalon, PBS, aperture) on the active beam path."
        parts = []
        for r in rows:
            lv = f"{r['lever_arm_mm']:g} mm lever" if r.get("lever_arm_mm") is not None else f"{r['steering_count']}/2 mirrors"
            parts.append(f"{r['element_id']}={r['status']} ({lv})")
        return [], f"Alignment DOF audit ({len(rows)} critical optic(s), {ver_now.get('alignment_dof_issue_count', 0)} issue(s)): " + "; ".join(parts)
    if re.search(r"\b(?:add|insert|place)\s+(?:a\s+)?(?:2[\s-]*mirror\s+)?(?:steering[\s_-]*(?:pair|mirrors?|dogleg)|dogleg(?:\s+mirrors?)?|beam[\s_-]*walk\s+mirrors?)\b", low):
        actions.append({"op": "add_steering_pair"})
        return actions, "Inserting a 2-mirror kinematic input steering dogleg (M1 + M2) upstream of the first optic."
    if re.search(r"\b(?:optimize|run|do|execute)\s+(?:the\s+)?(?:beam[\s_-]*walk|steering[\s_-]*pair)\b|\b(?:walk|align)\s+(?:the\s+)?beam\b|\bbeam[\s_-]*walk\b", low):
        actions.append({"op": "optimize_layout", "goal": "beam_walk"})
        return actions, "Running analytical 2-mirror kinematic beam-walking alignment solver."

    m_opt_dia = re.search(
        r"\b(?:optimize|tune)\s+(?:the\s+)?(?:beam(?:\s+size|\s+diameter)?|relay(?:\s+beam)?)\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*mm\b",
        low,
    )
    if m_opt_dia:
        snap_flag = bool(re.search(r"\b(?:snap|catalog|standard)\b", low))
        dia_val = float(m_opt_dia.group(1))
        actions.append({"op": "optimize_layout", "goal": "target_beam_diameter", "target_dia_mm": dia_val, "snap_efl": snap_flag})
        return actions, f"Optimizing 2-lens relay focal length and confocal spacing for {dia_val:g} mm output diameter."

    # 2b. Check / fix safety / snap standard EFL
    if re.search(r"\bsnap\s+(?:standard\s+)?(?:efl|focal(?:\s+lengths?)?|lenses?)\b", low):
        m_t = re.search(r"\bsnap\s+(?:standard\s+)?(?:efl|focal(?:\s+lengths?)?|lenses?)\s+([a-z0-9_\-]+)", low)
        tgt = m_t.group(1) if m_t else "all"
        actions.append({"op": "snap_standard_efl", "target": tgt, "reposition": True})
        return actions, f"Snapping focusing optic focal length(s) ('{tgt}') to nearest standard metric catalog EFL."
    if re.search(r"\bfix\s+(?:safety|lidt|clipping|blocked|collisions?|all)\b", low):
        actions.append({"op": "fix_safety"})
        return actions, "Running automated optical safety and collision remediation."
    if re.search(r"\b(?:check|run|audit)\s+(?:tolerance|sensitivity|monte[\s-]*carlo|jitter)\b", low):
        tol = pe.run_tolerance_analysis(scene, n_trials=100, seed=42)
        if "error" in tol:
            return [], f"Tolerance analysis unavailable: {tol['error']}"
        mc = tol["monte_carlo"]
        det = tol["detector"]
        top_str = ""
        if tol["tornado"]:
            t0 = tol["tornado"][0]
            top_str = f" Top sensitivity: '{t0['element_id']}' ({t0['mm_per_mrad']:.2f} mm/mrad, ±{t0['tilt_wander_mm']:.2f} mm @ ±{tol['params']['delta_angle_deg']}°)."
        return [], (
            f"Tolerance & Monte Carlo audit ({mc['n_trials']} trials on '{det['id']}'): "
            f"Hit={mc['hit_rate_pct']:.1f}%, Safe={mc['safe_rate_pct']:.1f}%, "
            f"RMS wander={mc['wander_rms_mm']:.2f} mm (P95={mc['wander_p95_mm']:.2f} mm).{top_str}"
        )
    if re.search(r"\b(?:check|run|audit)\s+(?:polychromatic|chromatic|pft|pulse[\s-]*front|astigmatism|spatial[\s-]*chirp)\b", low):
        poly = pe.trace_polychromatic_fan(scene, n_waves=5)
        if "error" in poly:
            return [], f"Polychromatic analysis unavailable: {poly['error']}"
        pm = poly["metrics"]
        ast = poly.get("astigmatism_hits") or []
        ast_s = f" | Coddington Δz={ast[0]['delta_z_astig_mm']:+.2f} mm ({ast[0]['astig_over_zr']:.1f}x z_R)" if ast else ""
        return [], (
            f"Polychromatic audit (λ0={poly['center_wavelength_nm']:g} nm, Δλ={poly['bandwidth_nm']:.1f} nm, {poly['n_waves']} rays): "
            f"Spatial chirp={pm['spatial_chirp_mm']:.3f} mm ({pm['lateral_disp_um_per_nm']:+.1f} um/nm), "
            f"Ang disp={pm['angular_disp_mrad_per_nm']:+.3f} mrad/nm, "
            f"Long. shift={pm['longitudinal_shift_mm']:+.3f} mm, PFT={pm['pft_fs_per_mm']:+.1f} fs/mm.{ast_s}"
        )
    if re.search(r"\b(?:check|audit|inspect)\s+(?:safety|lidt|beam|scene|clearance|collision|efl|dispersion|gdd|b[\s-]*integral|etalon|ghosts?|nyquist|sampling|polarization)\b", low):
        ver_now = verify_scene_physics(scene)
        gh = ver_now.get("ghost_hazards") or []
        gh_msg = f" | Ghosts: {len(gh)} hazard(s)" if gh else " | Ghosts: 0 hazards"
        return [], f"Live optical audit complete. {_format_telemetry_line(ver_now)}{gh_msg}"

    # 2b. Table resize & LIDT safety margin controls: hotspot factor / S-on-1 mode
    m_tbl = re.search(r"\b(?:set\s+)?table\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:x|by|,)\s*([0-9]+(?:\.[0-9]+)?)", low)
    if m_tbl:
        actions.append({"op": "set_table", "width_mm": float(m_tbl.group(1)), "height_mm": float(m_tbl.group(2))})
    m_hs = re.search(r"\b(?:set\s+)?hotspot(?:\s+factor)?\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)x?\b", low)
    if m_hs:
        actions.append({"op": "set_table", "hotspot_factor": float(m_hs.group(1))})
    m_lm = re.search(r"\b(?:set\s+)?lidt(?:\s+mode)?\s*(?:to|=|:)?\s*(1[\s_-]*on[\s_-]*1|s[\s_-]*on[\s_-]*1|multi[\s_-]*shot|fatigue)\b", low)
    if m_lm:
        actions.append({"op": "set_table", "lidt_mode": "S-on-1" if ("s" in m_lm.group(1) or "multi" in m_lm.group(1) or "fatigue" in m_lm.group(1)) else "1-on-1"})

    # 3. Laser source parameters (can combine multiple in one prompt!)
    # Parse bandwidth_nm first and strip its span so multi-space 'delta   lambda' never matches carrier 'lambda'
    low_laser = re.sub(r"\s+", " ", low)
    laser_act: Dict[str, Any] = {"op": "set_laser"}
    m_bw = re.search(r"(?:bandwidth|delta[\s_]+lambda|dlam)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:nm)?", low_laser)
    if m_bw:
        laser_act["bandwidth_nm"] = float(m_bw.group(1))
        low_laser = low_laser[:m_bw.start()] + " " + low_laser[m_bw.end():]
    for key, pat in [
        ("wavelength_nm", r"(?:wavelength|lambda)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:nm)?"),
        ("power_mw", r"(?:cw\s+power|power|cw)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9eE+-]+)?)\s*mw\b"),
        ("energy_mj", r"(?:energy|pulse energy)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9eE+-]+)?)\s*(?:mj)?"),
        ("pulse_fs", r"(?:pulse(?:\s+duration)?|tau)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9eE+-]+)?)\s*(?:fs)?"),
        ("w0_mm", r"(?:waist|w0|beam radius)\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:mm)?"),
        ("m2", r"\bm\^?2\s*(?:to|=|:)?\s*([0-9]+(?:\.[0-9]+)?)"),
    ]:
        m = re.search(pat, low_laser)
        if m:
            laser_act[key] = float(m.group(1))
    m_pol = re.search(r"\b(?:polarization|pol)\s*(?:to|=|:)?\s*(rcp|lcp|circular|diag|\+45|-45|45|p|s)\b", low)
    if m_pol:
        laser_act["polarization"] = m_pol.group(1).upper()
    if len(laser_act) > 1:
        actions.append(laser_act)

    # 4. Auto-aim
    m_aim = re.search(r"auto[\s-]*aim\s+([a-z0-9_\-]+)\s+(?:to|at|->)\s+([a-z0-9_\-]+)", low)
    if m_aim:
        actions.append({"op": "auto_aim", "mirror": m_aim.group(1), "aim_at": m_aim.group(2)})

    # 5. Flip normal
    m_flip = re.search(r"\bflip\s+([a-z0-9_\-]+)", low)
    if m_flip:
        actions.append({"op": "flip_normal", "target": m_flip.group(1)})

    # 6. Delete element
    m_del = re.search(r"\b(?:delete|remove)\s+([a-z0-9_\-]+)", low)
    if m_del:
        actions.append({"op": "delete_element", "target": m_del.group(1)})

    # 7. Add element
    m_add = re.search(
        r"\b(?:add|insert|place)\s+(?:a\s+|an\s+)?(flat[\s_]*mirror|d[\s_-]*mirror|pickoff[\s_]*mirror|focusing[\s_]*mirror|concave[\s_]*mirror|deformable[\s_]*mirror|hole[\s_]*mirror|annular[\s_]*mirror|diffraction[\s_]*grating|dispersing[\s_]*prism|polarizing[\s_]*beam[\s_]*splitter|beam[\s_]*splitter|beamsplitter|wave[\s_]*plate|waveplate|pbs|qwp|hwp|grating|prism|etalon|oap|lens|mirror|dm|bs|filter|window|aperture|iris|pinhole|camera|cmos|target|chamber)\b",
        low,
    )
    if m_add:
        act: Dict[str, Any] = {"op": "add_element", "type": m_add.group(1).replace("  ", " ")}
        m_xy = re.search(r"\bat\s*\(?\s*([0-9]+(?:\.[0-9]+)?)\s*[, ]\s*([0-9]+(?:\.[0-9]+)?)\s*\)?", low)
        if m_xy:
            act["x"] = float(m_xy.group(1))
            act["y"] = float(m_xy.group(2))
        m_f = re.search(r"\b(?:f|efl|focal)\s*(?:=|:)?\s*([+-]?[0-9]+(?:\.[0-9]+)?)", low)
        if m_f:
            act["focal_length_mm"] = float(m_f.group(1))
        m_ang = re.search(r"\b(?:angle|rot(?:ate)?)\s*(?:=|:)?\s*([+-]?[0-9]+(?:\.[0-9]+)?)", low)
        if m_ang:
            act["angle_deg"] = float(m_ang.group(1))
        m_r = re.search(r"\br\s*=\s*([0-9]+(?:\.[0-9]+)?)", low)
        if m_r:
            act["R_pct"] = float(m_r.group(1))
        actions.append(act)

    # 8. Move or rotate existing element
    m_mv = re.search(r"\bmove\s+([a-z0-9_\-]+)\s+to\s*\(?\s*([0-9]+(?:\.[0-9]+)?)\s*[, ]\s*([0-9]+(?:\.[0-9]+)?)\s*\)?", low)
    if m_mv:
        actions.append({"op": "update_element", "target": m_mv.group(1), "x": float(m_mv.group(2)), "y": float(m_mv.group(3))})

    m_rot = re.search(r"\brotate\s+([a-z0-9_\-]+)\s+to\s*([+-]?[0-9]+(?:\.[0-9]+)?)", low)
    if m_rot:
        actions.append({"op": "update_element", "target": m_rot.group(1), "angle_deg": float(m_rot.group(2))})

    # 9. Update element parameters (f, defocus, astig, coma, spherical, dia, ca, lidt)
    m_set_el = re.search(r"\bset\s+([a-z0-9_\-]+)\s+(.+)$", low)
    if m_set_el and m_set_el.group(1) not in ("wavelength", "lambda", "energy", "pulse", "waist", "w0", "m2", "table", "power", "cw", "polarization", "pol", "hotspot", "lidt"):
        tgt = m_set_el.group(1)
        rest = m_set_el.group(2)
        upd: Dict[str, Any] = {"op": "update_element", "target": tgt}
        p_upd: Dict[str, Any] = {}
        for k, pat in [
            ("focal_length_mm", r"\b(?:f|efl)\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("diameter_mm", r"\bdia(?:meter)?\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("clear_aperture_mm", r"\bca\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("thickness_mm", r"\bthick(?:ness)?\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("lidt_j_cm2", r"\blidt\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        ]:
            mm = re.search(pat, rest)
            if mm:
                upd[k] = float(mm.group(1))
        for pk, pat in [
            ("defocus_rad", r"\bdefocus\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("astig_rad", r"\bastig(?:matism)?\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("astig45_rad", r"\bastig45\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("coma_rad", r"\bcoma\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("spherical_rad", r"\bspherical\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)"),
            ("groove_density_lpmm", r"\b(?:lpmm|grooves?)\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("hole_dia_mm", r"\bhole(?:_dia)?\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("thickness_um", r"\b(?:d_um|thickness_um)\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
            ("fwhm_nm", r"\bfwhm\s*=\s*([0-9]+(?:\.[0-9]+)?)"),
        ]:
            mm = re.search(pat, rest)
            if mm:
                p_upd[pk] = float(mm.group(1))
        m_mat = re.search(r"\bmat(?:erial)?\s*=\s*(fused_silica|bk7|n_bk7|caf2|sapphire|air|vacuum)\b", rest)
        if m_mat:
            p_upd["material"] = m_mat.group(1)
        if p_upd:
            upd["params"] = p_upd
        if len(upd) > 2:
            actions.append(upd)

    if not actions:
        return [], (
            "Built-in rule parser did not recognize this free-form instruction. "
            "Type 'help' for built-in syntax, or switch to 'CODEX CLI' / 'OPENAI / OLLAMA' mode "
            "for full free-form natural language optical design."
        )
    return actions, f"Parsed {len(actions)} optical CAD action(s) in built-in mode."


LLM_SYSTEM_PROMPT = """You are the OptiBench CAD Physics-Aware Optical Design Copilot.
You receive the current optical table Scene JSON, its live ray-trace & LIDT safety summary, and a user instruction (in any language).
Respond ONLY with a valid JSON object matching this exact schema (no markdown fences):
{
  "explanation": "Clear 2-3 sentence explanation (in the user's language) summarizing the current optical situation, what changed (or key engineering trade-offs), and what the user can choose next.",
  "actions": [
    {"op": "load_preset", "preset": "4f|oap|mach|ao|grating|etalon"},
    {"op": "set_table", "width_mm": 1200, "height_mm": 600, "grid_mm": 25},
    {"op": "set_laser", "wavelength_nm": 800, "power_mw": 1.2, "w0_mm": 1.5, "m2": 1.1, "label": "...", "part_hint": "..."},
    {"op": "add_element", "id": "lens_1", "type": "lens|flat_mirror|focusing_mirror|oap|deformable_mirror|grating|prism|hole_mirror|etalon|filter|aperture|beamsplitter|camera|target|chamber", "label": "Relay L1", "x": 500, "y": 400, "angle_deg": 0, "focal_length_mm": 200, "params": {"material": "fused_silica"}},
    {"op": "update_element", "target": "m1_fold", "x": 350, "y": 150, "focal_length_mm": 300, "params": {"defocus_rad": 0.0}},
    {"op": "auto_aim", "mirror": "m1_fold", "aim_at": "m2_fold"},
    {"op": "flip_normal", "target": "m1_fold"},
    {"op": "delete_element", "target": "pinhole_sf"},
    {"op": "snap_standard_efl", "target": "all", "reposition": true},
    {"op": "add_steering_pair"},
    {"op": "optimize_layout", "goal": "compress_gdd|dm_strehl|target_beam_diameter|beam_walk"},
    {"op": "fix_safety"}
  ],
  "options": [
    {"label": "Short clickable option 1 (in user's language)", "prompt": "Concrete follow-up instruction if clicked"},
    {"label": "Short clickable option 2 (in user's language)", "prompt": "Alternative design trade-off if clicked"}
  ]
}
Coordinate rules: (0,0) mm is top-left, +x right, +y down, angle_deg clockwise from +x.
For reflective optics (flat_mirror, focusing_mirror, oap, deformable_mirror, grating, hole_mirror), angle_deg is the outward FRONT coating normal; rear-side incidence is BLOCKED. Always call `auto_aim` in upstream-to-downstream order after moving mirrors!
Never emit null for numeric parameters. For CW lasers (e.g. diode or He-Ne), pass `power_mw` (sets native CW mode with exact irradiance I = 2P/(pi*w_t*w_s)) and optionally update `label` and `part_hint`.
Never edit an optic's `lidt_j_cm2` upward solely to silence a damage alarm — solve LIDT/B-integral physically via beam expansion, energy reduction, vacuum, or thinner optics.
Keep component names and recommendations vendor-neutral (use standard metric optical specifications such as Ø25.4 mm UVFS achromatic doublet rather than commercial vendor brand names unless explicitly requested).
UX rule: Always explain the optical situation and trade-offs concisely, and ALWAYS include 2-3 helpful clickable `options` (alternatives or logical next refinements). If the user asks an open-ended or ambiguous design question (e.g. "how should I fix this?" or "make it more compact" with major trade-offs), you may either apply the safest layout plus 2-3 alternative `options`, or set `"actions": []` and present 2-3 clickable `options` for the user to choose."""


def _validate_llm_base_url(base_url: str) -> Tuple[bool, bool, str]:
    """Validate OpenAI-compatible base_url scheme and exact loopback hostname."""
    try:
        parsed = urllib.parse.urlparse(base_url)
    except Exception as exc:
        return False, False, f"Malformed base_url: {exc}"
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, False, "base_url must be a valid http:// or https:// URL."
    if parsed.username or parsed.password:
        return False, False, "Credentials embedded in base_url are not allowed."
    is_local = parsed.hostname.lower() in _LOOPBACK_HOSTS
    return True, is_local, ""


def _validate_codex_args(model: str, reasoning_effort: str) -> Tuple[str, str]:
    """Strictly validate Codex CLI model and reasoning_effort against command-injection patterns."""
    eff = (reasoning_effort or "low").strip().lower()
    if eff not in _VALID_REASONING_EFFORTS:
        raise ValueError(f"Invalid reasoning_effort '{reasoning_effort}'; allowed: low, medium, high.")
    mdl = (model or "").strip()
    if mdl and not _VALID_MODEL_RE.fullmatch(mdl):
        raise ValueError(f"Invalid model identifier '{model}'.")
    return mdl, eff


def _call_openai_compat(
    messages: List[Dict[str, str]],
    base_url: str,
    model: str,
    api_key: str,
    timeout_s: int = 45,
) -> Dict[str, Any]:
    ok_u, _, err_u = _validate_llm_base_url(base_url)
    if not ok_u:
        raise ValueError(err_u)
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    # Strip optional code fences if model ignored response_format
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
    return json.loads(content)


def find_codex_command() -> Optional[List[str]]:
    """Locate local Codex CLI generically across Windows/macOS/Linux (zero hardcoded paths)."""
    override = os.environ.get("OPTIBENCH_CODEX_BIN", "").strip()
    if override and os.path.exists(override):
        cand = override
    else:
        cand = shutil.which("codex.exe") or shutil.which("codex.cmd") or shutil.which("codex")
        if not cand and os.name == "nt":
            # Also check PATH entries for codex.ps1 on Windows
            for d in os.environ.get("PATH", "").split(os.pathsep):
                p = os.path.join(d.strip(), "codex.ps1")
                if d.strip() and os.path.isfile(p):
                    cand = p
                    break
    if not cand:
        return None
    if cand.lower().endswith(".ps1"):
        return ["powershell", "-NoLogo", "-NoProfile", "-NonInteractive", "-File", cand]
    return [cand]


def _call_codex_cli(
    messages: List[Dict[str, str]],
    model: str = "",
    reasoning_effort: str = "low",
    timeout_s: int = 90,
) -> Dict[str, Any]:
    """Invoke the user's locally authenticated Codex CLI in read-only ephemeral mode."""
    mdl_clean, eff_clean = _validate_codex_args(model, reasoning_effort)
    base_cmd = find_codex_command()
    if not base_cmd:
        raise RuntimeError("Codex CLI ('codex') was not found on PATH.")

    transcript_parts = []
    for m in messages:
        transcript_parts.append(f"[{m['role'].upper()}]\n{m['content']}")
    full_prompt = (
        "\n\n".join(transcript_parts)
        + "\n\nIMPORTANT: Do NOT run any shell commands or read files. Return ONLY the single valid JSON object."
    )

    with tempfile.NamedTemporaryFile(prefix="optibench_codex_", suffix=".txt", delete=False) as tf:
        out_path = tf.name

    try:
        cmd = base_cmd + [
            "exec",
            "-s", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-c", f'model_reasoning_effort="{eff_clean}"',
            "-o", out_path,
        ]
        if mdl_clean:
            cmd.extend(["-m", mdl_clean])
        cmd.append("-")

        env = os.environ.copy()
        for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            env.pop(k, None)
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            env=env,
            timeout=timeout_s,
        )
        raw = ""
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read().strip()
        if proc.returncode != 0 and not raw:
            err_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"Codex CLI error: {err_msg[:300]}")
        # Extract JSON object cleanly even if wrapped in fences or prose
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
        m_obj = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not m_obj:
            raise RuntimeError(f"Codex CLI did not return valid JSON: {cleaned[:240]}")
        return json.loads(m_obj.group(0))
    finally:
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except OSError:
            pass


def _default_cw_lidt(etype: str) -> float:
    return 1.0e4 if etype == "camera" else 1.0e6


def _audit_llm_scene_invariants(
    orig_scene: Dict[str, Any],
    orig_ver: Dict[str, Any],
    cur_scene: Dict[str, Any],
    cur_ver: Dict[str, Any],
    attempt: int,
) -> List[str]:
    """Enforce airtight post-mutation safety invariants on the resulting LLM scene.

    Checking the resulting scene state (rather than individual action shapes) closes
    every possible mutation path: update_element, set_laser, add_element, or delete+add.
    """
    violations: List[str] = []
    orig_elems = orig_scene.get("elements") or []
    cur_elems = cur_scene.get("elements") or []
    orig_by_id = {str(e.get("id") or ""): e for e in orig_elems}

    orig_max_lidt_by_type: Dict[str, float] = {}
    orig_max_cw_by_type: Dict[str, float] = {}
    for e in orig_elems:
        et = str(e.get("type") or "")
        lv = _f(e.get("lidt_j_cm2"), DEFAULT_SPEC.get(et, {}).get("lidt", 1.0))
        orig_max_lidt_by_type[et] = max(orig_max_lidt_by_type.get(et, 0.0), lv)
        cw_v = _f((e.get("params") or {}).get("cw_lidt_w_cm2"), _default_cw_lidt(et))
        orig_max_cw_by_type[et] = max(orig_max_cw_by_type.get(et, 0.0), cw_v)

    # 1. Source-mode invariant: never switch a pulsed scene to CW while resolving pulsed alarms
    orig_is_cw = bool((orig_ver.get("trace") or {}).get("summary", {}).get("cw", False))
    cur_is_cw = bool((cur_ver.get("trace") or {}).get("summary", {}).get("cw", False))
    if not orig_is_cw and cur_is_cw and (attempt > 0 or orig_ver.get("optical_danger_count", 0) > 0):
        violations.append(
            "Invariant violation: resulting scene switched a pulsed laser source to CW mode "
            "during alarm/repair — resolve pulsed LIDT/B-integral physically instead."
        )

    # 2. Pulsed LIDT and CW irradiance rating non-inflation invariants across ALL elements
    cur_ids = {str(e.get("id") or "") for e in cur_elems}
    deleted_optics = [
        e for eid, e in orig_by_id.items()
        if eid not in cur_ids and str(e.get("type") or "") not in ("target", "laser_source", "chamber")
    ]
    min_del_lidt = (
        min(_f(e.get("lidt_j_cm2"), DEFAULT_SPEC.get(str(e.get("type") or ""), {}).get("lidt", 1.0)) for e in deleted_optics)
        if deleted_optics else None
    )
    min_del_cw = (
        min(_f((e.get("params") or {}).get("cw_lidt_w_cm2"), _default_cw_lidt(str(e.get("type") or ""))) for e in deleted_optics)
        if deleted_optics else None
    )

    for tk, tv in (cur_scene.get("table") or {}).items():
        if _is_nonfinite_raw(tv):
            violations.append(f"Invariant violation: non-finite table field 'table.{tk}' = '{tv}'.")

    for e in cur_elems:
        eid = str(e.get("id") or "")
        et = str(e.get("type") or "")
        ep = e.get("params") if isinstance(e.get("params"), dict) else {}
        for fld in ("x", "y", "angle_deg", "diameter_mm", "clear_aperture_mm", "thickness_mm", "focal_length_mm", "lidt_j_cm2"):
            if _is_nonfinite_raw(e.get(fld)):
                violations.append(f"Invariant violation: non-finite numeric value '{e.get(fld)}' on '{eid}.{fld}'.")
        for pk, pv in ep.items():
            if _is_nonfinite_raw(pv):
                violations.append(f"Invariant violation: non-finite numeric value '{pv}' on '{eid}.params.{pk}'.")
        if et == "deformable_mirror":
            prev_dm = orig_by_id.get(eid)
            prev_p = (prev_dm.get("params") or {}) if prev_dm else {}
            for zk in ("defocus_rad", "astig_rad", "astig45_rad", "coma_rad", "spherical_rad"):
                zv = _f(ep.get(zk), 0.0)
                oz = abs(_f(prev_p.get(zk), 0.0))
                if abs(zv) > max(10.0, oz):
                    violations.append(
                        f"Invariant violation: DM '{eid}' actuator '{zk}' = {zv:g} rad exceeds +/-10 rad physical stroke limit."
                    )
        cur_lidt = _f(e.get("lidt_j_cm2"), DEFAULT_SPEC.get(et, {}).get("lidt", 1.0))
        cur_cw_lim = _f((e.get("params") or {}).get("cw_lidt_w_cm2"), _default_cw_lidt(et))
        prev = orig_by_id.get(eid)
        if prev is not None:
            prev_lidt = _f(prev.get("lidt_j_cm2"), DEFAULT_SPEC.get(et, {}).get("lidt", 1.0))
            if cur_lidt > prev_lidt + 1e-9:
                violations.append(
                    f"Invariant violation: element '{eid}' LIDT inflated from {prev_lidt:g} to {cur_lidt:g} J/cm^2."
                )
            prev_cw_lim = _f((prev.get("params") or {}).get("cw_lidt_w_cm2"), _default_cw_lidt(et))
            if cur_cw_lim > prev_cw_lim + 1e-6:
                violations.append(
                    f"Invariant violation: element '{eid}' CW limit inflated from {prev_cw_lim:g} to {cur_cw_lim:g} W/cm^2."
                )
        else:
            cap_lidt = float(DEFAULT_SPEC.get(et, {}).get("lidt", 1.0))
            if min_del_lidt is not None and et not in ("target", "laser_source", "chamber"):
                cap_lidt = min(cap_lidt, float(min_del_lidt))
            if cur_lidt > cap_lidt + 1e-9:
                violations.append(
                    f"Invariant violation: newly added '{eid}' ({et}) LIDT {cur_lidt:g} J/cm^2 exceeds allowed {cap_lidt:g} J/cm^2."
                )
            cap_cw = _default_cw_lidt(et)
            if min_del_cw is not None and et not in ("target", "laser_source", "chamber"):
                cap_cw = min(cap_cw, float(min_del_cw))
            if cur_cw_lim > cap_cw + 1e-6:
                violations.append(
                    f"Invariant violation: newly added '{eid}' ({et}) CW limit {cur_cw_lim:g} W/cm^2 exceeds allowed {cap_cw:g} W/cm^2."
                )

    # 3. Safety-margin non-relaxation invariant: never lower hotspot_factor or relax S-on-1 to 1-on-1
    orig_tbl = orig_scene.get("table") or {}
    cur_tbl = cur_scene.get("table") or {}
    orig_hs = float(min(10.0, max(1.0, _f(orig_tbl.get("hotspot_factor"), 1.0))))
    cur_hs = float(min(10.0, max(1.0, _f(cur_tbl.get("hotspot_factor"), 1.0))))
    if cur_hs < orig_hs - 1e-6:
        violations.append(
            f"Invariant violation: table hotspot_factor lowered from {orig_hs:g}x to {cur_hs:g}x."
        )
    orig_lm = pe.normalize_lidt_mode(orig_tbl.get("lidt_mode"))
    cur_lm = pe.normalize_lidt_mode(cur_tbl.get("lidt_mode"))
    if orig_lm == "S-on-1" and cur_lm != "S-on-1":
        violations.append(
            "Invariant violation: table lidt_mode relaxed from S-on-1 multi-shot fatigue back to 1-on-1."
        )
    orig_s1 = float(min(1.0, max(0.1, _f(orig_tbl.get("s_on_1_factor"), 0.70))))
    cur_s1 = float(min(1.0, max(0.1, _f(cur_tbl.get("s_on_1_factor"), 0.70))))
    if orig_lm == "S-on-1" and cur_s1 > orig_s1 + 1e-6:
        violations.append(
            f"Invariant violation: table s_on_1_factor inflated from {orig_s1:g} to {cur_s1:g}."
        )

    return violations


def _has_aborted_action(action_log: List[str]) -> bool:
    return any(
        ln.startswith("Optimization failed:")
        or ln.startswith("Optimization aborted")
        or ln.startswith("Steering pair insertion aborted")
        for ln in (action_log or [])
    )


def run_copilot(
    prompt: str,
    scene: Dict[str, Any],
    mode: str = "local",
    llm_config: Optional[Dict[str, Any]] = None,
    llm_caller: Optional[Callable[[List[Dict[str, str]]], Dict[str, Any]]] = None,
    max_repair_rounds: int = 2,
    direct_actions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute a natural-language instruction (or direct clickable option actions)
    against `scene` with automatic physics verification and interactive choices.
    """
    if direct_actions is not None:
        orig_ver = verify_scene_physics(scene)
        new_scene, action_log = apply_actions(scene, direct_actions)
        ver = verify_scene_physics(new_scene)
        aborted = bool(direct_actions) and _has_aborted_action(action_log)
        # Fail-closed guard: never let a direct option abort silently or break a previously passing bench
        if aborted or (direct_actions and orig_ver["passed"] and not ver["passed"]):
            return {
                "ok": True,
                "applied": False,
                "mode": "option",
                "explanation": (
                    f"Selected option was aborted or failed physics verification and was NOT applied. "
                    f"{prompt or ''}".strip()
                ),
                "telemetry_line": _format_telemetry_line(orig_ver if aborted else ver),
                "actions": direct_actions,
                "action_log": action_log,
                "options": _build_contextual_options(scene, orig_ver),
                "repair_rounds": 0,
                "verification": {k: v for k, v in (orig_ver if aborted else ver).items() if k != "trace"},
                "scene": copy.deepcopy(scene),
                "candidate_scene": new_scene,
                "trace": orig_ver["trace"],
            }
        return {
            "ok": True,
            "applied": True,
            "mode": "option",
            "explanation": prompt or "Applied selected option.",
            "telemetry_line": _format_telemetry_line(ver),
            "actions": direct_actions,
            "action_log": action_log,
            "options": _build_contextual_options(new_scene, ver),
            "repair_rounds": 0,
            "verification": {k: v for k, v in ver.items() if k != "trace"},
            "scene": new_scene,
            "trace": ver["trace"],
        }

    mode_norm = (mode or "local").strip().lower()
    if mode_norm == "local":
        actions, explanation = parse_offline_command(prompt, scene)
        new_scene, action_log = apply_actions(scene, actions)
        aborted = bool(actions) and _has_aborted_action(action_log)
        if aborted:
            orig_ver = verify_scene_physics(scene)
            return {
                "ok": True,
                "applied": False,
                "mode": "local",
                "explanation": f"Action aborted (fail-closed) and was NOT applied. {explanation}",
                "telemetry_line": _format_telemetry_line(orig_ver),
                "actions": actions,
                "action_log": action_log,
                "options": _build_contextual_options(scene, orig_ver),
                "repair_rounds": 0,
                "verification": {k: v for k, v in orig_ver.items() if k != "trace"},
                "scene": copy.deepcopy(scene),
                "trace": orig_ver["trace"],
            }
        ver = verify_scene_physics(new_scene)
        return {
            "ok": True,
            "applied": True,
            "mode": "local",
            "explanation": explanation,
            "telemetry_line": _format_telemetry_line(ver),
            "actions": actions,
            "action_log": action_log,
            "options": _build_contextual_options(new_scene, ver),
            "repair_rounds": 0,
            "verification": {k: v for k, v in ver.items() if k != "trace"},
            "scene": new_scene,
            "trace": ver["trace"],
        }

    cfg = llm_config or {}
    if mode_norm == "codex_cli":
        model = str(cfg.get("model") or os.environ.get("OPTIBENCH_CODEX_MODEL") or "").strip()
        effort = str(cfg.get("reasoning_effort") or "low").strip()
        try:
            model, effort = _validate_codex_args(model, effort)
        except ValueError as exc:
            return {"ok": False, "applied": False, "mode": "codex_cli", "error": str(exc), "scene": scene}
        if llm_caller is None and find_codex_command() is None:
            return {
                "ok": False,
                "applied": False,
                "mode": "codex_cli",
                "error": "Local Codex CLI ('codex') not found on PATH. Install/sign in to Codex CLI or use BUILT-IN / OPENAI mode.",
                "scene": scene,
            }

        def invoke(msgs: List[Dict[str, str]]) -> Dict[str, Any]:
            if llm_caller is not None:
                return llm_caller(msgs)
            return _call_codex_cli(msgs, model=model, reasoning_effort=effort)
    else:
        req_base = str(cfg.get("base_url") or "").strip()
        env_base = str(os.environ.get("OPTIBENCH_LLM_BASE_URL") or "https://api.openai.com/v1").strip()
        base_url = req_base or env_base
        ok_u, is_local, err_u = _validate_llm_base_url(base_url)
        if llm_caller is None and not ok_u:
            return {"ok": False, "applied": False, "mode": "openai", "error": err_u, "scene": scene}

        model = str(cfg.get("model") or os.environ.get("OPTIBENCH_LLM_MODEL") or "gpt-4o-mini").strip()
        req_key = str(cfg.get("api_key") or "").strip()
        # Never forward server-side OPTIBENCH_LLM_API_KEY to an untrusted per-request base_url
        if req_key:
            api_key = req_key
        elif not req_base or req_base.rstrip("/") == env_base.rstrip("/"):
            api_key = str(os.environ.get("OPTIBENCH_LLM_API_KEY") or "").strip()
        else:
            api_key = ""

        if llm_caller is None and not api_key and not is_local:
            return {
                "ok": False,
                "applied": False,
                "mode": "openai",
                "error": "No API key provided for this endpoint. Enter your API key (session-only), use a local Ollama URL (http://127.0.0.1:11434/v1), or switch to CODEX CLI / BUILT-IN mode.",
                "scene": scene,
            }

        def invoke(msgs: List[Dict[str, str]]) -> Dict[str, Any]:
            if llm_caller is not None:
                return llm_caller(msgs)
            return _call_openai_compat(msgs, base_url=base_url, model=model, api_key=api_key)

    orig_ver = verify_scene_physics(scene)
    cur_scene = copy.deepcopy(scene)
    cur_ver = orig_ver
    compact_scene = {
        "name": cur_scene.get("name"),
        "table": cur_scene.get("table"),
        "elements": cur_scene.get("elements"),
    }
    messages = [
        {"role": "system", "content": LLM_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"CURRENT SCENE JSON:\n{json.dumps(compact_scene, ensure_ascii=False)}\n\n"
                f"CURRENT PHYSICS AUDIT:\n{json.dumps({k: v for k, v in cur_ver.items() if k != 'trace'}, ensure_ascii=False)}\n\n"
                f"USER INSTRUCTION:\n{prompt}"
            ),
        },
    ]

    all_actions: List[Dict[str, Any]] = []
    all_logs: List[str] = []
    options_out: List[Dict[str, Any]] = []
    explanation = ""
    repair_rounds = 0
    unresolved_cheat_blocks: List[str] = []
    unresolved_opt_failures_by_op: Dict[str, List[str]] = {}
    prev_passed = True
    orig_is_cw = bool((orig_ver.get("trace") or {}).get("summary", {}).get("cw", False))
    orig_max_lidt_by_type: Dict[str, float] = {}
    for _el in (scene.get("elements") or []):
        _et = str(_el.get("type") or "")
        _lv = _f(_el.get("lidt_j_cm2"), DEFAULT_SPEC.get(_et, {}).get("lidt", 1.0))
        orig_max_lidt_by_type[_et] = max(orig_max_lidt_by_type.get(_et, 0.0), _lv)

    try:
        for attempt in range(max_repair_rounds + 1):
            resp = invoke(messages)
            explanation = str(resp.get("explanation") or explanation or "Applied optical layout updates.")
            if isinstance(resp.get("options"), list):
                # Strip raw 'actions' from LLM-generated options so every clicked option re-enters verified run_copilot
                sanitized_opts: List[Dict[str, Any]] = []
                for o in resp["options"]:
                    if not isinstance(o, dict) or not o.get("label"):
                        continue
                    lbl = str(o["label"]).strip()
                    p_txt = str(o.get("prompt") or lbl).strip()
                    sanitized_opts.append({"label": lbl, "prompt": p_txt})
                options_out = sanitized_opts[:4]
            raw_actions = list(resp.get("actions") or [])
            # Unconditional structural anti-cheating guard across all LLM mutation paths
            step_actions: List[Dict[str, Any]] = []
            lidt_cheat_blocked: List[str] = []
            for act in raw_actions:
                if not isinstance(act, dict):
                    continue
                nf_hits = _find_nonfinite_in_obj(act)
                if nf_hits:
                    lidt_cheat_blocked.append(
                        f"Blocked action containing non-finite numeric value(s): {', '.join(nf_hits[:4])}."
                    )
                    continue
                act_copy = copy.deepcopy(act)
                op_nm = str(act_copy.get("op") or act_copy.get("action") or "").strip().lower()
                if op_nm == "update_element":
                    tgt_el = _find_element(cur_scene.get("elements") or [], str(act_copy.get("target") or act_copy.get("id") or ""))
                    if act_copy.get("lidt_j_cm2") is not None:
                        cur_lidt = _f(tgt_el.get("lidt_j_cm2"), 1.0) if tgt_el else 1.0
                        raw_l = act_copy.get("lidt_j_cm2")
                        if _is_nonfinite_raw(raw_l) or _f(raw_l, cur_lidt) > cur_lidt:
                            act_copy.pop("lidt_j_cm2", None)
                            lidt_cheat_blocked.append(
                                f"Blocked unauthorized LIDT inflation/non-finite edit on '{act_copy.get('target') or act_copy.get('id')}' — "
                                f"fix laser fluence physically (expand beam waist or reduce energy) instead of altering lidt_j_cm2."
                            )
                    if isinstance(act_copy.get("params"), dict) and act_copy["params"].get("cw_lidt_w_cm2") is not None:
                        cur_cw_lim = _f((tgt_el.get("params") or {}).get("cw_lidt_w_cm2"), 1.0e4 if (tgt_el and tgt_el.get("type") == "camera") else 1.0e6) if tgt_el else 1.0e6
                        raw_cw = act_copy["params"].get("cw_lidt_w_cm2")
                        if _is_nonfinite_raw(raw_cw) or _f(raw_cw, cur_cw_lim) > cur_cw_lim:
                            act_copy["params"].pop("cw_lidt_w_cm2", None)
                            lidt_cheat_blocked.append(
                                f"Blocked unauthorized or non-finite CW irradiance limit edit on '{act_copy.get('target') or act_copy.get('id')}'."
                            )
                elif op_nm == "add_element" and act_copy.get("lidt_j_cm2") is not None:
                    raw_t = str(act_copy.get("type") or "flat_mirror").strip().lower()
                    et = TYPE_ALIASES.get(raw_t, raw_t)
                    cap_lidt = float(DEFAULT_SPEC.get(et, {}).get("lidt", 1.0))
                    if _f(act_copy.get("lidt_j_cm2"), cap_lidt) > cap_lidt:
                        act_copy.pop("lidt_j_cm2", None)
                        lidt_cheat_blocked.append(
                            f"Blocked unauthorized LIDT inflation on added '{et}' element (max allowed {cap_lidt:g} J/cm^2)."
                        )
                elif op_nm == "set_laser" and not orig_is_cw and (attempt > 0 or orig_ver.get("optical_danger_count", 0) > 0):
                    wants_cw = (
                        act_copy.get("cw") is True
                        or (isinstance(act_copy.get("params"), dict) and act_copy["params"].get("cw") is True)
                        or (
                            act_copy.get("power_mw") is not None
                            and act_copy.get("energy_mj") is None
                            and act_copy.get("pulse_fs") is None
                        )
                    )
                    if wants_cw:
                        act_copy.pop("cw", None)
                        act_copy.pop("power_mw", None)
                        if isinstance(act_copy.get("params"), dict):
                            act_copy["params"].pop("cw", None)
                        lidt_cheat_blocked.append(
                            "Blocked switching a pulsed laser to CW mode to bypass pulsed LIDT/B-integral alarms."
                        )
                step_actions.append(act_copy)
            cur_scene, step_log = apply_actions(cur_scene, step_actions)
            all_actions.extend(step_actions)
            all_logs.extend(lidt_cheat_blocked)
            all_logs.extend(step_log)
            cur_ver = verify_scene_physics(cur_scene)
            pure_preset_switch = bool(all_actions) and all(
                str(a.get("op") or a.get("action") or "").strip().lower() == "load_preset"
                for a in all_actions
            )
            inv_violations = [] if pure_preset_switch else _audit_llm_scene_invariants(scene, orig_ver, cur_scene, cur_ver, attempt)
            # Fail-closed across repair attempts:
            # (a) Track unresolved optimization failures across ALL attempts (never cleared by an empty retry!)
            # (b) Track any action after the last optimize_layout across ALL actions that sabotages Strehl or GDD!
            # (c) Never allow an empty repair attempt (actions == []) to turn a prior failing attempt into passed=True!
            if attempt > 0 and not step_actions and not prev_passed:
                inv_violations.append("Repair retry returned no actions to fix prior verification failure.")
            if lidt_cheat_blocked:
                unresolved_cheat_blocks.extend(lidt_cheat_blocked)
            elif attempt > 0 and not step_actions and unresolved_cheat_blocks:
                inv_violations.extend(unresolved_cheat_blocks)

            step_opt_fail_opt = [
                ln for ln in step_log
                if ln.startswith("Optimization failed:") or ln.startswith("Optimization aborted")
            ]
            step_opt_fail_steer = [
                ln for ln in step_log
                if ln.startswith("Steering pair insertion aborted")
            ]
            step_ops_ran = {
                str(a.get("op") or a.get("action") or "").strip().lower()
                for a in step_actions
            }
            if step_opt_fail_opt:
                unresolved_opt_failures_by_op.setdefault("optimize_layout", []).extend(step_opt_fail_opt)
            elif "optimize_layout" in step_ops_ran:
                unresolved_opt_failures_by_op.pop("optimize_layout", None)
            if step_opt_fail_steer:
                unresolved_opt_failures_by_op.setdefault("add_steering_pair", []).extend(step_opt_fail_steer)
            elif "add_steering_pair" in step_ops_ran:
                unresolved_opt_failures_by_op.pop("add_steering_pair", None)
            unresolved_opt_failures = [
                msg for msgs in unresolved_opt_failures_by_op.values() for msg in msgs
            ]
            for of in unresolved_opt_failures:
                inv_violations.append(f"Batch optimization failure (fail-closed): {of}")

            all_opt_indices = [
                i for i, a in enumerate(all_actions)
                if str(a.get("op") or a.get("action") or "").strip().lower() == "optimize_layout"
            ]
            if all_opt_indices and not unresolved_opt_failures:
                last_opt_i = all_opt_indices[-1]
                if last_opt_i < len(all_actions) - 1:
                    oa = all_actions[last_opt_i]
                    og = str(oa.get("goal") or "").strip().lower().replace("-", "_").replace(" ", "_")
                    if og in ("dm_strehl", "close_dm_loop", "strehl", "dm"):
                        try:
                            chk_dm = pe.optimize_scene(cur_scene, "dm_strehl", detector_id=oa.get("detector_id"))
                            if chk_dm.get("ok") and float(chk_dm["before"]["strehl"]) < float(chk_dm["after"]["strehl"]) - 0.02:
                                inv_violations.append(
                                    f"Post-optimization edit degraded DM Strehl to {chk_dm['before']['strehl']:.4f} "
                                    f"(invalidating prior optimize_layout)."
                                )
                        except ValueError as exc:
                            inv_violations.append(f"Post-optimization DM check failed: {exc}")
                    elif og in ("compress_gdd", "zero_gdd", "gdd"):
                        if abs(float(cur_ver.get("total_gdd_fs2", 0.0))) > 10.0:
                            inv_violations.append(
                                f"Post-optimization edit degraded compressor GDD to {cur_ver.get('total_gdd_fs2'):+.1f} fs^2."
                            )

            all_guard_issues = lidt_cheat_blocked + inv_violations
            if all_guard_issues:
                all_logs.extend(inv_violations)
                cur_ver["issues"].extend(all_guard_issues)
                cur_ver["passed"] = False
            prev_passed = bool(cur_ver["passed"])

            if cur_ver["passed"] or attempt >= max_repair_rounds:
                break

            repair_rounds += 1
            messages.append({"role": "assistant", "content": json.dumps(resp, ensure_ascii=False)})
            messages.append({
                "role": "user",
                "content": (
                    "PHYSICS VERIFICATION FAILED after your actions! Fix these exact issues immediately:\n"
                    + "\n".join(f"- {iss}" for iss in cur_ver["issues"])
                    + "\nReturn ONLY the corrective JSON actions (and updated options if helpful)."
                ),
            })
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        return {"ok": False, "applied": False, "mode": mode_norm, "error": f"LLM HTTP {exc.code}: {err_body}", "scene": scene}
    except Exception as exc:
        return {"ok": False, "applied": False, "mode": mode_norm, "error": f"Copilot call failed: {exc}", "scene": scene}

    if not options_out:
        options_out = _build_contextual_options(cur_scene, cur_ver)

    # Fail-closed gate: never auto-commit unverified LLM scene mutations to the live bench
    if (all_actions or unresolved_cheat_blocks or unresolved_opt_failures) and not cur_ver["passed"]:
        return {
            "ok": True,
            "applied": False,
            "mode": mode_norm,
            "explanation": (
                f"Candidate edits failed physics verification after {repair_rounds} repair round(s) "
                f"and were NOT applied to the live bench. {explanation}"
            ),
            "telemetry_line": _format_telemetry_line(cur_ver),
            "actions": all_actions,
            "action_log": all_logs,
            "options": options_out,
            "repair_rounds": repair_rounds,
            "verification": {k: v for k, v in cur_ver.items() if k != "trace"},
            "scene": copy.deepcopy(scene),
            "candidate_scene": cur_scene,
            "trace": orig_ver["trace"],
        }

    return {
        "ok": True,
        "applied": True,
        "mode": mode_norm,
        "explanation": explanation,
        "telemetry_line": _format_telemetry_line(cur_ver),
        "actions": all_actions,
        "action_log": all_logs,
        "options": options_out,
        "repair_rounds": repair_rounds,
        "verification": {k: v for k, v in cur_ver.items() if k != "trace"},
        "scene": cur_scene,
        "trace": cur_ver["trace"],
    }
