# -*- coding: utf-8 -*-
"""
OptiBench CAD v1.5 — Publication SVG/PNG, AutoCAD DXF & BOM CSV Exporters
=========================================================================
Consumes Scene JSON and `physics_engine.trace_scene(scene)` Trace Result JSON
to produce four publication- and engineering-ready deliverables:
  1. `export_publication_svg(scene, trace, theme="paper"|"dark", include_profile=True)`
  2. `export_publication_png(scene, trace, theme="paper"|"dark", dpi=300)`
  3. `export_dxf(scene, trace)` — AutoCAD R12 (AC1009) ASCII .dxf in real mm
  4. `export_bom_csv(trace)` — UTF-8-SIG BOM CSV for spreadsheets

Optical Physics Conventions:
  - Coordinate convention: (0, 0) top-left of table in mm, +x right, +y down,
    `angle_deg` clockwise from +x.
  - Reflective optics (`flat_mirror`, `focusing_mirror`, `oap`,
    `deformable_mirror`): `angle_deg` is the outward normal n-hat of the front
    high-reflection coating. The rear side (-n-hat) is rendered as an opaque
    diagonal-hatched (////) substrate with zero transmitted rays.
"""

from __future__ import annotations

import csv
import html
import io
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import numpy as np


REFLECTIVE_TYPES = frozenset({
    "flat_mirror",
    "d_mirror",
    "focusing_mirror",
    "oap",
    "deformable_mirror",
    "grating",
    "hole_mirror",
})

THEMES: Dict[str, Dict[str, str]] = {
    "paper": {
        "bg": "#FFFFFF",
        "table_fill": "#FAFBFD",
        "table_border": "#262626",
        "grid_dot": "#D4DAE3",
        "grid_major": "#E5E9F0",
        "text": "#1E242B",
        "text_muted": "#596370",
        "label_bg": "#FFFFFF",
        "label_border": "#CBD2DC",
        "leader": "#7F8A99",
        "mirror_body": "#DDE4ED",
        "mirror_edge": "#2C3E50",
        "mirror_hatch": "#607082",
        "coating_hr": "#1F4E79",
        "coating_dm": "#007A5E",
        "glass_fill": "#D8EEF8",
        "glass_edge": "#1F6E8C",
        "laser_fill": "#262D37",
        "laser_accent": "#CB4039",
        "cam_fill": "#222831",
        "cam_sensor": "#009E73",
        "target_col": "#B83227",
        "chamber": "#5A6778",
        "beam_main": "#CB4039",
        "beam_split": "#1F4E79",
        "beam_ref": "#009E73",
        "status_ok": "#00875A",
        "status_warn": "#B86B00",
        "status_danger": "#C92A2A",
        "status_blocked": "#6C757D",
        "panel_bg": "#F6F8FA",
        "axis_spine": "#343D48",
    },
    "dark": {
        "bg": "#11151B",
        "table_fill": "#151A22",
        "table_border": "#485466",
        "grid_dot": "#262F3D",
        "grid_major": "#1E2631",
        "text": "#E6ECF5",
        "text_muted": "#94A1B3",
        "label_bg": "#19202A",
        "label_border": "#364254",
        "leader": "#6D7D94",
        "mirror_body": "#253040",
        "mirror_edge": "#8CA2BE",
        "mirror_hatch": "#6C829E",
        "coating_hr": "#58A6FF",
        "coating_dm": "#2DD4BF",
        "glass_fill": "#1D3849",
        "glass_edge": "#5BC0EB",
        "laser_fill": "#232B36",
        "laser_accent": "#FF6B63",
        "cam_fill": "#222B38",
        "cam_sensor": "#2DD4BF",
        "target_col": "#FF7B72",
        "chamber": "#7B8CA3",
        "beam_main": "#FF5A52",
        "beam_split": "#58A6FF",
        "beam_ref": "#2DD4BF",
        "status_ok": "#2DD4BF",
        "status_warn": "#F59E0B",
        "status_danger": "#FF5A52",
        "status_blocked": "#8B949E",
        "panel_bg": "#171C24",
        "axis_spine": "#94A1B3",
    },
}

def _clean_text(text: Any) -> str:
    return "" if text is None else str(text)


def _get_theme(theme: str) -> Dict[str, str]:
    key = "dark" if str(theme or "").lower().strip() == "dark" else "paper"
    return THEMES[key]


def _unit_normal_tangent(angle_deg: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return outward normal n_hat and tangent t_hat for clockwise angle_deg from +x."""
    rad = math.radians(float(angle_deg or 0.0))
    nx, ny = math.cos(rad), math.sin(rad)
    tx, ty = -ny, nx
    return (nx, ny), (tx, ty)


def _mirror_geometry(el: Dict[str, Any]) -> Dict[str, Any]:
    """Compute front reflective surface polyline and rear opaque substrate polygon."""
    cx = float(el.get("x", 0.0))
    cy = float(el.get("y", 0.0))
    ang = float(el.get("angle_deg", 0.0))
    diam = max(12.0, float(el.get("diameter_mm") or 50.8))
    thick = max(7.0, float(el.get("thickness_mm") or max(8.0, 0.18 * diam)))
    (nx, ny), (tx, ty) = _unit_normal_tangent(ang)

    etype = str(el.get("type", "flat_mirror"))
    params = el.get("params") or {}
    if etype == "d_mirror":
        cut_frac = float(np.clip(float(params.get("cut_fraction") or 0.5), 0.25, 0.85))
        diam = max(1.0, diam * cut_frac)
    fl = el.get("focal_length_mm") or params.get("efl_mm") or params.get("focal_length_mm")
    is_curved = etype in ("focusing_mirror", "oap")

    # Front reflective curve: subtle concave sag bowing slightly toward +n_hat at rim
    # while passing directly through (cx, cy) at center so ray hits meet the front coating.
    n_pts = 17 if is_curved else 2
    s_vals = np.linspace(-0.5 * diam, 0.5 * diam, n_pts)
    sag_max = min(3.2, 0.06 * diam, 0.35 * thick) if is_curved else 0.0
    front_pts: List[Tuple[float, float]] = []
    for s in s_vals:
        u = (2.0 * s / diam) if diam > 0 else 0.0
        sag = sag_max * (u * u)  # 0 at center (cx, cy), +sag_max toward +n_hat at rim
        px = cx + s * tx + sag * nx
        py = cy + s * ty + sag * ny
        front_pts.append((float(px), float(py)))

    # Rear flat backplate strictly along -n_hat behind center by `thick`
    p_back_pos = (cx + 0.5 * diam * tx - thick * nx, cy + 0.5 * diam * ty - thick * ny)
    p_back_neg = (cx - 0.5 * diam * tx - thick * nx, cy - 0.5 * diam * ty - thick * ny)
    poly = list(front_pts) + [p_back_pos, p_back_neg]
    return {
        "cx": cx,
        "cy": cy,
        "nx": nx,
        "ny": ny,
        "tx": tx,
        "ty": ty,
        "diam": diam,
        "thick": thick,
        "is_curved": is_curved,
        "front_pts": front_pts,
        "substrate_poly": poly,
    }


def _find_endpoint_normal(
    px: float, py: float, ux: float, uy: float, elements: Optional[List[Dict[str, Any]]]
) -> Optional[Tuple[float, float]]:
    """Find surface unit normal (mx, my) of an optical element intersecting endpoint (px, py)."""
    if not elements:
        return None
    best_d = 1e9
    best_n: Optional[Tuple[float, float]] = None
    for el in elements:
        etype = str(el.get("type") or "")
        if etype == "chamber":
            continue
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        diam = max(12.0, float(el.get("diameter_mm") or 50.8))
        ang = float(el.get("angle_deg", 0.0))
        (nx, ny), (tx, ty) = _unit_normal_tangent(ang)
        # Check perpendicular distance to element's front plane passing through (cx, cy)
        dx, dy = px - cx, py - cy
        d_norm = abs(dx * nx + dy * ny)
        d_tang = abs(dx * tx + dy * ty)
        if d_norm <= max(3.5, 0.25 * float(el.get("thickness_mm") or 8.0)) and d_tang <= 0.55 * diam + 2.0:
            if d_norm < best_d and abs(ux * nx + uy * ny) > 0.20:
                best_d = d_norm
                best_n = (nx, ny)
    return best_n


def _sample_segment_envelope(
    seg: Dict[str, Any],
    n_samples: int = 29,
    elements: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return centerline points (N,2), upper envelope (N,2), and lower envelope (N,2) in mm.

    When `elements` is supplied, beam envelope endpoints are mitered flush against tilted
    mirror / splitter / detector front planes so wide off-normal beams never poke behind
    opaque hatched mirror substrates.
    """
    x1, y1 = float(seg.get("x1", 0.0)), float(seg.get("y1", 0.0))
    x2, y2 = float(seg.get("x2", x1)), float(seg.get("y2", y1))
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        pt = np.array([[x1, y1]], dtype=float)
        return pt, pt, pt

    ux, uy = dx / length, dy / length
    px, py = -uy, ux  # perpendicular normal

    w1 = abs(float(seg.get("w1_mm") if seg.get("w1_mm") is not None else 2.0))
    w2 = abs(float(seg.get("w2_mm") if seg.get("w2_mm") is not None else w1))
    t = np.linspace(0.0, 1.0, n_samples)
    s = t * length

    # Check if segment carries complex Gaussian q1 or internal waist
    q1_re = seg.get("q1_re")
    q1_im = seg.get("q1_im")
    wl_nm = float(seg.get("wavelength_nm") or 800.0)
    wx = seg.get("waist_x")
    wy = seg.get("waist_y")
    ww = seg.get("waist_w_mm")

    w_arr: Optional[np.ndarray] = None
    if q1_re is not None and q1_im is not None and float(q1_im) > 1e-6:
        zr = float(q1_im)
        s_waist = -float(q1_re)
        denom0 = math.sqrt(1.0 + (s_waist / zr) ** 2)
        w0_eff = w1 / denom0 if denom0 > 0 else math.sqrt(wl_nm * 1e-6 * zr / math.pi)
        w_arr = w0_eff * np.sqrt(1.0 + ((s - s_waist) / zr) ** 2)
    elif wx is not None and wy is not None and ww is not None:
        proj = (float(wx) - x1) * ux + (float(wy) - y1) * uy
        if 0.02 * length < proj < 0.98 * length:
            w0_v = max(0.05, float(ww))
            left_scale = math.sqrt(max(0.0, w1 * w1 - w0_v * w0_v)) / max(1e-3, proj)
            right_scale = math.sqrt(max(0.0, w2 * w2 - w0_v * w0_v)) / max(1e-3, length - proj)
            slope = np.where(s <= proj, left_scale, right_scale)
            w_arr = np.sqrt(w0_v * w0_v + (slope * (s - proj)) ** 2)

    if w_arr is None:
        w_arr = (1.0 - t) * w1 + t * w2

    # Minimum visual half-width (0.45 mm) so micron-scale focal waists remain crisp cones
    vis_w = np.maximum(w_arr, 0.45)

    # Oblique surface miter shifts at start (t=0) and end (t=1):
    # ((x_end + eta * p + ds * u) - x_end) . m = 0  =>  ds = -eta * (p . m) / (u . m)
    ds1_up = ds1_lo = 0.0
    ds2_up = ds2_lo = 0.0
    max_miter = 0.36 * length
    n1 = _find_endpoint_normal(x1, y1, ux, uy, elements)
    if n1 is not None:
        slope1 = max(-1.75, min(1.75, -(px * n1[0] + py * n1[1]) / (ux * n1[0] + uy * n1[1])))
        ds1_up = max(-max_miter, min(max_miter, float(vis_w[0]) * slope1))
        ds1_lo = -ds1_up
    n2 = _find_endpoint_normal(x2, y2, ux, uy, elements)
    if n2 is not None:
        slope2 = max(-1.75, min(1.75, -(px * n2[0] + py * n2[1]) / (ux * n2[0] + uy * n2[1])))
        ds2_up = max(-max_miter, min(max_miter, float(vis_w[-1]) * slope2))
        ds2_lo = -ds2_up

    s_up = (1.0 - t) * ds1_up + t * (length + ds2_up)
    s_lo = (1.0 - t) * ds1_lo + t * (length + ds2_lo)

    center = np.column_stack([x1 + s * ux, y1 + s * uy])
    upper = np.column_stack([x1 + s_up * ux + vis_w * px, y1 + s_up * uy + vis_w * py])
    lower = np.column_stack([x1 + s_lo * ux - vis_w * px, y1 + s_lo * uy - vis_w * py])
    return center, upper, lower


def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _seg_intersects_box(
    x1: float, y1: float, x2: float, y2: float,
    box: Tuple[float, float, float, float], pad: float = 0.0
) -> bool:
    """Return True if segment (x1,y1)-(x2,y2) passes through padded AABB `box`."""
    bx0, by0, bx1, by1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    if max(x1, x2) < bx0 or min(x1, x2) > bx1 or max(y1, y2) < by0 or min(y1, y2) > by1:
        return False
    # Sample 7 points along segment + check distances from box corners/midpoints to segment
    for u in (0.0, 0.16, 0.33, 0.5, 0.67, 0.84, 1.0):
        px = x1 + u * (x2 - x1)
        py = y1 + u * (y2 - y1)
        if bx0 <= px <= bx1 and by0 <= py <= by1:
            return True
    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    for qx, qy in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, cy), (bx1, cy), (cx, by0), (cx, by1)):
        if _pt_seg_dist(qx, qy, x1, y1, x2, y2) <= max(1.0, 0.35 * pad):
            return True
    return False


def _boxes_overlap(a: Tuple[float, float, float, float],
                   b: Tuple[float, float, float, float], pad: float = 4.0) -> bool:
    return not (
        a[2] + pad < b[0]
        or b[2] + pad < a[0]
        or a[3] + pad < b[1]
        or b[3] + pad < a[1]
    )


def _worst_hit_map(hits: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index highest-severity (or main-branch) hit per element_id."""
    rank = {"OK": 0, "WARN": 1, "DANGER": 2, "BLOCKED": 3}
    hmap: Dict[str, Dict[str, Any]] = {}
    for h in hits:
        eid = str(h.get("element_id") or "")
        if not eid:
            continue
        prev = hmap.get(eid)
        if prev is None:
            hmap[eid] = h
        else:
            r_new = rank.get(str(h.get("status") or "OK"), 0)
            r_old = rank.get(str(prev.get("status") or "OK"), 0)
            if r_new > r_old or (r_new == r_old and h.get("branch") == "main" and prev.get("branch") != "main"):
                hmap[eid] = h
    return hmap


def _format_element_tag(el: Dict[str, Any], hit_map: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """Return (primary_label, concise_non_redundant_sub_tag) for an optical element."""
    eid = str(el.get("id") or "")
    lbl = _clean_text(el.get("label") or eid or el.get("type") or "Optic")
    lbl_low = lbl.lower()
    etype = str(el.get("type") or "")
    params = el.get("params") or {}
    fl = el.get("focal_length_mm") or params.get("efl_mm")

    sub = ""
    if etype in ("focusing_mirror", "oap", "lens"):
        if params.get("is_objective") and params.get("na") and "na " not in lbl_low:
            sub = f"Obj. NA {float(params['na']):.2f}"
        elif fl and "f=" not in lbl_low and "efl" not in lbl_low and not params.get("is_objective"):
            sub = f"f={float(fl):g} mm"
    elif etype == "laser_source":
        wl = params.get("wavelength_nm")
        p_fs = params.get("pulse_fs")
        parts = []
        if wl and "nm" not in lbl_low:
            parts.append(f"{float(wl):g} nm")
        if p_fs and float(p_fs) < 1e6 and "fs" not in lbl_low:
            parts.append(f"{float(p_fs):g} fs")
        sub = " · ".join(parts)
    elif etype == "filter":
        if params.get("is_isolator"):
            iso = params.get("isolation_db")
            if iso and "db" not in lbl_low:
                sub = f"{float(iso):g} dB Isolator"
        else:
            bw = params.get("bandwidth_nm") or params.get("fwhm_nm")
            if bw and "nm" not in lbl_low:
                sub = f"Δλ={float(bw):g} nm"
    elif etype == "deformable_mirror":
        n_act = params.get("actuators") or params.get("n_actuators")
        if n_act and "act" not in lbl_low:
            sub = f"{n_act}-Act. DM"

    hit = hit_map.get(eid)
    if hit and hit.get("status") in ("WARN", "DANGER", "BLOCKED"):
        st = str(hit["status"])
        # For a unidirectional isolator, reverse return rejection is expected protection
        if etype == "filter" and params.get("is_isolator") and st == "BLOCKED":
            tag = "[Return Guard ON]"
        else:
            tag = f"[{st}]"
        sub = f"{sub} {tag}".strip()
    return lbl, _clean_text(sub)


def _layout_labels(
    elements: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    hit_map: Dict[str, Dict[str, Any]],
    table_w: float,
    table_h: float,
) -> List[Dict[str, Any]]:
    """Deterministic collision-avoiding label layout in table mm coordinates."""
    placed_boxes: List[Tuple[float, float, float, float]] = []
    optic_boxes: List[Tuple[float, float, float, float]] = []
    for el in elements:
        if el.get("type") == "chamber":
            continue
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        r = 0.5 * max(20.0, float(el.get("diameter_mm") or 40.0)) + 6.0
        optic_boxes.append((cx - r, cy - r, cx + r, cy + r))

    mm_per_pt = max(1.0, table_w / 850.0)
    results: List[Dict[str, Any]] = []
    for el in elements:
        etype = str(el.get("type") or "")
        if etype == "chamber":
            params = el.get("params") or {}
            cw = float(params.get("width_mm") or el.get("diameter_mm") or 300.0)
            ch = float(params.get("height_mm") or el.get("clear_aperture_mm") or 200.0)
            cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
            lbl = _clean_text(el.get("label") or "Vacuum Chamber")
            ch_lx = cx - 0.5 * cw + 12.0
            ch_ly = cy - 0.5 * ch + 12.0
            ch_w = len(lbl) * (5.1 * mm_per_pt) + 12.0 * mm_per_pt
            ch_h = 18.0 * mm_per_pt
            placed_boxes.append((ch_lx - 4.0, ch_ly - 4.0, ch_lx + ch_w, ch_ly + ch_h))
            results.append({
                "element": el,
                "is_chamber": True,
                "label": lbl,
                "sub": "",
                "lx": ch_lx,
                "ly": ch_ly,
                "ax": cx,
                "ay": cy,
                "leader": False,
            })
            continue

        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        diam = max(18.0, float(el.get("diameter_mm") or 40.0))
        lbl, sub = _format_element_tag(el, hit_map)

        # Calibrated pill size matching both SVG and 300-DPI Matplotlib text bounding box
        char_w = 4.85 * mm_per_pt
        max_chars = max(len(lbl), int(0.90 * len(sub)))
        bw = max(44.0 * mm_per_pt, max_chars * char_w + 14.0 * mm_per_pt)
        bh = (26.5 if sub else 17.0) * mm_per_pt

        ang = float(el.get("angle_deg") or 0.0)
        (nx, ny), _ = _unit_normal_tangent(ang)
        if etype in REFLECTIVE_TYPES or etype in ("camera", "laser_source"):
            pref_ang = math.degrees(math.atan2(-ny, -nx))
        else:
            pref_ang = -90.0

        cand_angles = [
            pref_ang + d
            for d in (0.0, 24.0, -24.0, 48.0, -48.0, 72.0, -72.0, 95.0, -95.0,
                      120.0, -120.0, 145.0, -145.0, 180.0)
        ] + [-90.0, 90.0, 0.0, 180.0]

        radii = [
            0.5 * diam + 21.0 * mm_per_pt,
            0.5 * diam + 38.0 * mm_per_pt,
            0.5 * diam + 58.0 * mm_per_pt,
            0.5 * diam + 82.0 * mm_per_pt,
            0.5 * diam + 108.0 * mm_per_pt,
        ]

        best_cost = 1e18
        best_pos = (cx, cy - 0.5 * diam - 24.0 * mm_per_pt)
        best_r = radii[0]

        for r in radii:
            for ca in cand_angles:
                cr = math.radians(ca)
                lx = cx + r * math.cos(cr)
                ly = cy + r * math.sin(cr)
                box = (lx - 0.5 * bw, ly - 0.5 * bh, lx + 0.5 * bw, ly + 0.5 * bh)

                cost = 0.10 * r
                # Prefer rear side of mirrors/cameras/sources so front optical cones stay clean
                if etype in REFLECTIVE_TYPES or etype in ("camera", "laser_source"):
                    dot_front = math.cos(cr) * nx + math.sin(cr) * ny
                    if dot_front > 0.15:
                        cost += 260.0 * dot_front

                # Penalty for overflowing table bounds
                margin = 7.0
                if box[0] < margin or box[2] > table_w - margin or box[1] < margin or box[3] > table_h - margin:
                    over = (
                        max(0.0, margin - box[0])
                        + max(0.0, box[2] - (table_w - margin))
                        + max(0.0, margin - box[1])
                        + max(0.0, box[3] - (table_h - margin))
                    )
                    cost += 45.0 * over + 900.0

                # Heavy penalty for overlapping placed labels
                for pb in placed_boxes:
                    if _boxes_overlap(box, pb, pad=4.5 * mm_per_pt):
                        cost += 30000.0

                # Heavy penalty for overlapping any optic body
                for ob in optic_boxes:
                    if _boxes_overlap(box, ob, pad=2.5 * mm_per_pt):
                        cost += 16000.0

                # Full AABB-vs-beam-segment intersection penalty
                for seg in segments:
                    sx1, sy1 = float(seg.get("x1", 0.0)), float(seg.get("y1", 0.0))
                    sx2, sy2 = float(seg.get("x2", 0.0)), float(seg.get("y2", 0.0))
                    w_beam = max(float(seg.get("w1_mm") or 2.0), float(seg.get("w2_mm") or 2.0))
                    if _seg_intersects_box(sx1, sy1, sx2, sy2, box, pad=w_beam + 3.5):
                        d_center = _pt_seg_dist(lx, ly, sx1, sy1, sx2, sy2)
                        cost += 9500.0 + max(0.0, 80.0 - d_center) * 40.0

                if cost < best_cost:
                    best_cost = cost
                    best_pos = (lx, ly)
                    best_r = r

        lx, ly = best_pos
        # Gentle clamp so label box never clips off canvas edge
        lx = max(0.5 * bw + 4.0, min(table_w - 0.5 * bw - 4.0, lx))
        ly = max(0.5 * bh + 4.0, min(table_h - 0.5 * bh - 4.0, ly))
        final_box = (lx - 0.5 * bw, ly - 0.5 * bh, lx + 0.5 * bw, ly + 0.5 * bh)
        placed_boxes.append(final_box)
        results.append({
            "element": el,
            "is_chamber": False,
            "label": lbl,
            "sub": sub,
            "lx": lx,
            "ly": ly,
            "bw": bw,
            "bh": bh,
            "ax": cx,
            "ay": cy,
            "leader": math.hypot(lx - cx, ly - cy) > (0.5 * diam + 27.0 * mm_per_pt),
        })
    return results


# ==============================================================================
# 1. PUBLICATION VECTOR SVG EXPORTER
# ==============================================================================
def export_publication_svg(
    scene: Dict[str, Any],
    trace: Dict[str, Any],
    theme: str = "paper",
    include_profile: bool = True,
    include_grid: bool = True,
) -> str:
    """Render an Optica / Nature Photonics / Lab-v4.1 publication-grade vector SVG."""
    pal = _get_theme(theme)
    tbl = scene.get("table") or {}
    tw = float(tbl.get("width_mm") or 1200.0)
    th = float(tbl.get("height_mm") or 600.0)
    grid_mm = max(10.0, float(tbl.get("grid_mm") or 25.0))

    elements: List[Dict[str, Any]] = list(scene.get("elements") or [])
    segments: List[Dict[str, Any]] = list((trace or {}).get("segments") or [])
    hits: List[Dict[str, Any]] = list((trace or {}).get("hits") or [])
    profile: List[Dict[str, Any]] = list((trace or {}).get("profile") or [])
    summary: Dict[str, Any] = dict((trace or {}).get("summary") or {})

    hit_map = _worst_hit_map(hits)

    pad_x = 45.0
    hdr_h = 52.0
    prof_h = 175.0 if (include_profile and len(profile) >= 2) else 0.0
    ftr_h = 42.0
    vw = tw + 2.0 * pad_x
    vh = hdr_h + th + ftr_h + prof_h + 20.0
    ox, oy = pad_x, hdr_h

    out: List[str] = []
    out.append('<?xml version="1.0" encoding="UTF-8"?>')
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw:.1f} {vh:.1f}" '
        f'width="{vw:.1f}mm" height="{vh:.1f}mm" '
        f'font-family="Calibri, Malgun Gothic, Segoe UI, Arial, sans-serif">'
    )

    # Defs: opaque diagonal mirror hatch pattern + arrow markers
    out.append("<defs>")
    out.append(
        f'<pattern id="mirrorHatch" width="6" height="6" patternTransform="rotate(45 0 0)" '
        f'patternUnits="userSpaceOnUse">'
        f'<rect width="6" height="6" fill="{pal["mirror_body"]}"/>'
        f'<line x1="0" y1="0" x2="0" y2="6" stroke="{pal["mirror_hatch"]}" stroke-width="1.5"/>'
        f'</pattern>'
    )
    for bid, bcol in [("main", pal["beam_main"]), ("split", pal["beam_split"]), ("ref", pal["beam_ref"])]:
        out.append(
            f'<marker id="arr_{bid}" viewBox="0 0 10 10" refX="6" refY="5" '
            f'markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{bcol}"/></marker>'
        )
    out.append("</defs>")

    # Background & Title Header
    out.append(f'<rect x="0" y="0" width="{vw:.1f}" height="{vh:.1f}" fill="{pal["bg"]}"/>')
    scene_title = html.escape(_clean_text(scene.get("name") or "OptiBench Optical Layout"))
    out.append(
        f'<text x="{ox:.1f}" y="26" fill="{pal["text"]}" font-size="17" font-weight="700">'
        f'{scene_title}</text>'
    )

    # Summary KPI strip in header
    kpis = [f"Table: {tw:g} × {th:g} mm"]
    if summary.get("total_opl_mm") is not None:
        kpis.append(f"OPL: {float(summary['total_opl_mm']):.1f} mm")
    if summary.get("min_waist_um") is not None:
        kpis.append(f"Min w₀: {float(summary['min_waist_um']):.2f} µm")
    if summary.get("max_a0") is not None and float(summary.get("max_a0") or 0.0) > 1e-3:
        kpis.append(f"Peak a₀: {float(summary['max_a0']):.3g}")
    out.append(
        f'<text x="{ox:.1f}" y="43" fill="{pal["text_muted"]}" font-size="11.5">'
        f'{html.escape("   |   ".join(kpis))}</text>'
    )

    # Optical Table Canvas
    out.append(
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{tw:.1f}" height="{th:.1f}" '
        f'fill="{pal["table_fill"]}" stroke="{pal["table_border"]}" stroke-width="1.8"/>'
    )

    # 25-mm M6 Metric Grid (light major lines every 100 mm + M6 hole dots every grid_mm)
    if include_grid:
        out.append('<g id="table_grid">')
        gx = grid_mm
        while gx < tw - 1e-3:
            if abs(gx % 100.0) < 1e-3:
                out.append(
                    f'<line x1="{ox + gx:.1f}" y1="{oy:.1f}" x2="{ox + gx:.1f}" y2="{oy + th:.1f}" '
                    f'stroke="{pal["grid_major"]}" stroke-width="0.6"/>'
                )
            gx += grid_mm
        gy = grid_mm
        while gy < th - 1e-3:
            if abs(gy % 100.0) < 1e-3:
                out.append(
                    f'<line x1="{ox:.1f}" y1="{oy + gy:.1f}" x2="{ox + tw:.1f}" y2="{oy + gy:.1f}" '
                    f'stroke="{pal["grid_major"]}" stroke-width="0.6"/>'
                )
            gy += grid_mm
        # M6 screw-hole dots (subsample slightly only if >3000 holes to keep SVG lightweight)
        step = grid_mm if (tw / grid_mm) * (th / grid_mm) <= 3200 else grid_mm * 2.0
        xs = np.arange(step, tw, step)
        ys = np.arange(step, th, step)
        dots = [f"M{ox + x:.1f},{oy + y:.1f}h0.01" for x in xs for y in ys]
        if dots:
            out.append(
                f'<path d="{" ".join(dots)}" stroke="{pal["grid_dot"]}" '
                f'stroke-width="1.5" stroke-linecap="round" fill="none"/>'
            )
        out.append("</g>")

    # Layer 1: Vacuum Chambers (dashed boxes behind beams & optics)
    out.append('<g id="vacuum_chambers">')
    for el in elements:
        if el.get("type") != "chamber":
            continue
        params = el.get("params") or {}
        cw = float(params.get("width_mm") or el.get("diameter_mm") or 300.0)
        ch = float(params.get("height_mm") or el.get("clear_aperture_mm") or 200.0)
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        out.append(
            f'<rect x="{ox + cx - 0.5 * cw:.2f}" y="{oy + cy - 0.5 * ch:.2f}" '
            f'width="{cw:.2f}" height="{ch:.2f}" fill="none" stroke="{pal["chamber"]}" '
            f'stroke-width="1.6" stroke-dasharray="8,5"/>'
        )
    out.append("</g>")

    # Layer 2: Gaussian Beam Envelopes & Centerline Rays (drawn before mirror substrates so
    # front reflective coatings cap beam endpoints cleanly with 0 pixels behind mirrors!)
    out.append('<g id="optical_beams">')
    # Draw split & ref first, main beam on top
    branch_order = {"split": 0, "return": 0, "ref": 1, "main": 2}
    sorted_segs = sorted(segments, key=lambda s: branch_order.get(str(s.get("branch", "main")), 1))
    for seg in sorted_segs:
        br = str(seg.get("branch") or "main").lower()
        if br == "ref":
            bcol, alpha, lw, dash, mk = pal["beam_ref"], "0.22", 1.25, "", "arr_ref"
        elif br in ("split", "return", "witness"):
            bcol, alpha, lw, dash, mk = pal["beam_split"], "0.18", 1.35, ' stroke-dasharray="6,3"', "arr_split"
        else:
            bcol, alpha, lw, dash, mk = pal["beam_main"], "0.24", 1.85, "", "arr_main"

        center, upper, lower = _sample_segment_envelope(seg, elements=elements)
        if len(center) < 2:
            continue
        poly_pts = np.vstack([upper, lower[::-1]])
        pts_str = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in poly_pts)
        out.append(f'<polygon points="{pts_str}" fill="{bcol}" fill-opacity="{alpha}" stroke="none"/>')

        # Centerline + midpoint directional arrow
        x1, y1 = center[0]
        x2, y2 = center[-1]
        xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        out.append(
            f'<line x1="{ox + x1:.2f}" y1="{oy + y1:.2f}" x2="{ox + xm:.2f}" y2="{oy + ym:.2f}" '
            f'stroke="{bcol}" stroke-width="{lw}"{dash} marker-end="url(#{mk})"/>'
        )
        out.append(
            f'<line x1="{ox + xm:.2f}" y1="{oy + ym:.2f}" x2="{ox + x2:.2f}" y2="{oy + y2:.2f}" '
            f'stroke="{bcol}" stroke-width="{lw}"{dash}/>'
        )
        if br == "ref":
            # Converging reference-beam focus marker on off-axis detector plane
            out.append(
                f'<circle cx="{ox + x2:.2f}" cy="{oy + y2:.2f}" r="2.1" fill="{bcol}"/>'
            )
    out.append("</g>")

    # Layer 3: Optical Elements (Opaque Hatched Mirrors, Lenses, Splitters, Cameras, Sources)
    out.append('<g id="optical_elements">')
    for el in elements:
        etype = str(el.get("type") or "")
        if etype == "chamber":
            continue
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        ang = float(el.get("angle_deg") or 0.0)
        diam = max(14.0, float(el.get("diameter_mm") or 40.0))
        thick = max(7.0, float(el.get("thickness_mm") or 8.0))
        (nx, ny), (tx, ty) = _unit_normal_tangent(ang)

        if etype in REFLECTIVE_TYPES:
            mg = _mirror_geometry(el)
            poly_s = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in mg["substrate_poly"])
            out.append(
                f'<polygon points="{poly_s}" fill="url(#mirrorHatch)" '
                f'stroke="{pal["mirror_edge"]}" stroke-width="1.3" stroke-linejoin="round"/>'
            )
            coat_col = (
                pal["coating_dm"] if etype == "deformable_mirror" else pal["coating_hr"]
            )
            f_pts = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in mg["front_pts"])
            out.append(
                f'<polyline points="{f_pts}" fill="none" stroke="{coat_col}" '
                f'stroke-width="3.0" stroke-linecap="round"/>'
            )
            if etype == "deformable_mirror":
                for frac in (-0.32, -0.11, 0.11, 0.32):
                    ax1 = ox + cx + frac * diam * tx - mg["thick"] * nx
                    ay1 = oy + cy + frac * diam * ty - mg["thick"] * ny
                    out.append(
                        f'<line x1="{ax1:.2f}" y1="{ay1:.2f}" '
                        f'x2="{ax1 - 4.5 * nx:.2f}" y2="{ay1 - 4.5 * ny:.2f}" '
                        f'stroke="{pal["coating_dm"]}" stroke-width="2.0"/>'
                    )

        elif etype == "beamsplitter":
            ht, hd = 0.5 * thick, 0.5 * diam
            corners = [
                (cx - hd * tx + ht * nx, cy - hd * ty + ht * ny),
                (cx + hd * tx + ht * nx, cy + hd * ty + ht * ny),
                (cx + hd * tx - ht * nx, cy + hd * ty - ht * ny),
                (cx - hd * tx - ht * nx, cy - hd * ty - ht * ny),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["glass_fill"]}" fill-opacity="0.72" '
                f'stroke="{pal["glass_edge"]}" stroke-width="1.3"/>'
            )
            out.append(
                f'<line x1="{ox + cx - hd * tx:.2f}" y1="{oy + cy - hd * ty:.2f}" '
                f'x2="{ox + cx + hd * tx:.2f}" y2="{oy + cy + hd * ty:.2f}" '
                f'stroke="{pal["glass_edge"]}" stroke-width="1.6"/>'
            )

        elif etype == "pbs":
            hs = 0.5 * max(diam, thick)
            # Cube sides aligned at 45 deg to diagonal normal (nx, ny)
            c45 = math.sqrt(0.5)
            ux = c45 * (nx - tx)
            uy = c45 * (ny - ty)
            vx = c45 * (nx + tx)
            vy = c45 * (ny + ty)
            corners = [
                (cx + hs * ux + hs * vx, cy + hs * uy + hs * vy),
                (cx - hs * ux + hs * vx, cy - hs * uy + hs * vy),
                (cx - hs * ux - hs * vx, cy - hs * uy - hs * vy),
                (cx + hs * ux - hs * vx, cy + hs * uy - hs * vy),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["glass_fill"]}" fill-opacity="0.78" '
                f'stroke="{pal["glass_edge"]}" stroke-width="1.4"/>'
            )
            out.append(
                f'<line x1="{ox + cx - hs * math.sqrt(2.0) * tx:.2f}" y1="{oy + cy - hs * math.sqrt(2.0) * ty:.2f}" '
                f'x2="{ox + cx + hs * math.sqrt(2.0) * tx:.2f}" y2="{oy + cy + hs * math.sqrt(2.0) * ty:.2f}" '
                f'stroke="{pal["coating_dm"]}" stroke-width="2.0" stroke-dasharray="4 2"/>'
            )

        elif etype == "waveplate":
            ht, hd = max(2.5, 0.5 * thick), 0.5 * diam
            corners = [
                (cx - hd * tx + ht * nx, cy - hd * ty + ht * ny),
                (cx + hd * tx + ht * nx, cy + hd * ty + ht * ny),
                (cx + hd * tx - ht * nx, cy + hd * ty - ht * ny),
                (cx - hd * tx - ht * nx, cy - hd * ty - ht * ny),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["coating_dm"]}" fill-opacity="0.28" '
                f'stroke="{pal["coating_dm"]}" stroke-width="1.5"/>'
            )

        elif etype == "lens":
            p_top = (ox + cx - 0.5 * diam * tx, oy + cy - 0.5 * diam * ty)
            p_bot = (ox + cx + 0.5 * diam * tx, oy + cy + 0.5 * diam * ty)
            bulge = max(5.5, 0.22 * diam)
            c1 = (ox + cx + bulge * nx, oy + cy + bulge * ny)
            c2 = (ox + cx - bulge * nx, oy + cy - bulge * ny)
            out.append(
                f'<path d="M {p_top[0]:.2f} {p_top[1]:.2f} '
                f'Q {c1[0]:.2f} {c1[1]:.2f} {p_bot[0]:.2f} {p_bot[1]:.2f} '
                f'Q {c2[0]:.2f} {c2[1]:.2f} {p_top[0]:.2f} {p_top[1]:.2f} Z" '
                f'fill="{pal["glass_fill"]}" fill-opacity="0.82" '
                f'stroke="{pal["glass_edge"]}" stroke-width="1.5"/>'
            )

        elif etype == "laser_source":
            hlen, hwid = max(46.0, 1.15 * diam), max(24.0, 0.65 * diam)
            # Laser body extends backward (-nx, -ny) so emission port sits right at (cx, cy)
            corners = [
                (cx - 0.5 * hwid * tx, cy - 0.5 * hwid * ty),
                (cx + 0.5 * hwid * tx, cy + 0.5 * hwid * ty),
                (cx + 0.5 * hwid * tx - hlen * nx, cy + 0.5 * hwid * ty - hlen * ny),
                (cx - 0.5 * hwid * tx - hlen * nx, cy - 0.5 * hwid * ty - hlen * ny),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["laser_fill"]}" '
                f'stroke="{pal["mirror_edge"]}" stroke-width="1.4"/>'
            )
            out.append(
                f'<line x1="{ox + corners[0][0]:.2f}" y1="{oy + corners[0][1]:.2f}" '
                f'x2="{ox + corners[1][0]:.2f}" y2="{oy + corners[1][1]:.2f}" '
                f'stroke="{pal["laser_accent"]}" stroke-width="3.2"/>'
            )

        elif etype == "camera":
            hw = 0.5 * diam
            sw = min(0.86 * diam, max(12.0, float((el.get("params") or {}).get("sensor_width_mm") or 0.65 * diam)))
            cd = max(14.0, 1.2 * thick)
            corners = [
                (cx - hw * tx, cy - hw * ty),
                (cx + hw * tx, cy + hw * ty),
                (cx + hw * tx - cd * nx, cy + hw * ty - cd * ny),
                (cx - hw * tx - cd * nx, cy - hw * ty - cd * ny),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["cam_fill"]}" '
                f'stroke="{pal["mirror_edge"]}" stroke-width="1.3"/>'
            )
            out.append(
                f'<line x1="{ox + cx - 0.5 * sw * tx:.2f}" y1="{oy + cy - 0.5 * sw * ty:.2f}" '
                f'x2="{ox + cx + 0.5 * sw * tx:.2f}" y2="{oy + cy + 0.5 * sw * ty:.2f}" '
                f'stroke="{pal["cam_sensor"]}" stroke-width="3.2"/>'
            )

        elif etype == "target":
            role = str((el.get("params") or {}).get("role") or "")
            if role == "beam_dump":
                hw = 0.5 * diam
                cd = max(13.0, 1.15 * thick)
                corners = [
                    (cx - hw * tx, cy - hw * ty),
                    (cx + hw * tx, cy + hw * ty),
                    (cx + hw * tx - cd * nx, cy + hw * ty - cd * ny),
                    (cx - hw * tx - cd * nx, cy - hw * ty - cd * ny),
                ]
                cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
                out.append(
                    f'<polygon points="{cs}" fill="{pal["laser_fill"]}" '
                    f'stroke="{pal["target_col"]}" stroke-width="1.4"/>'
                )
                # Absorptive V-cone trap inside dump face
                v_pts = (
                    f"{ox + corners[0][0]:.2f},{oy + corners[0][1]:.2f} "
                    f"{ox + cx - 0.65 * cd * nx:.2f},{oy + cy - 0.65 * cd * ny:.2f} "
                    f"{ox + corners[1][0]:.2f},{oy + corners[1][1]:.2f}"
                )
                out.append(
                    f'<polyline points="{v_pts}" fill="none" stroke="{pal["target_col"]}" stroke-width="1.8"/>'
                )
            else:
                r_t = max(6.5, 0.28 * diam)
                out.append(
                    f'<circle cx="{ox + cx:.2f}" cy="{oy + cy:.2f}" r="{r_t:.2f}" '
                    f'fill="{pal["target_col"]}" fill-opacity="0.22" '
                    f'stroke="{pal["target_col"]}" stroke-width="1.8"/>'
                )
                out.append(
                    f'<line x1="{ox + cx - 1.35 * r_t:.2f}" y1="{oy + cy:.2f}" '
                    f'x2="{ox + cx + 1.35 * r_t:.2f}" y2="{oy + cy:.2f}" '
                    f'stroke="{pal["target_col"]}" stroke-width="1.4"/>'
                )
                out.append(
                    f'<line x1="{ox + cx:.2f}" y1="{oy + cy - 1.35 * r_t:.2f}" '
                    f'x2="{ox + cx:.2f}" y2="{oy + cy + 1.35 * r_t:.2f}" '
                    f'stroke="{pal["target_col"]}" stroke-width="1.4"/>'
                )

        elif etype == "aperture":
            ca = max(4.0, float(el.get("clear_aperture_mm") or 0.4 * diam))
            for s0, s1 in [(-0.5 * diam, -0.5 * ca), (0.5 * ca, 0.5 * diam)]:
                out.append(
                    f'<line x1="{ox + cx + s0 * tx:.2f}" y1="{oy + cy + s0 * ty:.2f}" '
                    f'x2="{ox + cx + s1 * tx:.2f}" y2="{oy + cy + s1 * ty:.2f}" '
                    f'stroke="{pal["text"]}" stroke-width="3.2"/>'
                )

        elif etype == "prism":
            h_p = max(14.0, 0.85 * diam)
            half_b = 0.5 * diam
            tri = [
                (cx - 0.5 * h_p * nx - half_b * tx, cy - 0.5 * h_p * ny - half_b * ty),
                (cx + 0.5 * h_p * nx, cy + 0.5 * h_p * ny),
                (cx - 0.5 * h_p * nx + half_b * tx, cy - 0.5 * h_p * ny + half_b * ty),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in tri)
            out.append(
                f'<polygon points="{cs}" fill="{pal["glass_fill"]}" fill-opacity="0.72" '
                f'stroke="{pal["glass_edge"]}" stroke-width="1.6"/>'
            )

        else:  # filter, etalon, or generic element
            fw = max(4.0, 0.5 * thick)
            corners = [
                (cx - 0.5 * diam * tx + fw * nx, cy - 0.5 * diam * ty + fw * ny),
                (cx + 0.5 * diam * tx + fw * nx, cy + 0.5 * diam * ty + fw * ny),
                (cx + 0.5 * diam * tx - fw * nx, cy + 0.5 * diam * ty - fw * ny),
                (cx - 0.5 * diam * tx - fw * nx, cy - 0.5 * diam * ty - fw * ny),
            ]
            cs = " ".join(f"{ox + p[0]:.2f},{oy + p[1]:.2f}" for p in corners)
            out.append(
                f'<polygon points="{cs}" fill="{pal["beam_ref"]}" fill-opacity="0.28" '
                f'stroke="{pal["beam_ref"]}" stroke-width="1.5"/>'
            )
    out.append("</g>")

    # Layer 4: Non-Overlapping Element Labels & Leader Lines
    placed = _layout_labels(elements, segments, hit_map, tw, th)
    out.append('<g id="labels">')
    for item in placed:
        if item["is_chamber"]:
            out.append(
                f'<text x="{ox + item["lx"]:.1f}" y="{oy + item["ly"]:.1f}" '
                f'fill="{pal["chamber"]}" font-size="11" font-style="italic" font-weight="600">'
                f'{html.escape(item["label"])}</text>'
            )
            continue
        lx, ly = ox + item["lx"], oy + item["ly"]
        ax0, ay0 = ox + item["ax"], oy + item["ay"]
        bw, bh = item["bw"], item["bh"]
        if item["leader"]:
            out.append(
                f'<line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" '
                f'stroke="{pal["leader"]}" stroke-width="0.85" stroke-dasharray="2.5,2"/>'
            )
        out.append(
            f'<rect x="{lx - 0.5 * bw:.1f}" y="{ly - 0.5 * bh:.1f}" '
            f'width="{bw:.1f}" height="{bh:.1f}" rx="1.5" '
            f'fill="{pal["label_bg"]}" fill-opacity="0.90" '
            f'stroke="{pal["label_border"]}" stroke-width="0.8"/>'
        )
        if item["sub"]:
            out.append(
                f'<text x="{lx:.1f}" y="{ly - 2.2:.1f}" text-anchor="middle" '
                f'fill="{pal["text"]}" font-size="10.5" font-weight="700">'
                f'{html.escape(item["label"])}</text>'
            )
            out.append(
                f'<text x="{lx:.1f}" y="{ly + 9.2:.1f}" text-anchor="middle" '
                f'fill="{pal["text_muted"]}" font-size="8.6">'
                f'{html.escape(item["sub"])}</text>'
            )
        else:
            out.append(
                f'<text x="{lx:.1f}" y="{ly + 3.6:.1f}" text-anchor="middle" '
                f'fill="{pal["text"]}" font-size="10.5" font-weight="700">'
                f'{html.escape(item["label"])}</text>'
            )
    out.append("</g>")

    # 100-mm Scale Bar & Legend Footer below table
    sb_y = oy + th + 26.0
    sb_x = ox + tw - 115.0
    out.append('<g id="scale_bar_and_legend">')
    out.append(
        f'<line x1="{sb_x:.1f}" y1="{sb_y:.1f}" x2="{sb_x + 100.0:.1f}" y2="{sb_y:.1f}" '
        f'stroke="{pal["text"]}" stroke-width="2.4"/>'
    )
    for sx in (sb_x, sb_x + 100.0):
        out.append(
            f'<line x1="{sx:.1f}" y1="{sb_y - 4.0:.1f}" x2="{sx:.1f}" y2="{sb_y + 4.0:.1f}" '
            f'stroke="{pal["text"]}" stroke-width="2.0"/>'
        )
    out.append(
        f'<text x="{sb_x + 50.0:.1f}" y="{sb_y - 5.5:.1f}" text-anchor="middle" '
        f'fill="{pal["text"]}" font-size="10.5" font-weight="700">100 mm</text>'
    )

    # Beam legend items on bottom-left
    leg_items = [
        (pal["beam_main"], "Primary beam path"),
        (pal["beam_split"], "Split / secondary branch"),
    ]
    lx_cur = ox
    for col, txt in leg_items:
        out.append(
            f'<line x1="{lx_cur:.1f}" y1="{sb_y - 3.0:.1f}" x2="{lx_cur + 20.0:.1f}" y2="{sb_y - 3.0:.1f}" '
            f'stroke="{col}" stroke-width="2.6"/>'
        )
        out.append(
            f'<text x="{lx_cur + 26.0:.1f}" y="{sb_y + 1.0:.1f}" fill="{pal["text_muted"]}" font-size="10.5">'
            f'{html.escape(txt)}</text>'
        )
        lx_cur += 210.0
    out.append("</g>")

    # Optional Bottom Profile Panel: w(z) & Fluence(z)
    if prof_h > 0:
        py0 = oy + th + ftr_h + 6.0
        pw_half = 0.5 * (tw - 36.0)
        ph_box = prof_h - 18.0
        out.append('<g id="beam_profile_panel">')
        z_arr = np.array([float(p.get("z_mm") or 0.0) for p in profile], dtype=float)
        w_arr = np.array([float(p.get("w_mm") or 0.0) for p in profile], dtype=float)
        f_arr = np.array([max(1e-9, float(p.get("fluence_j_cm2") or 0.0)) for p in profile], dtype=float)
        z_min, z_max = float(z_arr.min()), max(float(z_arr.max()), float(z_arr.min()) + 1.0)

        for idx_p, (px0, title_p, y_vals, col_p, unit_p, use_log) in enumerate([
            (ox, "Gaussian Beam Radius w(z) [mm]", w_arr, pal["beam_main"], "mm", False),
            (ox + pw_half + 36.0, "Peak Fluence F(z) [J/cm²]", f_arr, pal["beam_ref"], "J/cm²", True),
        ]):
            out.append(
                f'<rect x="{px0:.1f}" y="{py0:.1f}" width="{pw_half:.1f}" height="{ph_box:.1f}" '
                f'fill="{pal["panel_bg"]}" stroke="{pal["label_border"]}" stroke-width="1.0"/>'
            )
            out.append(
                f'<text x="{px0 + 12.0:.1f}" y="{py0 + 17.0:.1f}" fill="{pal["text"]}" '
                f'font-size="11" font-weight="700">{html.escape(title_p)}</text>'
            )
            gx0, gy0 = px0 + 48.0, py0 + 26.0
            gw, gh = pw_half - 64.0, ph_box - 48.0
            plot_v = np.log10(np.maximum(y_vals, 1e-8)) if use_log else y_vals
            vmin, vmax = float(plot_v.min()), float(plot_v.max())
            if vmax - vmin < 1e-6:
                vmax = vmin + 1.0
            xs_svg = gx0 + (z_arr - z_min) / (z_max - z_min) * gw
            ys_svg = gy0 + gh - (plot_v - vmin) / (vmax - vmin) * gh
            pline = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs_svg, ys_svg))
            out.append(
                f'<line x1="{gx0:.1f}" y1="{gy0 + gh:.1f}" x2="{gx0 + gw:.1f}" y2="{gy0 + gh:.1f}" '
                f'stroke="{pal["axis_spine"]}" stroke-width="1.0"/>'
            )
            out.append(
                f'<line x1="{gx0:.1f}" y1="{gy0:.1f}" x2="{gx0:.1f}" y2="{gy0 + gh:.1f}" '
                f'stroke="{pal["axis_spine"]}" stroke-width="1.0"/>'
            )
            out.append(f'<polyline points="{pline}" fill="none" stroke="{col_p}" stroke-width="2.0"/>')
            top_lbl = f"{10**vmax:.2g}" if use_log else f"{vmax:.2f}"
            bot_lbl = f"{10**vmin:.2g}" if use_log else f"{vmin:.2f}"
            out.append(
                f'<text x="{gx0 - 5.0:.1f}" y="{gy0 + 8.0:.1f}" text-anchor="end" '
                f'fill="{pal["text_muted"]}" font-size="8.8">{top_lbl}</text>'
            )
            out.append(
                f'<text x="{gx0 - 5.0:.1f}" y="{gy0 + gh:.1f}" text-anchor="end" '
                f'fill="{pal["text_muted"]}" font-size="8.8">{bot_lbl}</text>'
            )
            out.append(
                f'<text x="{gx0 + 0.5 * gw:.1f}" y="{py0 + ph_box - 5.0:.1f}" text-anchor="middle" '
                f'fill="{pal["text_muted"]}" font-size="9.0">Propagation z (0 → {z_max:.0f} mm)</text>'
            )
        out.append("</g>")

    out.append("</svg>")
    return "\n".join(out)


# ==============================================================================
# 2. 300-DPI MATPLOTLIB PUBLICATION PNG EXPORTER (ZERO CAIRO DEPENDENCY)
# ==============================================================================
def export_publication_png(
    scene: Dict[str, Any],
    trace: Dict[str, Any],
    theme: str = "paper",
    dpi: int = 300,
    include_profile: bool = True,
    include_grid: bool = True,
) -> bytes:
    """Render 300-DPI publication PNG matching the SVG optical physics & geometry."""
    pal = _get_theme(theme)
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Calibri", "Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False

    tbl = scene.get("table") or {}
    tw = float(tbl.get("width_mm") or 1200.0)
    th = float(tbl.get("height_mm") or 600.0)
    grid_mm = max(10.0, float(tbl.get("grid_mm") or 25.0))

    elements: List[Dict[str, Any]] = list(scene.get("elements") or [])
    segments: List[Dict[str, Any]] = list((trace or {}).get("segments") or [])
    hits: List[Dict[str, Any]] = list((trace or {}).get("hits") or [])
    profile: List[Dict[str, Any]] = list((trace or {}).get("profile") or [])
    summary: Dict[str, Any] = dict((trace or {}).get("summary") or {})

    hit_map = _worst_hit_map(hits)

    has_prof = bool(include_profile and len(profile) >= 2)
    aspect_table = max(0.38, min(0.85, th / max(1.0, tw)))
    fig_w = 13.0
    bench_h_in = fig_w * aspect_table + 1.15
    fig_h = bench_h_in + (2.35 if has_prof else 0.25)

    if has_prof:
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=pal["bg"])
        gs = fig.add_gridspec(
            2, 2,
            height_ratios=[bench_h_in, 2.05],
            hspace=0.22,
            wspace=0.18,
            left=0.045,
            right=0.975,
            top=0.915,
            bottom=0.065,
        )
        ax = fig.add_subplot(gs[0, :])
        ax_w = fig.add_subplot(gs[1, 0])
        ax_f = fig.add_subplot(gs[1, 1])
    else:
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi, facecolor=pal["bg"])
        fig.subplots_adjust(left=0.045, right=0.975, top=0.895, bottom=0.08)
        ax_w = ax_f = None

    # Title & KPI subtitle
    scene_title = _clean_text(scene.get("name") or "OptiBench Optical Layout")
    kpis = [f"Table: {tw:g} × {th:g} mm"]
    if summary.get("total_opl_mm") is not None:
        kpis.append(f"OPL: {float(summary['total_opl_mm']):.1f} mm")
    if summary.get("min_waist_um") is not None:
        kpis.append(f"Min $w_0$: {float(summary['min_waist_um']):.2f} µm")
    if summary.get("max_a0") is not None and float(summary.get("max_a0") or 0.0) > 1e-3:
        kpis.append(f"Peak $a_0$: {float(summary['max_a0']):.3g}")

    fig.text(0.045, 0.962, scene_title, fontsize=13.5, fontweight="bold", color=pal["text"], va="top")
    fig.text(0.045, 0.934, "   |   ".join(kpis), fontsize=9.3, color=pal["text_muted"], va="top")

    # Configure Bench Canvas (+x right, +y down, 1:1 equal aspect!)
    ax.set_facecolor(pal["bg"])
    pad_m = max(18.0, 0.022 * tw)
    ax.set_xlim(-pad_m, tw + pad_m)
    ax.set_ylim(th + pad_m + 36.0, -pad_m)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Optical table surface
    tbl_rect = mpatches.Rectangle(
        (0.0, 0.0), tw, th,
        facecolor=pal["table_fill"], edgecolor=pal["table_border"], linewidth=1.6, zorder=1
    )
    ax.add_patch(tbl_rect)

    if include_grid:
        for gx in np.arange(100.0, tw, 100.0):
            ax.plot([gx, gx], [0.0, th], color=pal["grid_major"], lw=0.55, zorder=1.2)
        for gy in np.arange(100.0, th, 100.0):
            ax.plot([0.0, tw], [gy, gy], color=pal["grid_major"], lw=0.55, zorder=1.2)
        step = grid_mm if (tw / grid_mm) * (th / grid_mm) <= 3500 else grid_mm * 2.0
        gx_arr, gy_arr = np.meshgrid(np.arange(step, tw, step), np.arange(step, th, step))
        ax.scatter(gx_arr.ravel(), gy_arr.ravel(), s=1.8, c=pal["grid_dot"], marker="o",
                   linewidths=0, zorder=1.4)

    # Vacuum chambers
    for el in elements:
        if el.get("type") != "chamber":
            continue
        params = el.get("params") or {}
        cw = float(params.get("width_mm") or el.get("diameter_mm") or 300.0)
        ch = float(params.get("height_mm") or el.get("clear_aperture_mm") or 200.0)
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        ax.add_patch(mpatches.Rectangle(
            (cx - 0.5 * cw, cy - 0.5 * ch), cw, ch,
            fill=False, edgecolor=pal["chamber"], lw=1.3, linestyle=(0, (5, 3.5)), zorder=2
        ))

    # Optical beams (zorder 3..4, strictly underneath mirror front coating zorder 6!)
    branch_order = {"split": 0, "return": 0, "ref": 1, "main": 2}
    sorted_segs = sorted(segments, key=lambda s: branch_order.get(str(s.get("branch", "main")), 1))
    for seg in sorted_segs:
        br = str(seg.get("branch") or "main").lower()
        if br == "ref":
            bcol, alpha, lw, ls, zo = pal["beam_ref"], 0.24, 1.15, "-", 3.4
        elif br in ("split", "return", "witness"):
            bcol, alpha, lw, ls, zo = pal["beam_split"], 0.19, 1.2, "--", 3.1
        else:
            bcol, alpha, lw, ls, zo = pal["beam_main"], 0.25, 1.65, "-", 3.8

        center, upper, lower = _sample_segment_envelope(seg, elements=elements)
        if len(center) < 2:
            continue
        poly_pts = np.vstack([upper, lower[::-1]])
        ax.add_patch(mpatches.Polygon(
            poly_pts, closed=True, facecolor=bcol, alpha=alpha, edgecolor="none", zorder=zo
        ))
        x1, y1 = center[0]
        x2, y2 = center[-1]
        ax.plot([x1, x2], [y1, y2], color=bcol, lw=lw, ls=ls, zorder=zo + 0.1)

        # Midpoint directional arrowhead
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len > 22.0:
            xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            ux, uy = (x2 - x1) / seg_len, (y2 - y1) / seg_len
            ax.annotate(
                "",
                xy=(xm + 5.0 * ux, ym + 5.0 * uy),
                xytext=(xm - 5.0 * ux, ym - 5.0 * uy),
                arrowprops=dict(arrowstyle="-|>", color=bcol, lw=lw, mutation_scale=10.5),
                zorder=zo + 0.2,
            )
        if br == "ref":
            ax.scatter([x2], [y2], s=14, c=bcol, zorder=zo + 0.3)

    # Optical Elements (zorder 5..7: opaque hatched substrates cap any beam overlap cleanly!)
    for el in elements:
        etype = str(el.get("type") or "")
        if etype == "chamber":
            continue
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        ang = float(el.get("angle_deg") or 0.0)
        diam = max(14.0, float(el.get("diameter_mm") or 40.0))
        thick = max(7.0, float(el.get("thickness_mm") or 8.0))
        (nx, ny), (tx, ty) = _unit_normal_tangent(ang)

        if etype in REFLECTIVE_TYPES:
            mg = _mirror_geometry(el)
            # Solid opaque base + diagonal hatch overlay strictly on rear substrate
            ax.add_patch(mpatches.Polygon(
                mg["substrate_poly"], closed=True,
                facecolor=pal["mirror_body"], edgecolor="none", zorder=5.2
            ))
            ax.add_patch(mpatches.Polygon(
                mg["substrate_poly"], closed=True,
                facecolor="none", edgecolor=pal["mirror_hatch"], hatch="////", lw=0.0, zorder=5.3
            ))
            ax.add_patch(mpatches.Polygon(
                mg["substrate_poly"], closed=True,
                facecolor="none", edgecolor=pal["mirror_edge"], lw=1.1, zorder=5.4
            ))
            coat_col = (
                pal["coating_dm"] if etype == "deformable_mirror" else pal["coating_hr"]
            )
            fxs = [p[0] for p in mg["front_pts"]]
            fys = [p[1] for p in mg["front_pts"]]
            ax.plot(fxs, fys, color=coat_col, lw=2.8, solid_capstyle="round", zorder=6.0)

            if etype == "deformable_mirror":
                for frac in (-0.32, -0.11, 0.11, 0.32):
                    ax1 = cx + frac * diam * tx - mg["thick"] * nx
                    ay1 = cy + frac * diam * ty - mg["thick"] * ny
                    ax.plot([ax1, ax1 - 4.5 * nx], [ay1, ay1 - 4.5 * ny],
                            color=pal["coating_dm"], lw=1.8, zorder=5.5)

        elif etype == "beamsplitter":
            ht, hd = 0.5 * thick, 0.5 * diam
            corners = [
                (cx - hd * tx + ht * nx, cy - hd * ty + ht * ny),
                (cx + hd * tx + ht * nx, cy + hd * ty + ht * ny),
                (cx + hd * tx - ht * nx, cy + hd * ty - ht * ny),
                (cx - hd * tx - ht * nx, cy - hd * ty - ht * ny),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["glass_fill"], alpha=0.75,
                edgecolor=pal["glass_edge"], lw=1.1, zorder=5.2
            ))
            ax.plot([cx - hd * tx, cx + hd * tx], [cy - hd * ty, cy + hd * ty],
                    color=pal["glass_edge"], lw=1.4, zorder=5.5)

        elif etype == "lens":
            p_top = (cx - 0.5 * diam * tx, cy - 0.5 * diam * ty)
            p_bot = (cx + 0.5 * diam * tx, cy + 0.5 * diam * ty)
            bulge = max(5.5, 0.22 * diam)
            c1 = (cx + bulge * nx, cy + bulge * ny)
            c2 = (cx - bulge * nx, cy - bulge * ny)
            verts = [p_top, c1, p_bot, c2, p_top]
            codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.CURVE3, MplPath.CURVE3]
            ax.add_patch(mpatches.PathPatch(
                MplPath(verts, codes), facecolor=pal["glass_fill"], alpha=0.82,
                edgecolor=pal["glass_edge"], lw=1.3, zorder=5.3
            ))

        elif etype == "laser_source":
            hlen, hwid = max(46.0, 1.15 * diam), max(24.0, 0.65 * diam)
            corners = [
                (cx - 0.5 * hwid * tx, cy - 0.5 * hwid * ty),
                (cx + 0.5 * hwid * tx, cy + 0.5 * hwid * ty),
                (cx + 0.5 * hwid * tx - hlen * nx, cy + 0.5 * hwid * ty - hlen * ny),
                (cx - 0.5 * hwid * tx - hlen * nx, cy - 0.5 * hwid * ty - hlen * ny),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["laser_fill"],
                edgecolor=pal["mirror_edge"], lw=1.2, zorder=5.5
            ))
            ax.plot([corners[0][0], corners[1][0]], [corners[0][1], corners[1][1]],
                    color=pal["laser_accent"], lw=2.8, zorder=6.0)

        elif etype == "camera":
            hw = 0.5 * diam
            sw = min(0.86 * diam, max(12.0, float((el.get("params") or {}).get("sensor_width_mm") or 0.65 * diam)))
            cd = max(14.0, 1.2 * thick)
            corners = [
                (cx - hw * tx, cy - hw * ty),
                (cx + hw * tx, cy + hw * ty),
                (cx + hw * tx - cd * nx, cy + hw * ty - cd * ny),
                (cx - hw * tx - cd * nx, cy - hw * ty - cd * ny),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["cam_fill"],
                edgecolor=pal["mirror_edge"], lw=1.1, zorder=5.5
            ))
            ax.plot(
                [cx - 0.5 * sw * tx, cx + 0.5 * sw * tx],
                [cy - 0.5 * sw * ty, cy + 0.5 * sw * ty],
                color=pal["cam_sensor"], lw=2.8, zorder=6.0
            )

        elif etype == "target":
            role = str((el.get("params") or {}).get("role") or "")
            if role == "beam_dump":
                hw = 0.5 * diam
                cd = max(13.0, 1.15 * thick)
                corners = [
                    (cx - hw * tx, cy - hw * ty),
                    (cx + hw * tx, cy + hw * ty),
                    (cx + hw * tx - cd * nx, cy + hw * ty - cd * ny),
                    (cx - hw * tx - cd * nx, cy - hw * ty - cd * ny),
                ]
                ax.add_patch(mpatches.Polygon(
                    corners, closed=True, facecolor=pal["laser_fill"],
                    edgecolor=pal["target_col"], lw=1.2, zorder=5.5
                ))
                ax.plot(
                    [corners[0][0], cx - 0.65 * cd * nx, corners[1][0]],
                    [corners[0][1], cy - 0.65 * cd * ny, corners[1][1]],
                    color=pal["target_col"], lw=1.6, zorder=5.8
                )
            else:
                r_t = max(6.5, 0.28 * diam)
                ax.add_patch(mpatches.Circle(
                    (cx, cy), r_t, facecolor=pal["target_col"], alpha=0.22,
                    edgecolor=pal["target_col"], lw=1.5, zorder=5.6
                ))
                ax.plot([cx - 1.35 * r_t, cx + 1.35 * r_t], [cy, cy],
                        color=pal["target_col"], lw=1.2, zorder=5.7)
                ax.plot([cx, cx], [cy - 1.35 * r_t, cy + 1.35 * r_t],
                        color=pal["target_col"], lw=1.2, zorder=5.7)

        elif etype == "aperture":
            ca = max(4.0, float(el.get("clear_aperture_mm") or 0.4 * diam))
            for s0, s1 in [(-0.5 * diam, -0.5 * ca), (0.5 * ca, 0.5 * diam)]:
                ax.plot([cx + s0 * tx, cx + s1 * tx], [cy + s0 * ty, cy + s1 * ty],
                        color=pal["text"], lw=2.8, zorder=5.6)

        elif etype == "prism":
            h_p = max(14.0, 0.85 * diam)
            half_b = 0.5 * diam
            tri = [
                (cx - 0.5 * h_p * nx - half_b * tx, cy - 0.5 * h_p * ny - half_b * ty),
                (cx + 0.5 * h_p * nx, cy + 0.5 * h_p * ny),
                (cx - 0.5 * h_p * nx + half_b * tx, cy - 0.5 * h_p * ny + half_b * ty),
            ]
            ax.add_patch(mpatches.Polygon(
                tri, closed=True, facecolor=pal["glass_fill"], alpha=0.72,
                edgecolor=pal["glass_edge"], lw=1.4, zorder=5.4
            ))

        elif etype == "pbs":
            hs = 0.5 * max(diam, thick)
            c45 = math.sqrt(0.5)
            ux, uy = c45 * (nx - tx), c45 * (ny - ty)
            vx, vy = c45 * (nx + tx), c45 * (ny + ty)
            corners = [
                (cx + hs * ux + hs * vx, cy + hs * uy + hs * vy),
                (cx - hs * ux + hs * vx, cy - hs * uy + hs * vy),
                (cx - hs * ux - hs * vx, cy - hs * uy - hs * vy),
                (cx + hs * ux - hs * vx, cy + hs * uy - hs * vy),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["glass_fill"], alpha=0.78,
                edgecolor=pal["glass_edge"], lw=1.3, zorder=5.4
            ))
            ax.plot(
                [cx - hs * math.sqrt(2.0) * tx, cx + hs * math.sqrt(2.0) * tx],
                [cy - hs * math.sqrt(2.0) * ty, cy + hs * math.sqrt(2.0) * ty],
                color=pal["coating_dm"], lw=1.8, ls="--", zorder=5.6
            )

        elif etype == "waveplate":
            ht, hd = max(2.5, 0.5 * thick), 0.5 * diam
            corners = [
                (cx - hd * tx + ht * nx, cy - hd * ty + ht * ny),
                (cx + hd * tx + ht * nx, cy + hd * ty + ht * ny),
                (cx + hd * tx - ht * nx, cy + hd * ty - ht * ny),
                (cx - hd * tx - ht * nx, cy - hd * ty - ht * ny),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["coating_dm"], alpha=0.30,
                edgecolor=pal["coating_dm"], lw=1.4, zorder=5.4
            ))

        else:
            fw = max(4.0, 0.5 * thick)
            corners = [
                (cx - 0.5 * diam * tx + fw * nx, cy - 0.5 * diam * ty + fw * ny),
                (cx + 0.5 * diam * tx + fw * nx, cy + 0.5 * diam * ty + fw * ny),
                (cx + 0.5 * diam * tx - fw * nx, cy + 0.5 * diam * ty - fw * ny),
                (cx - 0.5 * diam * tx - fw * nx, cy - 0.5 * diam * ty - fw * ny),
            ]
            ax.add_patch(mpatches.Polygon(
                corners, closed=True, facecolor=pal["beam_ref"], alpha=0.28,
                edgecolor=pal["beam_ref"], lw=1.3, zorder=5.4
            ))

    # Non-Overlapping Element Labels
    placed = _layout_labels(elements, segments, hit_map, tw, th)
    for item in placed:
        if item["is_chamber"]:
            ax.text(
                item["lx"], item["ly"], item["label"],
                fontsize=8.6, fontstyle="italic", fontweight="bold",
                color=pal["chamber"], ha="left", va="top", zorder=7.0
            )
            continue
        if item["leader"]:
            ax.plot(
                [item["ax"], item["lx"]], [item["ay"], item["ly"]],
                color=pal["leader"], lw=0.75, ls="--", zorder=6.8
            )
        txt_full = f"{item['label']}\n{item['sub']}" if item["sub"] else item["label"]
        ax.text(
            item["lx"], item["ly"], txt_full,
            fontsize=8.1 if item["sub"] else 8.6,
            fontweight="bold",
            color=pal["text"],
            ha="center", va="center",
            bbox=dict(
                boxstyle="square,pad=0.26",
                facecolor=pal["label_bg"],
                edgecolor=pal["label_border"],
                alpha=0.92,
                lw=0.75,
            ),
            zorder=7.5,
        )

    # 100-mm Scale Bar & Legend Row below table
    sb_y = th + 26.0
    sb_x = tw - 115.0
    ax.plot([sb_x, sb_x + 100.0], [sb_y, sb_y], color=pal["text"], lw=2.2, zorder=7.5)
    for sx in (sb_x, sb_x + 100.0):
        ax.plot([sx, sx], [sb_y - 4.0, sb_y + 4.0], color=pal["text"], lw=1.8, zorder=7.5)
    ax.text(sb_x + 50.0, sb_y - 5.5, "100 mm", fontsize=8.8, fontweight="bold",
            color=pal["text"], ha="center", va="bottom", zorder=7.5)

    lx_cur = 0.0
    for col, txt in [
        (pal["beam_main"], "Primary beam path"),
        (pal["beam_split"], "Split / secondary branch"),
    ]:
        ax.plot([lx_cur, lx_cur + 22.0], [sb_y, sb_y], color=col, lw=2.4, zorder=7.5)
        ax.text(lx_cur + 28.0, sb_y, txt, fontsize=8.5, color=pal["text_muted"],
                ha="left", va="center", zorder=7.5)
        lx_cur += max(215.0, 0.22 * tw)

    # Optional Bottom Subplots: w(z) & Fluence(z)
    if has_prof and ax_w is not None and ax_f is not None:
        z_arr = np.array([float(p.get("z_mm") or 0.0) for p in profile], dtype=float)
        w_arr = np.array([float(p.get("w_mm") or 0.0) for p in profile], dtype=float)
        f_arr = np.array([max(1e-9, float(p.get("fluence_j_cm2") or 0.0)) for p in profile], dtype=float)

        for ax_sub, y_data, col_s, ylabel_s, title_s, use_log in [
            (ax_w, w_arr, pal["beam_main"], "w(z) [mm]", "Main-Beam Radius w(z)", False),
            (ax_f, f_arr, pal["beam_ref"], "Fluence [J/cm²]", "Peak Axial Fluence F(z)", True),
        ]:
            ax_sub.set_facecolor(pal["panel_bg"])
            if use_log and float(y_data.max()) / max(1e-9, float(y_data.min())) > 15.0:
                ax_sub.semilogy(z_arr, y_data, color=col_s, lw=1.8)
                from matplotlib.ticker import FuncFormatter
                ax_sub.yaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{v:.0e}" if v > 0 else "0")
                )
            else:
                ax_sub.plot(z_arr, y_data, color=col_s, lw=1.8)
            ax_sub.set_xlabel("Propagation distance z (mm)", fontsize=8.8, color=pal["text_muted"])
            ax_sub.set_ylabel(ylabel_s, fontsize=8.8, fontweight="bold", color=pal["text"])
            ax_sub.set_title(title_s, fontsize=9.5, fontweight="bold", color=pal["text"], pad=5)
            ax_sub.tick_params(colors=pal["text_muted"], labelsize=8.0)
            ax_sub.grid(True, color=pal["grid_major"], lw=0.5, alpha=0.7)
            ax_sub.spines["top"].set_visible(False)
            ax_sub.spines["right"].set_visible(False)
            ax_sub.spines["left"].set_color(pal["axis_spine"])
            ax_sub.spines["bottom"].set_color(pal["axis_spine"])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=pal["bg"])
    plt.close(fig)
    return buf.getvalue()


# ==============================================================================
# 3. AUTOCAD / SOLIDWORKS / FUSION 360 ASCII R12 DXF EXPORTER
# ==============================================================================
def _dxf_pair(code: int, value: Any) -> str:
    return f"{code:3d}\n{value}"


def _dxf_line(layer: str, x1: float, y1: float, x2: float, y2: float,
              ltype: str = "CONTINUOUS") -> List[str]:
    return [
        _dxf_pair(0, "LINE"),
        _dxf_pair(8, layer),
        _dxf_pair(6, ltype),
        _dxf_pair(10, f"{x1:.4f}"),
        _dxf_pair(20, f"{y1:.4f}"),
        _dxf_pair(30, "0.0"),
        _dxf_pair(11, f"{x2:.4f}"),
        _dxf_pair(21, f"{y2:.4f}"),
        _dxf_pair(31, "0.0"),
    ]


def _dxf_circle(layer: str, cx: float, cy: float, r: float) -> List[str]:
    return [
        _dxf_pair(0, "CIRCLE"),
        _dxf_pair(8, layer),
        _dxf_pair(10, f"{cx:.4f}"),
        _dxf_pair(20, f"{cy:.4f}"),
        _dxf_pair(30, "0.0"),
        _dxf_pair(40, f"{r:.4f}"),
    ]


def _dxf_text(layer: str, x: float, y: float, height: float, text: str) -> List[str]:
    # Sanitize text to clean printable ASCII for universal R12 CAD compatibility
    clean = _clean_text(text)
    clean = (
        clean.replace("µ", "u")
        .replace("λ", "lambda")
        .replace("ε", "eps")
        .replace("°", "deg")
        .replace("×", "x")
        .replace("·", "-")
    )
    ascii_txt = clean.encode("ascii", errors="ignore").decode("ascii").strip() or "OPTIC"
    return [
        _dxf_pair(0, "TEXT"),
        _dxf_pair(8, layer),
        _dxf_pair(10, f"{x:.4f}"),
        _dxf_pair(20, f"{y:.4f}"),
        _dxf_pair(30, "0.0"),
        _dxf_pair(40, f"{height:.3f}"),
        _dxf_pair(1, ascii_txt[:120]),
    ]


def export_dxf(scene: Dict[str, Any], trace: Dict[str, Any]) -> str:
    """Export real-millimeter AutoCAD R12 (AC1009) ASCII .dxf with 7 engineering layers.

    CAD Y-coordinate is mapped as `Y_cad = table_height_mm - y_table` so top-down plan
    views open upright (un-mirrored) in AutoCAD, SolidWorks, and Fusion 360.
    """
    tbl = scene.get("table") or {}
    tw = float(tbl.get("width_mm") or 1200.0)
    th = float(tbl.get("height_mm") or 600.0)
    grid_mm = max(10.0, float(tbl.get("grid_mm") or 25.0))

    def ycad(y_tbl: float) -> float:
        return th - float(y_tbl)

    elements: List[Dict[str, Any]] = list(scene.get("elements") or [])
    segments: List[Dict[str, Any]] = list((trace or {}).get("segments") or [])

    layers = [
        ("0", 7, "CONTINUOUS"),
        ("TABLE_HOLES_25MM", 8, "CONTINUOUS"),
        ("OPTICS_BODY", 7, "CONTINUOUS"),
        ("OPTICS_COATING", 1, "CONTINUOUS"),
        ("MAIN_BEAM", 1, "CONTINUOUS"),
        ("SPLIT_BEAMS", 3, "CONTINUOUS"),
        ("CHAMBER", 5, "DASHED"),
        ("LABELS", 7, "CONTINUOUS"),
    ]

    dxf: List[str] = [
        _dxf_pair(999, "OptiBench CAD v1.5 Engineering Layout (Units: mm, Y_cad = H - y_table)"),
        _dxf_pair(0, "SECTION"),
        _dxf_pair(2, "HEADER"),
        _dxf_pair(9, "$ACADVER"),
        _dxf_pair(1, "AC1009"),
        _dxf_pair(9, "$INSUNITS"),
        _dxf_pair(70, 4),
        _dxf_pair(9, "$EXTMIN"),
        _dxf_pair(10, "0.0"),
        _dxf_pair(20, "0.0"),
        _dxf_pair(30, "0.0"),
        _dxf_pair(9, "$EXTMAX"),
        _dxf_pair(10, f"{tw:.4f}"),
        _dxf_pair(20, f"{th:.4f}"),
        _dxf_pair(30, "0.0"),
        _dxf_pair(0, "ENDSEC"),
        # TABLES section (LTYPE + LAYER)
        _dxf_pair(0, "SECTION"),
        _dxf_pair(2, "TABLES"),
        _dxf_pair(0, "TABLE"),
        _dxf_pair(2, "LTYPE"),
        _dxf_pair(70, 2),
        _dxf_pair(0, "LTYPE"),
        _dxf_pair(2, "CONTINUOUS"),
        _dxf_pair(70, 0),
        _dxf_pair(3, "Solid line"),
        _dxf_pair(72, 65),
        _dxf_pair(73, 0),
        _dxf_pair(40, "0.0"),
        _dxf_pair(0, "LTYPE"),
        _dxf_pair(2, "DASHED"),
        _dxf_pair(70, 0),
        _dxf_pair(3, "Dashed __ __ __"),
        _dxf_pair(72, 65),
        _dxf_pair(73, 2),
        _dxf_pair(40, "12.0"),
        _dxf_pair(49, "8.0"),
        _dxf_pair(49, "-4.0"),
        _dxf_pair(0, "ENDTAB"),
        _dxf_pair(0, "TABLE"),
        _dxf_pair(2, "LAYER"),
        _dxf_pair(70, len(layers)),
    ]
    for lname, lcol, llt in layers:
        dxf.extend([
            _dxf_pair(0, "LAYER"),
            _dxf_pair(2, lname),
            _dxf_pair(70, 0),
            _dxf_pair(62, lcol),
            _dxf_pair(6, llt),
        ])
    dxf.extend([
        _dxf_pair(0, "ENDTAB"),
        _dxf_pair(0, "ENDSEC"),
        # Empty BLOCKS section required by strict CAD importers
        _dxf_pair(0, "SECTION"),
        _dxf_pair(2, "BLOCKS"),
        _dxf_pair(0, "ENDSEC"),
        # ENTITIES section
        _dxf_pair(0, "SECTION"),
        _dxf_pair(2, "ENTITIES"),
    ])

    # 1) Table boundary & 25-mm M6 mounting holes (radius = 3.0 mm for M6 tapped holes)
    for (x1, y1, x2, y2) in [(0, 0, tw, 0), (tw, 0, tw, th), (tw, th, 0, th), (0, th, 0, 0)]:
        dxf.extend(_dxf_line("TABLE_HOLES_25MM", x1, y1, x2, y2))

    xs = np.arange(grid_mm, tw, grid_mm)
    ys = np.arange(grid_mm, th, grid_mm)
    for gx in xs:
        for gy in ys:
            dxf.extend(_dxf_circle("TABLE_HOLES_25MM", float(gx), ycad(float(gy)), 3.0))

    # 2) Vacuum Chambers
    for el in elements:
        if el.get("type") != "chamber":
            continue
        params = el.get("params") or {}
        cw = float(params.get("width_mm") or el.get("diameter_mm") or 300.0)
        ch = float(params.get("height_mm") or el.get("clear_aperture_mm") or 200.0)
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        x0, x1 = cx - 0.5 * cw, cx + 0.5 * cw
        y0, y1 = ycad(cy - 0.5 * ch), ycad(cy + 0.5 * ch)
        for ax1, ay1, ax2, ay2 in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
            dxf.extend(_dxf_line("CHAMBER", ax1, ay1, ax2, ay2, ltype="DASHED"))

    # 3) Optical Elements (OPTICS_BODY + OPTICS_COATING + LABELS)
    for el in elements:
        etype = str(el.get("type") or "")
        if etype == "chamber":
            continue
        cx, cy = float(el.get("x", 0.0)), float(el.get("y", 0.0))
        ang = float(el.get("angle_deg") or 0.0)
        diam = max(14.0, float(el.get("diameter_mm") or 40.0))
        thick = max(7.0, float(el.get("thickness_mm") or 8.0))
        (nx, ny), (tx, ty) = _unit_normal_tangent(ang)

        if etype in REFLECTIVE_TYPES:
            mg = _mirror_geometry(el)
            poly = mg["substrate_poly"]
            for i in range(len(poly)):
                p_a = poly[i]
                p_b = poly[(i + 1) % len(poly)]
                dxf.extend(_dxf_line("OPTICS_BODY", p_a[0], ycad(p_a[1]), p_b[0], ycad(p_b[1])))
            # Rear diagonal hatch ticks inside mirror substrate
            for frac in np.linspace(-0.42, 0.42, 7):
                hx0 = cx + frac * diam * tx
                hy0 = cy + frac * diam * ty
                hx1 = hx0 - 0.85 * mg["thick"] * nx + 0.10 * diam * tx
                hy1 = hy0 - 0.85 * mg["thick"] * ny + 0.10 * diam * ty
                dxf.extend(_dxf_line("OPTICS_BODY", hx0, ycad(hy0), hx1, ycad(hy1)))
            # Front high-reflection coating polyline segments
            fpts = mg["front_pts"]
            for i in range(len(fpts) - 1):
                dxf.extend(_dxf_line(
                    "OPTICS_COATING", fpts[i][0], ycad(fpts[i][1]), fpts[i + 1][0], ycad(fpts[i + 1][1])
                ))
        else:
            ht, hd = 0.5 * thick, 0.5 * diam
            corners = [
                (cx - hd * tx + ht * nx, cy - hd * ty + ht * ny),
                (cx + hd * tx + ht * nx, cy + hd * ty + ht * ny),
                (cx + hd * tx - ht * nx, cy + hd * ty - ht * ny),
                (cx - hd * tx - ht * nx, cy - hd * ty - ht * ny),
            ]
            for i in range(4):
                pa, pb = corners[i], corners[(i + 1) % 4]
                dxf.extend(_dxf_line("OPTICS_BODY", pa[0], ycad(pa[1]), pb[0], ycad(pb[1])))

        lbl = str(el.get("label") or el.get("id") or etype)
        dxf.extend(_dxf_text("LABELS", cx + 6.0, ycad(cy - 0.5 * diam - 8.0), 8.0, lbl))

    # 4) Beams (MAIN_BEAM vs REF_BEAMS: centerline + 1/e^2 Gaussian envelopes)
    for seg in segments:
        br = str(seg.get("branch") or "main").lower()
        layer = "SPLIT_BEAMS" if br == "ref" else "MAIN_BEAM"
        center, upper, lower = _sample_segment_envelope(seg, n_samples=17, elements=elements)
        if len(center) < 2:
            continue
        dxf.extend(_dxf_line(layer, center[0, 0], ycad(center[0, 1]), center[-1, 0], ycad(center[-1, 1])))
        for env in (upper, lower):
            for i in range(len(env) - 1):
                dxf.extend(_dxf_line(layer, env[i, 0], ycad(env[i, 1]), env[i + 1, 0], ycad(env[i + 1, 1])))

    # 5) 100-mm Reference Scale Bar on LABELS layer
    dxf.extend(_dxf_line("LABELS", tw - 120.0, 12.0, tw - 20.0, 12.0))
    dxf.extend(_dxf_text("LABELS", tw - 95.0, 16.0, 7.5, "100 mm SCALE"))

    dxf.extend([_dxf_pair(0, "ENDSEC"), _dxf_pair(0, "EOF")])
    return "\n".join(dxf) + "\n"


# ==============================================================================
# 4. UTF-8 BOM EXCEL-READY BILL OF MATERIALS CSV EXPORTER
# ==============================================================================
_DEFAULT_PART_HINTS: Dict[str, str] = {
    "laser_source": "Femtosecond / CW Laser Source Head",
    "flat_mirror": "Broadband Dielectric / Protected Au Flat Mirror",
    "d_mirror": "Sharp-Edge D-Shaped Pickoff Mirror",
    "focusing_mirror": "Concave Spherical High-R Mirror",
    "oap": "Off-Axis Parabolic Mirror (High-LIDT Coating)",
    "deformable_mirror": "40+ Actuator Reflective Deformable Mirror",
    "grating": "Reflective Diffraction Grating",
    "hole_mirror": "Annular HR Mirror with Central Through-Hole",
    "prism": "Dispersing Optical Prism",
    "beamsplitter": "AR-Coated Optical Plate Beamsplitter",
    "pbs": "Broadband Polarizing Beamsplitter Cube (PBS)",
    "waveplate": "Zero-Order Quarter-/Half-Wave Plate (QWP/HWP)",
    "lens": "Achromatic Doublet / Focusing Lens",
    "camera": "12/16-bit Scientific CMOS Wavefront/Focal Sensor",
    "target": "Interaction Target / Precision Workpiece Stage",
    "aperture": "Precision Iris / Hard-Edge Aperture",
    "filter": "Optical Bandpass Filter / Spectral Window",
    "etalon": "Solid Fabry-Perot Etalon",
    "chamber": "Aluminum Vacuum Chamber Enclosure",
}

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_safe_cell(val: Any) -> str:
    """Neutralize spreadsheet formula injection on string CSV fields."""
    txt = _clean_text(val)
    if txt and (txt[0] in _CSV_FORMULA_PREFIXES or txt.lstrip()[:1] in ("=", "+", "-", "@")):
        return "'" + txt
    return txt


def export_bom_csv(trace: Dict[str, Any], scene: Optional[Dict[str, Any]] = None) -> str:
    """Export UTF-8-SIG BOM CSV (Excel-safe UTF-8 with BOM & formula-injection defense) for Bill of Materials."""
    bom_rows: List[Dict[str, Any]] = list((trace or {}).get("bom") or [])
    hits: List[Dict[str, Any]] = list((trace or {}).get("hits") or [])

    # Fallback synthesis if trace['bom'] is empty but scene/hits are provided
    if not bom_rows and scene is not None:
        tbl = scene.get("table") or {}
        grid_mm = max(1.0, float(tbl.get("grid_mm") or 25.0))
        hit_map = {}
        for h in hits:
            eid = str(h.get("element_id") or "")
            if eid and (eid not in hit_map or h.get("branch") == "main"):
                hit_map[eid] = h
        for el in (scene.get("elements") or []):
            eid = str(el.get("id") or "")
            etype = str(el.get("type") or "")
            x_mm = float(el.get("x") or 0.0)
            y_mm = float(el.get("y") or 0.0)
            col_i = max(1, int(round(x_mm / grid_mm)))
            row_i = max(1, int(round(y_mm / grid_mm)))
            h = hit_map.get(eid, {})
            bom_rows.append({
                "id": eid,
                "label": el.get("label") or eid,
                "type": etype,
                "x_mm": x_mm,
                "y_mm": y_mm,
                "hole_idx": f"C{col_i:02d}-R{row_i:02d}",
                "angle_deg": el.get("angle_deg", 0.0),
                "diameter_mm": el.get("diameter_mm", ""),
                "ca_mm": el.get("clear_aperture_mm", ""),
                "focal_length_mm": el.get("focal_length_mm") or (el.get("params") or {}).get("efl_mm") or "",
                "beam_dia_mm": h.get("beam_dia_mm", ""),
                "fluence_j_cm2": h.get("peak_fluence_j_cm2", ""),
                "irradiance_w_cm2": h.get("peak_irradiance_w_cm2", ""),
                "cw": h.get("cw", False),
                "lidt_pct": h.get("lidt_pct", ""),
                "status": h.get("status", "UNHIT"),
                "part_hint": _DEFAULT_PART_HINTS.get(etype, "Precision Optical Mount"),
            })

    headers = [
        "Element ID",
        "Label",
        "Type",
        "X (mm)",
        "Y (mm)",
        "Nearest M6 Hole (25mm)",
        "Angle (deg)",
        "Diameter (mm)",
        "Clear Aperture (mm)",
        "Focal Length (mm)",
        "Incident Beam 2w (mm)",
        "Peak Fluence (J/cm^2)",
        "CW Irradiance (W/cm^2)",
        "LIDT Usage (%)",
        "Safety Status",
        "Recommended Part Class",
    ]

    def _fmt_num(val: Any, fmt: str = ".2f") -> str:
        if val is None or val == "":
            return "-"
        try:
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return "-"
            return format(f, fmt)
        except (TypeError, ValueError):
            return _csv_safe_cell(val)

    sio = io.StringIO()
    writer = csv.writer(sio, lineterminator="\r\n")
    writer.writerow(headers)

    for r in bom_rows:
        etype = str(r.get("type") or "")
        x_val = r.get("x_mm", r.get("x", 0.0))
        y_val = r.get("y_mm", r.get("y", 0.0))
        hole_idx = r.get("hole_idx")
        if not hole_idx:
            try:
                hole_idx = f"C{max(1, int(round(float(x_val) / 25.0))):02d}-R{max(1, int(round(float(y_val) / 25.0))):02d}"
            except Exception:
                hole_idx = "-"
        ca_val = r.get("ca_mm", r.get("clear_aperture_mm", ""))
        fl_val = r.get("focal_length_mm", "")
        bd_val = r.get("beam_dia_mm", r.get("incident_2w_mm", ""))
        is_cw = bool(r.get("cw"))
        fl_j = "" if is_cw else r.get("fluence_j_cm2", r.get("peak_fluence_j_cm2", ""))
        irr_w = r.get("irradiance_w_cm2", r.get("peak_irradiance_w_cm2", "")) if is_cw else ""
        lidt_p = r.get("lidt_pct", "")
        status = str(r.get("status") or "OK")
        hint = _csv_safe_cell(r.get("part_hint") or _DEFAULT_PART_HINTS.get(etype, "Optical Component"))

        writer.writerow([
            _csv_safe_cell(r.get("id", "")),
            _csv_safe_cell(r.get("label", "")),
            _csv_safe_cell(etype),
            _fmt_num(x_val, ".1f"),
            _fmt_num(y_val, ".1f"),
            _csv_safe_cell(hole_idx),
            _fmt_num(r.get("angle_deg", 0.0), ".2f"),
            _fmt_num(r.get("diameter_mm", ""), ".1f"),
            _fmt_num(ca_val, ".1f"),
            _fmt_num(fl_val, ".1f") if fl_val not in (None, "", 0, 0.0) else "-",
            _fmt_num(bd_val, ".2f"),
            _fmt_num(fl_j, ".4g"),
            _fmt_num(irr_w, ".4g"),
            _fmt_num(lidt_p, ".1f"),
            _csv_safe_cell(status),
            hint,
        ])

    return "\ufeff" + sio.getvalue()
