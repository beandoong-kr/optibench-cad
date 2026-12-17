#!/usr/bin/env python3
"""
OptiBench CAD v1.9 — Optical Bench Physics Engine (physics_engine.py)

Provides 2D metric optical-table ray tracing, M^2-embedded complex Gaussian
q-parameter ABCD beam propagation, cumulative parity-aware DM Zernike
wavefront coupling into fixed-pupil 2D-FFT focal PSF analysis, 1-click
deterministic optical layout optimization (Treacy GDD=0, closed-loop DM
Strehl maximization, relay target beam diameter), polychromatic multi-
wavelength dispersion fans, Jones polarization calculus, sharp D-cut pickoff
mirrors, Coddington oblique spherical astigmatism, periodic Airy Fabry-Perot
etalon IndWFE, 1st-order AR ghost-focus hazard detection, dual-axis camera
Nyquist sampling verification, and S-on-1 / hotspot LIDT safety auditing.

Coordinate convention:
  - Origin (0, 0) mm at top-left of optical table; +x right, +y down.
  - angle_deg measured clockwise from +x: u(a) = (cos a, sin a).
  - For all reflective elements (flat_mirror, focusing_mirror, oap,
    deformable_mirror), angle_deg is the outward front-surface normal n_hat.
    The opposite (-n_hat) side is an opaque hatched substrate (0% transmission;
    back-side incidence terminates with status='BLOCKED').
"""

from __future__ import annotations

import base64
import copy
import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Lazy-loaded matplotlib colormap / PIL or PNG encoder for <0.10 s 2D-FFT preview
import zlib
import struct

REFLECTIVE_TYPES = {
    "flat_mirror",
    "d_mirror",
    "focusing_mirror",
    "oap",
    "deformable_mirror",
    "grating",
    "hole_mirror",
}

SENSOR_STOP_TYPES = {
    "camera",
    "target",
}

PASSIVE_OVERLAY_TYPES = {
    "chamber",
}

PART_HINTS = {
    "laser_source": "Ultrafast / Diode Collimated Source",
    "flat_mirror": "High-R Dielectric / Protected Metal Mirror",
    "d_mirror": "D-Shaped Sharp-Edge Pickoff Mirror",
    "focusing_mirror": "Concave Spherical Focusing Mirror",
    "oap": "Off-Axis Parabolic Focusing Mirror (OAP)",
    "lens": "Singlet / Infinity-Corrected Objective",
    "beamsplitter": "Plate / Pellicle Beamsplitter",
    "pbs": "Broadband Polarizing Beamsplitter Cube (PBS)",
    "waveplate": "Zero-Order Quarter-/Half-Wave Plate (QWP/HWP)",
    "deformable_mirror": "Continuous-Facesheet Piezo / Bimorph DM",
    "grating": "Reflective Ruled / Holographic Diffraction Grating",
    "prism": "Equilateral / Brewster Dispersive Prism",
    "hole_mirror": "Annular / Central-Hole Beam-Combining Mirror",
    "etalon": "Solid / Air-Spaced Fabry-Perot Etalon",
    "camera": "12/16-Bit Scientific CMOS / Wavefront Sensor",
    "target": "Interaction Target / High-Power Beam Dump",
    "aperture": "Precision Iris / Hard Aperture Stop",
    "filter": "Narrowband Interference Filter / Optical Isolator",
    "chamber": "Aluminum High-Vacuum Target Chamber",
}

# Standard textbook Sellmeier dispersion coefficients (wavelength in um) & n2 (cm^2/W)
OPTICAL_MATERIALS: Dict[str, Dict[str, Any]] = {
    "fused_silica": {
        "name": "Fused Silica (UVFS)",
        "B": (0.6961663, 0.4079426, 0.8974794),
        "C": (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2),
        "n2_cm2_w": 2.7e-16,
    },
    "bk7": {
        "name": "Borosilicate Crown (N-BK7)",
        "B": (1.03961212, 0.231792344, 1.01046945),
        "C": (0.00600069867, 0.0200179144, 103.560653),
        "n2_cm2_w": 3.2e-16,
    },
    "caf2": {
        "name": "Calcium Fluoride (CaF2)",
        "B": (0.5675888, 0.4710914, 3.8484723),
        "C": (0.050263605 ** 2, 0.1003909 ** 2, 34.649040 ** 2),
        "n2_cm2_w": 1.9e-16,
    },
    "sapphire": {
        "name": "Sapphire (Al2O3, o-ray)",
        "B": (1.4313493, 0.65054713, 5.3414021),
        "C": (0.0726631 ** 2, 0.1193242 ** 2, 18.028251 ** 2),
        "n2_cm2_w": 3.1e-16,
    },
    "air": {
        "name": "Dry Air (1 atm, 15 C)",
        "edlen": True,
        "n2_cm2_w": 3.0e-19,
    },
    "vacuum": {
        "name": "Vacuum",
        "vacuum": True,
        "n2_cm2_w": 0.0,
    },
}


def _refractive_index_um(material: str, lam_um: float) -> float:
    mat_key = str(material or "fused_silica").strip().lower().replace("-", "_").replace(" ", "_")
    if mat_key in ("n_bk7", "nbk7"):
        mat_key = "bk7"
    elif mat_key in ("uvfs", "sio2", "silica"):
        mat_key = "fused_silica"
    spec = OPTICAL_MATERIALS.get(mat_key, OPTICAL_MATERIALS["fused_silica"])
    if spec.get("vacuum"):
        return 1.0
    if spec.get("edlen"):
        s2 = 1.0 / max(lam_um * lam_um, 1e-4)
        return 1.0 + 1e-8 * (8342.54 + 2406147.0 / max(130.0 - s2, 1.0) + 15998.0 / max(38.9 - s2, 1.0))
    l2 = lam_um * lam_um
    b1, b2, b3 = spec["B"]
    c1, c2, c3 = spec["C"]
    def _term(b: float, c: float) -> float:
        d = l2 - c
        if abs(d) < 1e-9:
            d = 1e-9 if d >= 0.0 else -1e-9
        return (b * l2) / d
    n2 = 1.0 + _term(b1, c1) + _term(b2, c2) + _term(b3, c3)
    return math.sqrt(max(n2, 1.0))


def material_dispersion_props(material: str, wavelength_nm: float) -> Dict[str, float]:
    """
    Compute exact Sellmeier refractive index n(lam), GVD (fs^2/mm),
    TOD (fs^3/mm), and nonlinear Kerr index n2 (cm^2/W) at wavelength_nm.
    """
    mat_key = str(material or "fused_silica").strip().lower().replace("-", "_").replace(" ", "_")
    if mat_key in ("n_bk7", "nbk7"):
        mat_key = "bk7"
    elif mat_key in ("uvfs", "sio2", "silica"):
        mat_key = "fused_silica"
    spec = OPTICAL_MATERIALS.get(mat_key, OPTICAL_MATERIALS["fused_silica"])
    lam_um = max(float(wavelength_nm) * 1e-3, 0.18)
    n0 = _refractive_index_um(mat_key, lam_um)
    if spec.get("vacuum"):
        return {"n": 1.0, "gvd_fs2_mm": 0.0, "tod_fs3_mm": 0.0, "n2_cm2_w": 0.0}

    h = max(lam_um * 1e-3, 1e-4)
    nm2 = _refractive_index_um(mat_key, lam_um - 2.0 * h)
    nm1 = _refractive_index_um(mat_key, lam_um - h)
    np1 = _refractive_index_um(mat_key, lam_um + h)
    np2 = _refractive_index_um(mat_key, lam_um + 2.0 * h)
    d2n = (np1 - 2.0 * n0 + nm1) / (h * h)
    d3n = (np2 - 2.0 * np1 + 2.0 * nm1 - nm2) / (2.0 * h * h * h)

    c_um_fs = 0.299792458
    gvd = 1000.0 * (lam_um ** 3) / (2.0 * math.pi * c_um_fs * c_um_fs) * d2n
    tod = -1000.0 * (lam_um ** 4) / (4.0 * (math.pi ** 2) * (c_um_fs ** 3)) * (3.0 * d2n + lam_um * d3n)
    return {
        "n": float(n0),
        "gvd_fs2_mm": float(gvd),
        "tod_fs3_mm": float(tod),
        "n2_cm2_w": float(spec.get("n2_cm2_w", 0.0)),
    }


def stretched_pulse_fs(tau0_fs: float, net_gdd_fs2: float) -> float:
    """Transform-limited Gaussian pulse stretching due to net GDD (CW pulses unchanged)."""
    t0 = max(float(tau0_fs), 1e-3)
    if t0 >= 1.0e6:
        return t0
    ratio = (4.0 * math.log(2.0) * float(net_gdd_fs2)) / (t0 * t0)
    return t0 * math.sqrt(1.0 + ratio * ratio)


def analyze_spectral_filter_hit(
    etype: str,
    params: Dict[str, Any],
    wavelength_nm: float,
    inc_deg: float,
    q_t: complex,
    w_mm: float,
    m2: float,
    q_s: Optional[complex] = None,
    w_s_mm: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Textbook converging-beam (f/#), oblique-tilt, and multi-cavity complex
    resonator induced wavefront error (IndWFE) analysis for narrowband
    interference filters and Fabry-Perot etalons.
    """
    if etype == "etalon":
        d_um = max(_f(params.get("thickness_um"), 75.0), 1.0)
        n_eff = max(_f(params.get("n_eff"), 1.46), 1.0)
        r_et = float(np.clip(_f(params.get("reflectivity_pct"), 92.0) / 100.0, 0.05, 0.999))
        fsr_nm = (wavelength_nm ** 2) / (2.0 * n_eff * (d_um * 1000.0))
        finesse = (math.pi * math.sqrt(r_et)) / max(1.0 - r_et, 1e-6)
        fwhm_0 = fsr_nm / max(finesse, 1e-3)
        n_cav = 1
    elif etype == "filter" and params.get("fwhm_nm") is not None:
        fwhm_0 = max(_f(params.get("fwhm_nm"), 1.0), 1e-4)
        n_eff = max(_f(params.get("n_eff"), 1.8), 1.0)
        fsr_nm = None
        finesse = None
        n_cav = int(np.clip(round(_f(params.get("cavities"), 1)), 1, 4))
    else:
        return None

    # Local marginal cone half-angle across both tangential and sagittal axes
    qs_eff = q_s if q_s is not None else q_t
    ws_eff = float(w_s_mm) if w_s_mm is not None else float(w_mm)
    inv_rt = abs((1.0 / q_t).real)
    inv_rs = abs((1.0 / qs_eff).real)
    w0_t = waist_radius_from_q_mm(q_t, wavelength_nm, m2)
    w0_s = waist_radius_from_q_mm(qs_eff, wavelength_nm, m2)
    lam_eff_mm = float(m2) * float(wavelength_nm) * 1e-6
    theta_cone = max(
        float(w_mm) * inv_rt,
        ws_eff * inv_rs,
        lam_eff_mm / (math.pi * max(w0_t, 1e-6)),
        lam_eff_mm / (math.pi * max(w0_s, 1e-6)),
    )
    f_num_loc = min(999.0, 1.0 / max(2.0 * theta_cone, 1e-6))

    th0 = math.radians(float(inc_deg))
    sin_i = math.sin(th0)
    cos_i = math.cos(th0)
    lam_tilt = wavelength_nm * math.sqrt(max(1.0 - (sin_i / n_eff) ** 2, 1e-6))
    blueshift_nm = lam_tilt - wavelength_nm
    cone_spread_nm = wavelength_nm * (
        (theta_cone ** 2) + abs(math.sin(2.0 * th0)) * theta_cone
    ) / (2.0 * n_eff * n_eff)
    fwhm_eff_nm = math.hypot(fwhm_0, cone_spread_nm)
    trans_factor = fwhm_0 / max(fwhm_eff_nm, 1e-9)

    # Complex pupil transmission & induced wavefront error (periodic Airy FP for etalons, multi-cavity resonator for filters)
    r_grid = (np.arange(24, dtype=np.float64) + 0.5) / 24.0
    p_grid = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    RR, PP = np.meshgrid(r_grid, p_grid, indexing="ij")
    XX = RR * np.cos(PP)
    YY = RR * np.sin(PP)
    w_area = RR  # area element r dr dphi
    w_sum = float(np.sum(w_area))
    sin2_loc = (sin_i + cos_i * theta_cone * XX) ** 2 + (theta_cone * YY) ** 2
    cos_int = np.sqrt(np.maximum(1.0 - sin2_loc / (n_eff * n_eff), 1e-6))
    lam_res = wavelength_nm * cos_int
    dlam = wavelength_nm - lam_res

    fsr_span = 0.0
    if etype == "etalon":
        # Exact periodic Airy Fabry-Perot complex field transmission across arbitrarily many FSRs
        d_nm = d_um * 1000.0
        delta_rt = (4.0 * math.pi * n_eff * d_nm / wavelength_nm) * (cos_int - 1.0)
        fsr_span = float(np.max(np.abs(delta_rt))) / (2.0 * math.pi)
        t_fp = (1.0 - r_et) / (1.0 - r_et * np.exp(1j * delta_rt))
        if fsr_span < 0.45:
            phi_pup = np.angle(t_fp)
            A_mat = np.column_stack([np.ones(RR.size), XX.ravel(), YY.ravel()])
            W_vec = np.sqrt(w_area.ravel())
            coeff, *_ = np.linalg.lstsq(A_mat * W_vec[:, None], phi_pup.ravel() * W_vec, rcond=None)
            phi_res = phi_pup.ravel() - (A_mat @ coeff)
            ind_wfe_rad = math.sqrt(max(float(np.sum(w_area.ravel() * (phi_res ** 2))) / max(w_sum, 1e-12), 0.0))
            est_strehl = float(math.exp(-min(ind_wfe_rad ** 2, 20.0)))
        else:
            # Multi-FSR regime: coherent Strehl from complex Airy pupil integral collapses across FP rings
            coh_amp = abs(np.sum(w_area * t_fp)) / max(w_sum, 1e-12)
            est_strehl = float(np.clip(coh_amp * coh_amp, 0.0, 1.0))
            ind_wfe_rad = math.sqrt(max(-math.log(max(est_strehl, 1e-6)), 0.0))
    else:
        phi_pup = -float(n_cav) * np.arctan((2.0 * dlam) / max(fwhm_0, 1e-6))
        A_mat = np.column_stack([np.ones(RR.size), XX.ravel(), YY.ravel()])
        W_vec = np.sqrt(w_area.ravel())
        coeff, *_ = np.linalg.lstsq(A_mat * W_vec[:, None], phi_pup.ravel() * W_vec, rcond=None)
        phi_res = phi_pup.ravel() - (A_mat @ coeff)
        ind_wfe_rad = math.sqrt(max(float(np.sum(w_area.ravel() * (phi_res ** 2))) / max(w_sum, 1e-12), 0.0))
        est_strehl = float(math.exp(-min(ind_wfe_rad ** 2, 20.0)))

    ind_wfe_nm = (ind_wfe_rad / (2.0 * math.pi)) * wavelength_nm

    warn_tilt = abs(blueshift_nm) > 0.5 * fwhm_0
    warn_cone = cone_spread_nm > 0.5 * fwhm_0
    warn_wfe = (ind_wfe_nm >= (wavelength_nm / 14.0)) or (est_strehl < 0.80) or (fsr_span >= 0.5)
    return {
        "n_eff": round(n_eff, 3),
        "cavities": int(n_cav),
        "fwhm_0_nm": round(fwhm_0, 4),
        "fwhm_eff_nm": round(fwhm_eff_nm, 4),
        "blueshift_nm": round(blueshift_nm, 4),
        "cone_spread_nm": round(cone_spread_nm, 4),
        "f_number_loc": round(f_num_loc, 1),
        "trans_factor": round(trans_factor, 4),
        "ind_wfe_rms_nm": round(ind_wfe_nm, 2),
        "est_strehl": round(est_strehl, 4),
        "fsr_span": round(fsr_span, 3),
        "fsr_nm": round(fsr_nm, 4) if fsr_nm is not None else None,
        "finesse": round(finesse, 2) if finesse is not None else None,
        "warn_tilt": warn_tilt,
        "warn_cone": warn_cone,
        "warn_wfe": warn_wfe,
    }


def _segment_air_subintervals(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    seg_len: float,
    elements: List[Dict[str, Any]],
    ambient: str = "air",
) -> List[Tuple[float, float]]:
    """Return exact [s0, s1] sub-intervals of [0, seg_len] lying in air (outside vacuum chambers)."""
    if str(ambient or "air").strip().lower() == "vacuum" or seg_len <= 1e-6:
        return []
    vac_intervals: List[Tuple[float, float]] = []
    for el in elements:
        if el.get("type") != "chamber":
            continue
        p = el.get("params") or {}
        cx = _f(el.get("x"), 0.0)
        cy = _f(el.get("y"), 0.0)
        hw = 0.5 * _f(p.get("width_mm"), 400.0)
        hh = 0.5 * _f(p.get("height_mm"), 300.0)
        xmin, xmax = cx - hw, cx + hw
        ymin, ymax = cy - hh, cy + hh
        t_enter, t_exit = 0.0, float(seg_len)
        hit_box = True
        for ox, dx, bmin, bmax in ((float(ray_o[0]), float(ray_d[0]), xmin, xmax), (float(ray_o[1]), float(ray_d[1]), ymin, ymax)):
            if abs(dx) < 1e-12:
                if ox < bmin or ox > bmax:
                    hit_box = False
                    break
            else:
                t1 = (bmin - ox) / dx
                t2 = (bmax - ox) / dx
                if t1 > t2:
                    t1, t2 = t2, t1
                t_enter = max(t_enter, t1)
                t_exit = min(t_exit, t2)
                if t_enter >= t_exit:
                    hit_box = False
                    break
        if hit_box and t_exit > t_enter + 1e-6:
            vac_intervals.append((t_enter, t_exit))

    if not vac_intervals:
        return [(0.0, float(seg_len))]
    vac_intervals.sort()
    merged: List[Tuple[float, float]] = []
    for a, b in vac_intervals:
        if merged and a <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    air_intervals: List[Tuple[float, float]] = []
    cur = 0.0
    for a, b in merged:
        if a > cur + 1e-6:
            air_intervals.append((cur, a))
        cur = max(cur, b)
    if cur < seg_len - 1e-6:
        air_intervals.append((cur, float(seg_len)))
    return air_intervals


STANDARD_EFL_MM: Tuple[float, ...] = (
    15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 75.0, 80.0,
    100.0, 125.0, 150.0, 175.0, 200.0, 250.0, 300.0, 350.0, 400.0,
    500.0, 600.0, 750.0, 1000.0, 1500.0, 2000.0,
)

FOCUS_OPTIC_TYPES = {
    "lens",
    "focusing_mirror",
    "oap",
}


def snap_standard_efl(focal_length_mm: float, tol_mm: float = 0.25) -> Dict[str, Any]:
    """Find the nearest standard metric catalog focal length (preserving sign)."""
    f = float(focal_length_mm)
    sign = -1.0 if f < 0.0 else 1.0
    mag = abs(f)
    nearest_mag = min(STANDARD_EFL_MM, key=lambda v: abs(v - mag))
    nearest = sign * nearest_mag
    delta = nearest - f
    delta_pct = (100.0 * (delta / f)) if abs(f) > 1e-9 else 0.0
    if not math.isfinite(delta_pct):
        delta_pct = 0.0
    return {
        "focal_length_mm": round(f, 4),
        "nearest_mm": round(nearest, 3),
        "delta_mm": round(delta, 4),
        "delta_pct": round(delta_pct, 2),
        "is_standard": abs(delta) <= tol_mm,
    }


def _element_obb(el: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build exact 2D oriented bounding box (OBB) matching optical body / mount geometry in mm."""
    etype = str(el.get("type", ""))
    if etype in PASSIVE_OVERLAY_TYPES:
        return None
    params = el.get("params") or {}
    pos = np.array([_f(el.get("x"), 0.0), _f(el.get("y"), 0.0)], dtype=np.float64)
    ux = deg2vec(_f(el.get("angle_deg"), 0.0))
    uy = np.array([-ux[1], ux[0]], dtype=np.float64)
    dia = max(_f(el.get("diameter_mm"), 25.4), 1.0)
    thick = max(_f(el.get("thickness_mm"), 8.0), 1.0)

    if etype == "d_mirror":
        cut_frac = float(np.clip(_f(params.get("cut_fraction"), 0.5), 0.25, 0.85))
        dia = dia * cut_frac

    mw = params.get("mount_width_mm")
    md = params.get("mount_depth_mm")
    if mw is not None and mw != "":
        dia = max(dia, _f(mw, dia))
    if md is not None and md != "":
        thick = max(thick, _f(md, thick))

    if etype in REFLECTIVE_TYPES:
        hx = 0.5 * thick
        hy = 0.5 * dia
        center = pos - hx * ux
    elif etype in SENSOR_STOP_TYPES:
        bw = max(14.0, thick)
        hx = 0.5 * bw
        hy = 0.5 * dia
        center = pos - hx * ux
    elif etype == "laser_source":
        bw = max(36.0, thick)
        bh = max(26.0, dia * 0.75)
        hx = 0.5 * bw
        hy = 0.5 * bh
        center = pos - hx * ux
    elif etype == "pbs":
        cube_s = max(dia, thick)
        c45 = math.sqrt(0.5)
        ux_c = c45 * (ux - uy)
        uy_c = c45 * (ux + uy)
        ux, uy = ux_c, uy_c
        hx = 0.5 * cube_s
        hy = 0.5 * cube_s
        center = pos
    else:
        hx = 0.5 * thick
        hy = 0.5 * dia
        center = pos

    corners = np.array([
        center + hx * ux + hy * uy,
        center - hx * ux + hy * uy,
        center - hx * ux - hy * uy,
        center + hx * ux - hy * uy,
    ], dtype=np.float64)
    return {
        "id": str(el.get("id", "")),
        "label": str(el.get("label", el.get("id", ""))),
        "type": etype,
        "center": center,
        "ux": ux,
        "uy": uy,
        "hx": hx,
        "hy": hy,
        "corners": corners,
    }


def _point_to_seg(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray, float]:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-12:
        return float(np.linalg.norm(p - a)), a.copy(), 0.0
    t = float(np.clip(np.dot(p - a, ab) / ab2, 0.0, 1.0))
    q = a + t * ab
    return float(np.linalg.norm(p - q)), q, t


def _seg_to_seg(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact 2D segment-to-segment distance and closest points (returns t along A)."""
    da = a2 - a1
    db = b2 - b1
    cross_d = float(da[0] * db[1] - da[1] * db[0])
    diff = b1 - a1
    if abs(cross_d) > 1e-12:
        t = float((diff[0] * db[1] - diff[1] * db[0]) / cross_d)
        u = float((diff[0] * da[1] - diff[1] * da[0]) / cross_d)
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            pt = a1 + t * da
            return 0.0, pt, pt.copy(), t

    best_d = 1e18
    best_pa = a1.copy()
    best_pb = b1.copy()
    best_t = 0.0

    for t_a, pa in ((0.0, a1), (1.0, a2)):
        d, pb, _ = _point_to_seg(pa, b1, b2)
        if d < best_d:
            best_d, best_pa, best_pb, best_t = d, pa.copy(), pb, t_a
    for pb in (b1, b2):
        d, pa, t_a = _point_to_seg(pb, a1, a2)
        if d < best_d:
            best_d, best_pa, best_pb, best_t = d, pa, pb.copy(), t_a
    return best_d, best_pa, best_pb, best_t


def _point_in_obb(p: np.ndarray, obb: Dict[str, Any]) -> bool:
    rel = p - obb["center"]
    return (
        abs(float(np.dot(rel, obb["ux"]))) <= obb["hx"] + 1e-9
        and abs(float(np.dot(rel, obb["uy"]))) <= obb["hy"] + 1e-9
    )


def _obb_pair_gap(obb_a: Dict[str, Any], obb_b: Dict[str, Any]) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return signed gap (mm) between two 2D OBBs (<0 means physical overlap) and closest points."""
    delta = obb_b["center"] - obb_a["center"]
    axes = (obb_a["ux"], obb_a["uy"], obb_b["ux"], obb_b["uy"])
    min_overlap = 1e18
    separated = False
    for axis in axes:
        dist_c = abs(float(np.dot(delta, axis)))
        ra = obb_a["hx"] * abs(float(np.dot(obb_a["ux"], axis))) + obb_a["hy"] * abs(float(np.dot(obb_a["uy"], axis)))
        rb = obb_b["hx"] * abs(float(np.dot(obb_b["ux"], axis))) + obb_b["hy"] * abs(float(np.dot(obb_b["uy"], axis)))
        overlap = (ra + rb) - dist_c
        if overlap < 0.0:
            separated = True
            break
        if overlap < min_overlap:
            min_overlap = overlap

    if not separated:
        mid = 0.5 * (obb_a["center"] + obb_b["center"])
        return -float(min_overlap), mid, mid.copy()

    ca = obb_a["corners"]
    cb = obb_b["corners"]
    best_d = 1e18
    best_pa = obb_a["center"].copy()
    best_pb = obb_b["center"].copy()
    for i in range(4):
        a1, a2 = ca[i], ca[(i + 1) % 4]
        for j in range(4):
            b1, b2 = cb[j], cb[(j + 1) % 4]
            d, pa, pb, _ = _seg_to_seg(a1, a2, b1, b2)
            if d < best_d:
                best_d, best_pa, best_pb = d, pa, pb
    return float(best_d), best_pa, best_pb


def _segment_to_obb_dist(
    p1: np.ndarray,
    p2: np.ndarray,
    obb: Dict[str, Any],
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Exact minimum distance from segment p1->p2 to 2D OBB (0 if intersecting)."""
    if _point_in_obb(p1, obb):
        return 0.0, p1.copy(), p1.copy(), 0.0
    if _point_in_obb(p2, obb):
        return 0.0, p2.copy(), p2.copy(), 1.0
    corners = obb["corners"]
    best_d = 1e18
    best_pb = p1.copy()
    best_pe = obb["center"].copy()
    best_t = 0.0
    for i in range(4):
        e1, e2 = corners[i], corners[(i + 1) % 4]
        d, pb, pe_pt, t_seg = _seg_to_seg(p1, p2, e1, e2)
        if d < best_d:
            best_d, best_pb, best_pe, best_t = d, pb, pe_pt, t_seg
            if best_d <= 1e-9:
                break
    return float(best_d), best_pb, best_pe, float(best_t)


def audit_mechanical_and_efl(
    scene: Dict[str, Any],
    segments: List[Dict[str, Any]],
    mount_tight_mm: float = 8.0,
    beam_tight_mm: float = 5.0,
) -> Dict[str, Any]:
    """
    Audit optical bench layout for:
      1. Optic-to-optic physical overlaps (gap < 0) and tight mount clearances (< mount_tight_mm).
      2. Passing beam-to-adjacent-optic edge clearances (< beam_tight_mm, including side clips < 0).
      3. Non-standard focusing optic focal lengths with nearest metric catalog EFL suggestions.
    """
    elements = scene.get("elements") or []
    obbs = [o for o in (_element_obb(el) for el in elements) if o is not None]

    # 1. Mount / optic physical collisions & tight spacing
    mount_collisions: List[Dict[str, Any]] = []
    for i in range(len(obbs)):
        for j in range(i + 1, len(obbs)):
            gap, pa, pb = _obb_pair_gap(obbs[i], obbs[j])
            if gap < mount_tight_mm:
                mid = 0.5 * (pa + pb)
                mount_collisions.append({
                    "a_id": obbs[i]["id"],
                    "b_id": obbs[j]["id"],
                    "a_label": obbs[i]["label"],
                    "b_label": obbs[j]["label"],
                    "gap_mm": round(gap, 2),
                    "severity": "COLLISION" if gap < 0.0 else "TIGHT",
                    "x": round(float(mid[0]), 2),
                    "y": round(float(mid[1]), 2),
                    "ax": round(float(pa[0]), 2),
                    "ay": round(float(pa[1]), 2),
                    "bx": round(float(pb[0]), 2),
                    "by": round(float(pb[1]), 2),
                })
    mount_collisions.sort(key=lambda r: r["gap_mm"])

    # 2. Passing beam-to-adjacent-optic edge clearance
    worst_beam_clr: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for seg_idx, seg in enumerate(segments):
        seg_len = _f(seg.get("length_mm"), 0.0)
        if seg_len <= 1e-3:
            continue
        p1 = np.array([_f(seg.get("x1"), 0.0), _f(seg.get("y1"), 0.0)], dtype=np.float64)
        p2 = np.array([_f(seg.get("x2"), 0.0), _f(seg.get("y2"), 0.0)], dtype=np.float64)
        from_id = str(seg.get("from_id") or "")
        to_id = str(seg.get("to_id") or "")
        branch = str(seg.get("branch") or "main")
        wl_nm = _f(seg.get("wavelength_nm"), 800.0)
        m2 = _f(seg.get("m2"), 1.0)
        q1 = complex(_f(seg.get("q1_re"), 0.0), _f(seg.get("q1_im"), 1.0))

        for obb in obbs:
            eid = obb["id"]
            if eid == from_id or eid == to_id:
                continue
            dist, p_beam, p_elem, t_seg = _segment_to_obb_dist(p1, p2, obb)
            s_mm = t_seg * seg_len
            w_here = gaussian_radius_mm(q1 + s_mm, wl_nm, m2)
            clearance = dist - w_here
            if clearance < beam_tight_mm:
                key = (eid, branch)
                rec = {
                    "segment_idx": seg_idx,
                    "branch": branch,
                    "from_id": from_id,
                    "to_id": to_id,
                    "element_id": eid,
                    "element_label": obb["label"],
                    "clearance_mm": round(clearance, 2),
                    "beam_radius_mm": round(w_here, 3),
                    "severity": "CLIP" if clearance < 0.0 else "TIGHT",
                    "x_beam": round(float(p_beam[0]), 2),
                    "y_beam": round(float(p_beam[1]), 2),
                    "x_elem": round(float(p_elem[0]), 2),
                    "y_elem": round(float(p_elem[1]), 2),
                }
                prev = worst_beam_clr.get(key)
                if prev is None or rec["clearance_mm"] < prev["clearance_mm"]:
                    worst_beam_clr[key] = rec
    beam_clearances = sorted(worst_beam_clr.values(), key=lambda r: r["clearance_mm"])

    # 3. Non-standard catalog focal lengths
    nonstandard_efl: List[Dict[str, Any]] = []
    for el in elements:
        etype = str(el.get("type", ""))
        if etype not in FOCUS_OPTIC_TYPES:
            continue
        f_val = el.get("focal_length_mm")
        if f_val is None and etype == "oap":
            f_val = (el.get("params") or {}).get("efl_mm")
        if f_val is None or abs(_f(f_val, 0.0)) <= 1e-6:
            continue
        snap = snap_standard_efl(float(f_val))
        if not snap["is_standard"]:
            nonstandard_efl.append({
                "id": str(el.get("id", "")),
                "label": str(el.get("label", el.get("id", ""))),
                "type": etype,
                **snap,
            })

    return {
        "mount_collisions": mount_collisions,
        "beam_clearances": beam_clearances,
        "nonstandard_efl": nonstandard_efl,
    }


# ==============================================================================
# Low-Level Vector & Pure-Python Fast PNG Encoder (Zero Matplotlib Overhead!)
# ==============================================================================
def _f(val: Any, default: float) -> float:
    """Safely convert JSON values to a finite float, treating None/bool/empty/NaN/Inf as default."""
    if val is None or val == "" or isinstance(val, (bool, np.bool_)):
        return float(default)
    try:
        v = float(val)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def parse_bool_flag(val: Any, default: bool = False) -> bool:
    """Strict boolean parser that never turns string 'false' or '0' into True."""
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError("Boolean flag must not be NaN or Inf.")
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off", ""):
            return False
        raise ValueError(f"Invalid boolean flag string: '{val}'.")
    raise ValueError(f"Invalid boolean flag type: {type(val).__name__}.")


def deg2vec(angle_deg: float) -> np.ndarray:
    rad = math.radians(float(angle_deg))
    return np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)


def vec2deg(v: np.ndarray) -> float:
    ang = math.degrees(math.atan2(float(v[1]), float(v[0])))
    return ang


def normalize_angle_deg(angle_deg: float) -> float:
    """Normalize angle to (-180, +180] degrees."""
    a = (float(angle_deg) + 180.0) % 360.0 - 180.0
    if a <= -180.0:
        a += 360.0
    return a


def compute_auto_aim_angle(
    incident_dir_deg: float,
    mirror_x: float,
    mirror_y: float,
    target_x: float,
    target_y: float,
) -> float:
    """
    Compute exact outward front-surface normal angle_deg so an incoming beam
    along incident_dir_deg reflects precisely onto (target_x, target_y).
    """
    k_in = deg2vec(incident_dir_deg)
    dv = np.array([target_x - mirror_x, target_y - mirror_y], dtype=np.float64)
    norm_dv = float(np.hypot(dv[0], dv[1]))
    if norm_dv < 1e-9:
        return normalize_angle_deg(incident_dir_deg + 180.0)
    k_out = dv / norm_dv
    bisector = k_out - k_in
    nb = float(np.hypot(bisector[0], bisector[1]))
    if nb < 1e-12:
        # Grazing 0-deg deflection fallback: normal perpendicular to k_in
        return normalize_angle_deg(incident_dir_deg - 90.0)
    n_hat = bisector / nb
    return normalize_angle_deg(vec2deg(n_hat))


def _encode_rgb_png_bytes(rgb_uint8: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB array into valid PNG bytes in ~1 ms."""
    h, w, c = rgb_uint8.shape
    assert c == 3
    # Prepend filter byte 0 to each scanline
    raw_rows = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw_rows[:, 0] = 0
    raw_rows[:, 1:] = rgb_uint8.reshape(h, w * 3)
    compressed = zlib.compress(raw_rows.tobytes(), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def _inferno_lut() -> np.ndarray:
    """256x3 uint8 perceptual inferno-like colormap LUT (zero external import cost)."""
    stops = np.array([
        [0.00,   4,   3,  18],
        [0.18,  48,  11,  84],
        [0.36, 107,  23, 110],
        [0.54, 168,  46,  94],
        [0.72, 222,  87,  44],
        [0.88, 249, 162,  15],
        [1.00, 252, 254, 164],
    ], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.round(np.interp(xs, stops[:, 0], stops[:, ch + 1])), 0, 255).astype(np.uint8)
    return lut


_INFERNO_LUT = _inferno_lut()

# Tiny crisp 5x3 bitmap glyphs for fast tile corner tags (AIRY, PSF, etc.)
_GLYPHS_5X3 = {
    "+": [[0,1,0],[1,1,1],[0,1,0],[0,0,0],[0,0,0]],
    "-": [[0,0,0],[1,1,1],[0,0,0],[0,0,0],[0,0,0]],
    "0": [[1,1,1],[1,0,1],[1,0,1],[1,0,1],[1,1,1]],
    "A": [[0,1,0],[1,0,1],[1,1,1],[1,0,1],[1,0,1]],
    "C": [[1,1,1],[1,0,0],[1,0,0],[1,0,0],[1,1,1]],
    "D": [[1,1,0],[1,0,1],[1,0,1],[1,0,1],[1,1,0]],
    "F": [[1,1,1],[1,0,0],[1,1,0],[1,0,0],[1,0,0]],
    "I": [[1,1,1],[0,1,0],[0,1,0],[0,1,0],[1,1,1]],
    "P": [[1,1,0],[1,0,1],[1,1,0],[1,0,0],[1,0,0]],
    "R": [[1,1,0],[1,0,1],[1,1,0],[1,0,1],[1,0,1]],
    "S": [[0,1,1],[1,0,0],[0,1,0],[0,0,1],[1,1,0]],
    "T": [[1,1,1],[0,1,0],[0,1,0],[0,1,0],[0,1,0]],
    "Y": [[1,0,1],[1,0,1],[0,1,0],[0,1,0],[0,1,0]],
}


def _stamp_tag(canvas: np.ndarray, y0: int, x0: int, tag: str, color: Tuple[int, int, int], scale: int = 2) -> None:
    cx = x0
    H, W, _ = canvas.shape
    for ch in tag:
        g = _GLYPHS_5X3.get(ch)
        if g is None:
            cx += 2 * scale
            continue
        for r in range(5):
            for c in range(3):
                if g[r][c]:
                    yr0, yr1 = y0 + r * scale, min(H, y0 + (r + 1) * scale)
                    xc0, xc1 = cx + c * scale, min(W, cx + (c + 1) * scale)
                    if yr0 < H and xc0 < W:
                        canvas[yr0:yr1, xc0:xc1] = color
        cx += 4 * scale


# ==============================================================================
# Jones Polarization Calculus, Fresnel Reflectance, Camera Sampling & Ghost Audit
# ==============================================================================
def parse_initial_jones(pol: Any) -> Tuple[complex, complex]:
    """Parse polarization spec ('P', 'S', '+45', '-45', 'RCP', 'LCP', or angle deg) to unit Jones (Jp, Js)."""
    if isinstance(pol, (int, float)) and math.isfinite(float(pol)):
        rad = math.radians(float(pol))
        return complex(math.cos(rad), 0.0), complex(math.sin(rad), 0.0)
    s = str(pol or "P").strip().upper().replace(" ", "")
    inv_s2 = 1.0 / math.sqrt(2.0)
    if s in ("P", "H", "HORIZONTAL", "INPLANE", "TM", "0", "0DEG"):
        return 1.0 + 0.0j, 0.0 + 0.0j
    if s in ("S", "V", "VERTICAL", "OUTOFPLANE", "TE", "90", "90DEG"):
        return 0.0 + 0.0j, 1.0 + 0.0j
    if s in ("+45", "45", "D", "DIAG", "45DEG", "+45DEG"):
        return complex(inv_s2, 0.0), complex(inv_s2, 0.0)
    if s in ("-45", "A", "ANTI", "-45DEG"):
        return complex(inv_s2, 0.0), complex(-inv_s2, 0.0)
    if s in ("RCP", "R", "RIGHT", "CIRCULAR", "CIRC"):
        return complex(inv_s2, 0.0), complex(0.0, -inv_s2)
    if s in ("LCP", "L", "LEFT"):
        return complex(inv_s2, 0.0), complex(0.0, inv_s2)
    try:
        rad = math.radians(float(s.replace("DEG", "").replace("°", "")))
        return complex(math.cos(rad), 0.0), complex(math.sin(rad), 0.0)
    except ValueError:
        return 1.0 + 0.0j, 0.0 + 0.0j


def jones_normalize(jp: complex, js: complex) -> Tuple[complex, complex]:
    nrm = math.hypot(abs(jp), abs(js))
    if nrm <= 1e-15:
        return 1.0 + 0.0j, 0.0 + 0.0j
    return jp / nrm, js / nrm


def jones_summary(jp: complex, js: complex) -> Tuple[str, float, float]:
    """Return human-readable polarization state label and (p_frac, s_frac)."""
    jp, js = jones_normalize(jp, js)
    p_frac = float(abs(jp) ** 2)
    s_frac = float(abs(js) ** 2)
    s1 = p_frac - s_frac
    s2 = float(2.0 * (jp.conjugate() * js).real)
    s3 = float(2.0 * (jp * js.conjugate()).imag)  # +1 for RCP (1, -i)/sqrt(2), -1 for LCP (1, +i)/sqrt(2)
    if p_frac >= 0.97:
        lbl = "P"
    elif s_frac >= 0.97:
        lbl = "S"
    elif s3 >= 0.94:
        lbl = "RCP"
    elif s3 <= -0.94:
        lbl = "LCP"
    elif s2 >= 0.94:
        lbl = "+45°"
    elif s2 <= -0.94:
        lbl = "-45°"
    elif abs(s3) <= 0.12:
        ang = 0.5 * math.degrees(math.atan2(s2, s1))
        lbl = f"Lin {ang:.0f}°"
    else:
        lbl = "Ellip"
    return lbl, round(p_frac, 4), round(s_frac, 4)


def apply_waveplate_jones(
    jp: complex,
    js: complex,
    retarder: str = "qwp",
    fast_axis_deg: float = 45.0,
    retardance_waves: Optional[float] = None,
    reverse_pass: bool = False,
) -> Tuple[complex, complex]:
    """Apply exact 2x2 Jones matrix for a waveplate (QWP/HWP/custom) in right-handed (p, s, k) frame."""
    ret_key = str(retarder or "qwp").strip().lower()
    if retardance_waves is not None:
        waves = float(retardance_waves)
    elif ret_key in ("hwp", "half", "lambda/2", "half_wave"):
        waves = 0.5
    else:
        waves = 0.25
    # Reduce angle modulo 180 deg before radians conversion to avoid large-argument float drift
    ang_mod = float(fast_axis_deg) % 180.0
    # On reverse propagation (k_rev = -k_fwd), local p_hat flips sign while s_hat (+z) stays fixed -> theta -> -theta
    theta = math.radians(-ang_mod if reverse_pass else ang_mod)
    c = math.cos(theta)
    s = math.sin(theta)
    jf = c * jp + s * js
    jslow = -s * jp + c * js
    phase = complex(math.cos(-2.0 * math.pi * waves), math.sin(-2.0 * math.pi * waves))
    jslow_out = jslow * phase
    jp_out = c * jf - s * jslow_out
    js_out = s * jf + c * jslow_out
    return jones_normalize(jp_out, js_out)


def normalize_lidt_mode(raw: Any) -> str:
    """Canonical LIDT fatigue mode normalizer shared across physics, Copilot, and invariant guards."""
    key = str(raw or "1-on-1").strip().lower().replace("_", "-").replace(" ", "-")
    if key in ("s-on-1", "son1", "multi", "multishot", "multi-shot", "fatigue"):
        return "S-on-1"
    return "1-on-1"


def fresnel_amplitudes(inc_deg: float, n_mat: float) -> Tuple[float, float, float, float]:
    """Exact air-to-dielectric signed Fresnel amplitudes (r_s, r_p, t_s, t_p) in right-handed (p, s, k) frame.

    Sign convention matches mirror reflection (jp_refl = +jp, js_refl = -js) at normal incidence:
      r_s = (cos i - n cos t) / (cos i + n cos t)  <= 0  (phase pi)
      r_p = (n cos i - cos t) / (n cos i + cos t)  > 0 below Brewster, 0 at Brewster, < 0 above Brewster.
    """
    n = max(float(n_mat), 1.0)
    ti = math.radians(float(np.clip(inc_deg, 0.0, 89.9)))
    cos_i = math.cos(ti)
    sin_i = math.sin(ti)
    sin_t = sin_i / n
    if sin_t >= 1.0:
        return -1.0, -1.0, 0.0, 0.0
    cos_t = math.sqrt(max(1.0 - sin_t * sin_t, 0.0))
    rs = (cos_i - n * cos_t) / max(cos_i + n * cos_t, 1e-12)
    rp = (n * cos_i - cos_t) / max(n * cos_i + cos_t, 1e-12)
    ts = math.sqrt(max(1.0 - rs * rs, 0.0))
    tp = math.sqrt(max(1.0 - rp * rp, 0.0))
    return float(rs), float(rp), float(ts), float(tp)


def fresnel_rs_rp(inc_deg: float, n_mat: float) -> Tuple[float, float]:
    """Exact air-to-dielectric single-surface Fresnel power reflectances (R_s, R_p)."""
    rs, rp, _, _ = fresnel_amplitudes(inc_deg, n_mat)
    return float(rs * rs), float(rp * rp)


def analyze_camera_sampling(
    params: Dict[str, Any],
    wavelength_nm: float,
    q_t: complex,
    w_t_mm: float,
    w_s_mm: float,
    m2: float,
    ca_mm: float,
    q_s: Optional[complex] = None,
) -> Dict[str, Any]:
    """Audit camera pixel sampling against spot size and coherent diffraction / speckle Nyquist limit (both axes)."""
    pixel_um = max(_f(params.get("pixel_um"), 5.5), 0.1)
    qs_eff = q_s if q_s is not None else q_t
    inv_rt = abs((1.0 / q_t).real)
    inv_rs = abs((1.0 / qs_eff).real)
    w0_t = waist_radius_from_q_mm(q_t, wavelength_nm, m2)
    w0_s = waist_radius_from_q_mm(qs_eff, wavelength_nm, m2)
    lam_eff_mm = float(m2) * float(wavelength_nm) * 1e-6
    theta_cone = max(
        float(w_t_mm) * inv_rt,
        float(w_s_mm) * inv_rs,
        lam_eff_mm / (math.pi * max(w0_t, 1e-6)),
        lam_eff_mm / (math.pi * max(w0_s, 1e-6)),
    )
    f_num_loc = min(999.0, 1.0 / max(2.0 * theta_cone, 1e-6))
    lam_um = float(wavelength_nm) * 1e-3
    airy_um = 1.22 * lam_um * f_num_loc
    nyquist_ratio = (lam_um * f_num_loc) / pixel_um  # >= 2.0 satisfies coherent Nyquist sampling
    spot_dia_um = 2.0 * min(float(w_t_mm), float(w_s_mm)) * 1000.0
    spot_dia_px = spot_dia_um / pixel_um
    sensor_fill_pct = 100.0 * (2.0 * max(float(w_t_mm), float(w_s_mm))) / max(float(ca_mm), 0.5)
    undersampled_spot = spot_dia_px < 4.0
    undersampled_speckle = nyquist_ratio < 2.0
    undersampled = undersampled_spot or undersampled_speckle
    return {
        "pixel_um": round(pixel_um, 3),
        "f_number_loc": round(f_num_loc, 2),
        "airy_radius_um": round(airy_um, 2),
        "nyquist_ratio": round(nyquist_ratio, 2),
        "spot_dia_um": round(spot_dia_um, 2),
        "spot_dia_px": round(spot_dia_px, 2),
        "sensor_fill_pct": round(sensor_fill_pct, 2),
        "undersampled": bool(undersampled),
        "severe_aliasing": bool(spot_dia_px < 2.5),
    }


# ==============================================================================
# Gaussian Beam & Ray State
# ==============================================================================
@dataclass
class BeamRay:
    x: float
    y: float
    dir_deg: float
    q_t: complex               # Tangential (in-plane) complex Gaussian parameter (mm)
    q_s: complex               # Sagittal (out-of-plane) complex Gaussian parameter (mm)
    wavelength_nm: float
    energy_mj: float
    pulse_fs: float
    m2: float
    branch: str = "main"       # "main" | "split" | "ref"
    label: str = "Main Beam"
    opl_mm: float = 0.0
    depth: int = 0
    max_distance_mm: Optional[float] = None
    last_element_id: Optional[str] = None
    source_label: str = "Laser"
    tau0_fs: float = 0.0
    gdd_fs2: float = 0.0
    tod_fs3: float = 0.0
    b_integral_rad: float = 0.0
    cw: bool = False
    power_mw: float = 0.0
    prev_grating_d_nm: Optional[float] = None
    prev_grating_order: Optional[int] = None
    jones_p: complex = 1.0 + 0.0j
    jones_s: complex = 0.0 + 0.0j
    ref_wavelength_nm: float = 0.0
    z_defocus_rad: float = 0.0
    z_astig_rad: float = 0.0
    z_astig45_rad: float = 0.0
    z_coma_rad: float = 0.0
    z_spherical_rad: float = 0.0
    converging_t: bool = False
    parent_hit_idx: Optional[int] = None
    hole_port: str = ""        # "" | "annular" | "core" (immediate outgoing port from hole_mirror)


def _is_real_focus_converging(q: complex) -> bool:
    """True only when beam converges toward a real geometrical focus (|Re(q)| > 2*Im(q)),
    avoiding false pupil inversion at gently collimated Gaussian waists (e.g. after 4f L2)."""
    return bool(q.real < -1e-3 and abs(q.real) > 2.0 * max(abs(q.imag), 1e-9))


def gaussian_radius_mm(q: complex, wavelength_nm: float, m2: float) -> float:
    """Compute real 1/e^2 Gaussian intensity radius w(z) in mm from q (mm)."""
    lam_eff_mm = float(m2) * float(wavelength_nm) * 1e-6
    inv_q = 1.0 / q
    im_part = -inv_q.imag
    if im_part <= 1e-18:
        # Guard numerical underflow
        im_part = max(abs(q.imag) / max(abs(q) ** 2, 1e-18), 1e-18)
    w_sq = lam_eff_mm / (math.pi * im_part)
    return math.sqrt(max(w_sq, 1e-14))


def waist_radius_from_q_mm(q: complex, wavelength_nm: float, m2: float) -> float:
    """Exact focal waist radius w_0 of the Gaussian mode represented by q."""
    lam_eff_mm = float(m2) * float(wavelength_nm) * 1e-6
    z_r = max(abs(q.imag), 1e-15)
    return math.sqrt(lam_eff_mm * z_r / math.pi)


def apply_focusing_power(q: complex, focal_length_mm: Optional[float]) -> complex:
    if focal_length_mm is None or abs(float(focal_length_mm)) < 1e-9:
        return q
    inv_q_out = (1.0 / q) - (1.0 / float(focal_length_mm))
    if abs(inv_q_out) < 1e-18:
        return complex(1e12, q.imag)
    return 1.0 / inv_q_out


def _source_initial_power_mw(params: Optional[Dict[str, Any]], is_cw: bool) -> float:
    """Canonical initial CW/average power (mW) shared by source launch and return-feedback auditing."""
    p = params or {}
    rep_hz = max(_f(p.get("rep_hz"), 1000.0), 1e-3)
    e_raw = max(_f(p.get("energy_mj"), 1.0), 1e-12)
    if is_cw:
        return max(_f(p.get("power_mw"), e_raw * rep_hz), 1e-9)
    return e_raw * rep_hz


def is_cw_source(params: Optional[Dict[str, Any]]) -> bool:
    """Canonical CW-vs-pulsed source classifier shared across trace, BOM, summary, and UI.

    Never misclassifies nanosecond/microsecond Q-switched pulses as CW:
    - Explicit `cw` boolean takes precedence.
    - Otherwise `cw=True` only when `power_mw` is provided and either `pulse_fs` is
      omitted/None or `energy_mj` is 0/omitted.
    """
    p = params or {}
    if p.get("cw") is not None:
        return bool(p.get("cw"))
    has_pw = p.get("power_mw") is not None and p.get("power_mw") != ""
    if has_pw:
        has_pulse = p.get("pulse_fs") is not None and p.get("pulse_fs") != ""
        has_pos_energy = p.get("energy_mj") is not None and p.get("energy_mj") != "" and _f(p.get("energy_mj"), 0.0) > 0.0
        if not has_pulse and not has_pos_energy:
            return True
    return False


def compute_peak_intensity_and_a0(
    energy_mj: float,
    pulse_fs: float,
    w_t_mm: float,
    w_s_mm: float,
    wavelength_nm: float,
    cw: bool = False,
    power_mw: float = 0.0,
) -> Tuple[float, float]:
    """
    Compute exact peak intensity (W/cm^2) and normalized vector potential a_0.
    For CW beams (`cw=True`), uses exact Gaussian irradiance I = 2 P / (pi w_t w_s).
    For pulsed beams, uses Gaussian temporal peak factor 2*sqrt(ln(2)/pi)*E/tau.
    """
    if cw:
        p_peak_w = max(float(power_mw), 0.0) * 1e-3
    else:
        e_j = max(float(energy_mj), 0.0) * 1e-3
        tau_s = max(float(pulse_fs), 1e-3) * 1e-15
        # Gaussian temporal peak factor: 2 * sqrt(ln 2 / pi) = 0.9394372787
        p_peak_w = 0.9394372786996513 * (e_j / tau_s)
    wt_cm = max(float(w_t_mm) * 0.1, 1e-9)
    ws_cm = max(float(w_s_mm) * 0.1, 1e-9)
    i_peak = (2.0 * p_peak_w) / (math.pi * wt_cm * ws_cm)
    lam_um = float(wavelength_nm) * 1e-3
    a0 = 0.8549 * lam_um * math.sqrt(max(i_peak, 0.0) / 1.0e18)
    return float(i_peak), float(a0)


# ==============================================================================
# Ray-Segment & Table Boundary Intersection Geometry
# ==============================================================================
def intersect_ray_segment(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    min_t: float = 1e-4,
) -> Optional[Tuple[float, float, np.ndarray]]:
    """
    Intersect ray O + t * D (t > min_t) with line segment A + u * (B - A), u in [0, 1].
    Returns (t_mm, signed_offset_from_center_mm, hit_point) if hit, else None.
    """
    v2 = seg_b - seg_a
    cross_d_v2 = float(ray_d[0] * v2[1] - ray_d[1] * v2[0])
    if abs(cross_d_v2) < 1e-12:
        return None
    diff = seg_a - ray_o
    t = float(diff[0] * v2[1] - diff[1] * v2[0]) / cross_d_v2
    u = float(diff[0] * ray_d[1] - diff[1] * ray_d[0]) / cross_d_v2
    if t > min_t and 0.0 <= u <= 1.0:
        hit_pt = ray_o + t * ray_d
        seg_len = float(np.hypot(v2[0], v2[1]))
        offset_mm = (u - 0.5) * seg_len
        return t, offset_mm, hit_pt
    return None


def intersect_table_bounds(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    width_mm: float,
    height_mm: float,
) -> float:
    """Distance t > 0 to table rectangle [0, width_mm] x [0, height_mm]."""
    candidates = []
    if abs(ray_d[0]) > 1e-12:
        for bx in (0.0, float(width_mm)):
            tx = (bx - ray_o[0]) / ray_d[0]
            if tx > 1e-4:
                yy = ray_o[1] + tx * ray_d[1]
                if -1e-3 <= yy <= height_mm + 1e-3:
                    candidates.append(tx)
    if abs(ray_d[1]) > 1e-12:
        for by in (0.0, float(height_mm)):
            ty = (by - ray_o[1]) / ray_d[1]
            if ty > 1e-4:
                xx = ray_o[0] + ty * ray_d[0]
                if -1e-3 <= xx <= width_mm + 1e-3:
                    candidates.append(ty)
    return float(min(candidates)) if candidates else 500.0


def element_hit_geometry(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    el: Dict[str, Any],
) -> Optional[Tuple[float, np.ndarray, bool, float]]:
    """
    Find earliest valid intersection of ray with optical element `el`.
    For reflective mirrors, tests BOTH the front high-reflectivity face AND the
    opaque substrate box so any back-incident ray is strictly BLOCKED (except
    rays passing strictly through the open central hole of a `hole_mirror`).
    Returns (t_mm, hit_pt, is_back_blocked, signed_offset_mm).
    """
    etype = str(el.get("type", ""))
    if etype == "chamber":
        return None
    if etype == "laser_source":
        cx = _f(el.get("x"), 0.0)
        cy = _f(el.get("y"), 0.0)
        ang = _f(el.get("angle_deg"), 0.0)
        dia = max(_f(el.get("diameter_mm"), 40.0), 4.0)
        C = np.array([cx, cy], dtype=np.float64)
        n_hat = deg2vec(ang)
        t_hat = np.array([-n_hat[1], n_hat[0]], dtype=np.float64)
        half_d = 0.5 * max(26.0, dia * 0.75)
        res = intersect_ray_segment(ray_o, ray_d, C - half_d * t_hat, C + half_d * t_hat)
        if res is not None:
            return res[0], res[2], False, res[1]
        return None

    cx = _f(el.get("x"), 0.0)
    cy = _f(el.get("y"), 0.0)
    ang = _f(el.get("angle_deg"), 0.0)
    dia = max(_f(el.get("diameter_mm"), 25.4), 2.0)
    thick = max(_f(el.get("thickness_mm"), 6.0), 1.0)
    params = el.get("params") or {}

    C = np.array([cx, cy], dtype=np.float64)
    n_hat = deg2vec(ang)
    t_hat = np.array([-n_hat[1], n_hat[0]], dtype=np.float64)
    if etype == "d_mirror":
        cut_frac = float(np.clip(_f(params.get("cut_fraction"), 0.5), 0.25, 0.85))
        half_d = 0.5 * dia * cut_frac
    elif etype == "pbs":
        half_d = 0.5 * dia * math.sqrt(2.0)
    else:
        half_d = 0.5 * dia

    f_a = C - half_d * t_hat
    f_b = C + half_d * t_hat

    if etype in REFLECTIVE_TYPES:
        dot_kn = float(np.dot(ray_d, n_hat))
        front_hit = intersect_ray_segment(ray_o, ray_d, f_a, f_b)
        if dot_kn < -1e-9 and front_hit is not None:
            return front_hit[0], front_hit[2], False, front_hit[1]

        # Rear incidence through the central open hole of a hole_mirror passes unobstructed
        if etype == "hole_mirror" and dot_kn > 1e-9 and front_hit is not None:
            hole_half = 0.5 * float(np.clip(_f(params.get("hole_dia_mm"), 12.0), 0.5, dia * 0.9))
            b_a = f_a - thick * n_hat
            b_b = f_b - thick * n_hat
            back_hit = intersect_ray_segment(ray_o, ray_d, b_a, b_b)
            if back_hit is not None and abs(back_hit[1]) < hole_half and abs(front_hit[1]) < hole_half:
                return None

        # Check all 4 faces of opaque substrate block [front, back, side1, side2]
        b_a = f_a - thick * n_hat
        b_b = f_b - thick * n_hat
        best_t = None
        best_pt = None
        best_off = 0.0
        for sa, sb in ((f_a, f_b), (b_a, b_b), (f_a, b_a), (f_b, b_b)):
            res = intersect_ray_segment(ray_o, ray_d, sa, sb)
            if res is not None and (best_t is None or res[0] < best_t):
                best_t = res[0]
                best_off = res[1]
                best_pt = res[2]
        if best_t is not None and best_pt is not None:
            return best_t, best_pt, True, best_off
        return None

    res = intersect_ray_segment(ray_o, ray_d, f_a, f_b)
    if res is not None:
        return res[0], res[2], False, res[1]
    return None


def nearest_m6_hole_index(x_mm: float, y_mm: float, grid_mm: float = 25.0) -> str:
    g = max(float(grid_mm), 1.0)
    col = int(round(float(x_mm) / g))
    row = int(round(float(y_mm) / g))
    return f"C{col:02d}-R{row:02d}"


def audit_ghost_reflections(
    elements: List[Dict[str, Any]],
    ghost_candidates: List[Dict[str, Any]],
    width_mm: float,
    height_mm: float,
    hotspot_factor: float = 1.0,
    lidt_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    1st-order AR-coating back-reflection ghost-focus & laser-feedback hazard auditor.
    Checks:
      1. Converging lens rear-surface cat's-eye ghost focusing onto/near upstream optics
         (f_ghost = (n-1)/(2n-1) * f for biconvex, or f/2 for plano-convex).
      2. Specular near-normal retro-reflection from flat windows/filters/etalons straight
         back into an upstream laser_source cavity.
    """
    hazards: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    for cand in ghost_candidates:
        el = cand["element"]
        etype = str(el.get("type", ""))
        el_id = str(el.get("id", ""))
        el_label = str(el.get("label", el_id))
        params = el.get("params") or {}
        r_ghost = float(np.clip(_f(params.get("ar_reflectivity_pct"), 0.5 if etype != "beamsplitter" else 0.25) / 100.0, 0.0, 0.2))
        if r_ghost <= 1e-6:
            continue

        hit_pt: np.ndarray = cand["hit_pt"]
        ray_d: np.ndarray = cand["ray_d"]
        n_hat: np.ndarray = cand["n_hat"]
        q2_t: complex = cand["q2_t"]
        q2_s: complex = cand["q2_s"]
        wl_nm: float = cand["wavelength_nm"]
        m2: float = cand["m2"]
        energy_mj: float = cand["energy_mj"] * r_ghost
        power_mw: float = cand["power_mw"] * r_ghost
        tau_fs: float = cand["pulse_fs"]
        is_cw: bool = cand["cw"]
        inc_deg: float = cand["inc_deg"]

        dot_rn = float(np.dot(ray_d, n_hat))
        n_eff = -n_hat if dot_rn > 0.0 else n_hat
        k_ghost = ray_d - 2.0 * float(np.dot(ray_d, n_eff)) * n_eff
        gnorm = float(np.hypot(k_ghost[0], k_ghost[1]))
        if gnorm < 1e-12:
            continue
        k_ghost = k_ghost / gnorm

        f_ghost: Optional[float] = None
        if etype == "lens":
            f_lens = _f(el.get("focal_length_mm") or params.get("efl_mm"), 100.0)
            if f_lens > 1e-3:
                mat_name = str(params.get("material") or "fused_silica")
                n_mat = material_dispersion_props(mat_name, wl_nm)["n"]
                shape = str(params.get("lens_shape") or "biconvex").strip().lower()
                if shape in ("plano_convex", "planoconvex", "pcx"):
                    f_ghost = 0.5 * f_lens
                else:
                    f_ghost = ((n_mat - 1.0) / max(2.0 * n_mat - 1.0, 0.5)) * f_lens

        qg_t = apply_focusing_power(q2_t, f_ghost) if f_ghost is not None else q2_t
        qg_s = apply_focusing_power(q2_s, f_ghost) if f_ghost is not None else q2_s

        # Trace ghost ray upstream to nearest solid element (passing cleanly through open apertures!)
        cur_o = hit_pt.copy()
        dist_accum = 0.0
        skip_ids = {el_id}
        best_t: Optional[float] = None
        best_tgt: Optional[Dict[str, Any]] = None
        best_pt: Optional[np.ndarray] = None
        for _hop in range(len(elements) + 1):
            hop_t: Optional[float] = None
            hop_tgt: Optional[Dict[str, Any]] = None
            hop_pt: Optional[np.ndarray] = None
            hop_off: float = 0.0
            for other in elements:
                oid = str(other.get("id", ""))
                if not oid or oid in skip_ids or other.get("type") == "chamber":
                    continue
                if other.get("type") == "laser_source":
                    ox = _f(other.get("x"), 0.0)
                    oy = _f(other.get("y"), 0.0)
                    oang = _f(other.get("angle_deg"), 0.0)
                    on_hat = deg2vec(oang)
                    ot_hat = np.array([-on_hat[1], on_hat[0]], dtype=np.float64)
                    oca = 0.5 * max(_f(other.get("clear_aperture_mm"), 25.0), 4.0)
                    oc = np.array([ox, oy], dtype=np.float64)
                    sres = intersect_ray_segment(cur_o, k_ghost, oc - oca * ot_hat, oc + oca * ot_hat)
                    if sres is not None and (hop_t is None or sres[0] < hop_t):
                        hop_t, hop_tgt, hop_pt, hop_off = sres[0], other, sres[2], sres[1]
                else:
                    hres = element_hit_geometry(cur_o, k_ghost, other)
                    if hres is not None and (hop_t is None or hres[0] < hop_t):
                        hop_t, hop_tgt, hop_pt, hop_off = hres[0], other, hres[1], hres[3]
            if hop_tgt is None or hop_t is None or hop_pt is None:
                break
            dist_accum += hop_t
            # An open iris / spatial-filter aperture passes on-axis ghost rays through to upstream optics
            if hop_tgt.get("type") == "aperture":
                ap_ca = max(_f(hop_tgt.get("clear_aperture_mm"), 0.5 * _f(hop_tgt.get("diameter_mm"), 25.4)), 0.005)
                if abs(hop_off) < 0.5 * ap_ca:
                    skip_ids.add(str(hop_tgt.get("id", "")))
                    cur_o = hop_pt.copy()
                    continue
            best_t, best_tgt, best_pt = dist_accum, hop_tgt, hop_pt
            break

        if best_tgt is None or best_t is None or best_pt is None:
            continue

        tgt_id = str(best_tgt.get("id", ""))
        tgt_label = str(best_tgt.get("label", tgt_id))
        tgt_type = str(best_tgt.get("type", ""))
        pair_key = (el_id, tgt_id)
        if pair_key in seen_pairs:
            continue

        wg_t = gaussian_radius_mm(qg_t + best_t, wl_nm, m2)
        wg_s = gaussian_radius_mm(qg_s + best_t, wl_nm, m2)
        s_waist = -qg_t.real
        has_real_focus = (f_ghost is not None) and (0.0 < s_waist <= best_t + 20.0)
        focus_near_optic = has_real_focus and (abs(best_t - s_waist) <= 15.0)
        w_min_um = waist_radius_from_q_mm(qg_t, wl_nm, m2) * 1000.0 if has_real_focus else min(wg_t, wg_s) * 1000.0
        focus_pt = hit_pt + max(s_waist, 0.0) * k_ghost if has_real_focus else best_pt

        tgt_params = best_tgt.get("params") or {}
        if is_cw:
            i_ghost, _ = compute_peak_intensity_and_a0(0.0, tau_fs, wg_t, wg_s, wl_nm, cw=True, power_mw=power_mw)
            eff_irrad = i_ghost * hotspot_factor
            cw_lim = max(_f(tgt_params.get("cw_lidt_w_cm2"), 1.0e4 if tgt_type == "camera" else 1.0e6), 1.0) * lidt_scale
            tgt_lidt_pct = 100.0 * eff_irrad / cw_lim
            f_ghost_j = 0.0
        else:
            e_j = max(energy_mj, 0.0) * 1e-3
            f_ghost_j = (2.0 * e_j) / (math.pi * max(wg_t * 0.1, 1e-8) * max(wg_s * 0.1, 1e-8))
            eff_fl = f_ghost_j * hotspot_factor
            tgt_lidt = max(_f(best_tgt.get("lidt_j_cm2"), 1.0), 1e-9) * lidt_scale
            tgt_lidt_pct = 100.0 * eff_fl / tgt_lidt

        retro_source = (tgt_type == "laser_source") and (inc_deg < 2.0)
        is_hazard = (
            retro_source
            or tgt_lidt_pct >= 10.0
            or (focus_near_optic and (tgt_lidt_pct >= 1.0 or (not is_cw and cand["energy_mj"] >= 0.5 and wg_t < 0.5)))
        )
        if not is_hazard:
            continue

        seen_pairs.add(pair_key)
        if tgt_lidt_pct >= 50.0 or (retro_source and not is_cw and cand["energy_mj"] >= 1.0):
            sev = "DANGER"
        else:
            sev = "WARN"

        if retro_source:
            reason = (
                f"Near-normal AR ghost ({100.0 * r_ghost:.2f}%) from {el_label} retro-reflects into "
                f"{tgt_label} (tilt optic >= 2 deg or add isolator)."
            )
        elif focus_near_optic:
            reason = (
                f"1st-order AR ghost focus (f_ghost={f_ghost:.1f} mm, w0={w_min_um:.1f} um) from {el_label} "
                f"lands {abs(best_t - s_waist):.1f} mm from {tgt_label} ({tgt_lidt_pct:.1f}% of target LIDT)."
            )
        else:
            reason = (
                f"High-fluence AR ghost ({100.0 * r_ghost:.2f}%) from {el_label} hits {tgt_label} "
                f"at {tgt_lidt_pct:.1f}% of target LIDT."
            )

        hazards.append({
            "source_id": el_id,
            "source_label": el_label,
            "target_id": tgt_id,
            "target_label": tgt_label,
            "severity": sev,
            "kind": "RETRO_TO_SOURCE" if retro_source else ("GHOST_FOCUS" if focus_near_optic else "GHOST_FLUENCE"),
            "ar_reflectivity_pct": round(100.0 * r_ghost, 3),
            "ghost_f_mm": round(float(f_ghost), 2) if f_ghost is not None else None,
            "ghost_waist_um": round(float(w_min_um), 2),
            "ghost_fluence_j_cm2": float(f_ghost_j),
            "target_lidt_pct": round(float(tgt_lidt_pct), 2),
            "x1": round(float(hit_pt[0]), 2),
            "y1": round(float(hit_pt[1]), 2),
            "x2": round(float(best_pt[0]), 2),
            "y2": round(float(best_pt[1]), 2),
            "focus_x": round(float(focus_pt[0]), 2),
            "focus_y": round(float(focus_pt[1]), 2),
            "message": reason,
        })

    hazards.sort(key=lambda r: (0 if r["severity"] == "DANGER" else 1, -r["target_lidt_pct"]))
    return hazards


# ==============================================================================
# Core Optical Scene Tracer: trace_scene(scene)
# ==============================================================================
def trace_scene(
    scene: Dict[str, Any],
    *,
    include_profile: bool = True,
    include_mech: bool = True,
    ref_wavelength_nm: Optional[float] = None,
) -> Dict[str, Any]:
    table = scene.get("table") or {}
    width_mm = _f(table.get("width_mm"), 1200.0)
    height_mm = _f(table.get("height_mm"), 600.0)
    grid_mm = _f(table.get("grid_mm"), 25.0)
    ambient = str(table.get("ambient") or "air").strip().lower()
    hotspot_factor = float(np.clip(_f(table.get("hotspot_factor"), 1.0), 1.0, 10.0))
    lidt_mode = normalize_lidt_mode(table.get("lidt_mode"))
    s_on_1_factor = float(np.clip(_f(table.get("s_on_1_factor"), 0.70), 0.1, 1.0))
    lidt_scale = s_on_1_factor if lidt_mode == "S-on-1" else 1.0
    elements: List[Dict[str, Any]] = list(scene.get("elements") or [])

    segments: List[Dict[str, Any]] = []
    hits: List[Dict[str, Any]] = []
    ghost_candidates: List[Dict[str, Any]] = []

    # Track main-beam segment chain for continuous 240-point w(z) & Fluence(z) profile
    main_seg_records: List[Tuple[BeamRay, float, str]] = []

    # Initialize queue with all laser_source elements
    queue: List[BeamRay] = []
    for el in elements:
        if el.get("type") == "laser_source":
            params = el.get("params") or {}
            lam_nm = max(_f(params.get("wavelength_nm"), 800.0), 1.0)
            is_cw = is_cw_source(params)
            e_mj = 0.0 if is_cw else max(_f(params.get("energy_mj"), 1.0), 1e-12)
            tau_fs = max(_f(params.get("pulse_fs"), 1.0e9 if is_cw else 50.0), 1e-3)
            rep_hz = max(_f(params.get("rep_hz"), 1000.0), 1e-3)
            power_mw = _source_initial_power_mw(params, is_cw)
            init_gdd = _f(params.get("initial_gdd_fs2"), 0.0)
            init_tod = _f(params.get("initial_tod_fs3"), 0.0)
            init_pulse = tau_fs if is_cw else stretched_pulse_fs(tau_fs, init_gdd)
            w0_mm = max(_f(params.get("w0_mm"), 3.0), 1e-4)
            z0_mm = _f(params.get("z0_mm"), 0.0)
            m2 = max(_f(params.get("m2"), 1.0), 1.0)
            lam_eff_mm = m2 * lam_nm * 1e-6
            z_r = math.pi * (w0_mm ** 2) / lam_eff_mm
            q_init = complex(-z0_mm, z_r)
            jp0, js0 = parse_initial_jones(params.get("polarization", "P"))
            queue.append(
                BeamRay(
                    x=_f(el.get("x"), 100.0),
                    y=_f(el.get("y"), 300.0),
                    dir_deg=_f(el.get("angle_deg"), 0.0),
                    q_t=q_init,
                    q_s=q_init,
                    wavelength_nm=lam_nm,
                    energy_mj=e_mj,
                    pulse_fs=init_pulse,
                    m2=m2,
                    branch="main",
                    label=str(el.get("label", "Laser")),
                    opl_mm=0.0,
                    depth=0,
                    max_distance_mm=None,
                    last_element_id=str(el.get("id", "")),
                    source_label=str(el.get("label", "Laser")),
                    tau0_fs=tau_fs,
                    gdd_fs2=init_gdd,
                    tod_fs3=init_tod,
                    b_integral_rad=0.0,
                    cw=is_cw,
                    power_mw=power_mw,
                    jones_p=jp0,
                    jones_s=js0,
                    ref_wavelength_nm=float(ref_wavelength_nm) if ref_wavelength_nm is not None else lam_nm,
                    converging_t=_is_real_focus_converging(q_init),
                    parent_hit_idx=None,
                )
            )

    MAX_DEPTH = 28
    MAX_SEGMENTS = 180

    while queue and len(segments) < MAX_SEGMENTS:
        ray = queue.pop(0)
        if ray.depth > MAX_DEPTH or (not ray.cw and ray.energy_mj <= 0.0) or (ray.cw and ray.power_mw <= 0.0):
            continue

        ray_o = np.array([ray.x, ray.y], dtype=np.float64)
        ray_d = deg2vec(ray.dir_deg)

        # Find nearest intersecting element
        best_t: Optional[float] = None
        best_el: Optional[Dict[str, Any]] = None
        best_pt: Optional[np.ndarray] = None
        best_back_blocked: bool = False
        best_offset_mm: float = 0.0

        for el in elements:
            el_id = str(el.get("id", ""))
            if el_id and el_id == ray.last_element_id:
                continue
            hres = element_hit_geometry(ray_o, ray_d, el)
            if hres is not None:
                t_cand, pt_cand, back_blk, off_cand = hres
                if best_t is None or t_cand < best_t:
                    best_t = t_cand
                    best_el = el
                    best_pt = pt_cand
                    best_back_blocked = back_blk
                    best_offset_mm = off_cand

        # Check if reference beam or max_distance_mm terminates at free-space focus first
        t_bound = intersect_table_bounds(ray_o, ray_d, width_mm, height_mm)
        if ray.max_distance_mm is not None:
            if best_t is None or ray.max_distance_mm < best_t:
                best_t = min(ray.max_distance_mm, t_bound)
                best_el = None
                best_pt = ray_o + best_t * ray_d

        if best_t is None:
            best_t = t_bound
            best_pt = ray_o + best_t * ray_d

        seg_len = max(float(best_t), 0.0)
        q2_t = ray.q_t + seg_len
        q2_s = ray.q_s + seg_len

        w1_t = gaussian_radius_mm(ray.q_t, ray.wavelength_nm, ray.m2)
        w2_t = gaussian_radius_mm(q2_t, ray.wavelength_nm, ray.m2)
        w1_s = gaussian_radius_mm(ray.q_s, ray.wavelength_nm, ray.m2)
        w2_s = gaussian_radius_mm(q2_s, ray.wavelength_nm, ray.m2)

        # Internal waist detection along segment [0, seg_len]
        s_waist = -ray.q_t.real
        if 0.0 <= s_waist <= seg_len:
            wx = float(ray_o[0] + s_waist * ray_d[0])
            wy = float(ray_o[1] + s_waist * ray_d[1])
            wt_min = waist_radius_from_q_mm(ray.q_t, ray.wavelength_nm, ray.m2)
            q_s_at_wt = ray.q_s + s_waist
            ws_min = gaussian_radius_mm(q_s_at_wt, ray.wavelength_nm, ray.m2)
        elif w1_t <= w2_t:
            wx, wy = float(ray_o[0]), float(ray_o[1])
            wt_min, ws_min = w1_t, w1_s
        else:
            wx, wy = float(best_pt[0]), float(best_pt[1])
            wt_min, ws_min = w2_t, w2_s

        i_peak, a0_seg = compute_peak_intensity_and_a0(
            ray.energy_mj, ray.pulse_fs, wt_min, ws_min, ray.wavelength_nm,
            cw=ray.cw, power_mw=ray.power_mw,
        )

        # Free-space dispersion & B-integral strictly over air sub-intervals outside vacuum chambers
        air_intervals = _segment_air_subintervals(ray_o, ray_d, seg_len, elements, ambient=ambient)
        air_len = sum(b - a for a, b in air_intervals)
        seg_gdd = 0.0
        seg_tod = 0.0
        seg_b = 0.0
        if air_len > 1e-4:
            air_p = material_dispersion_props("air", ray.wavelength_nm)
            seg_gdd = air_p["gvd_fs2_mm"] * air_len
            seg_tod = air_p["tod_fs3_mm"] * air_len
            if not ray.cw and air_p["n2_cm2_w"] > 0.0:
                # Gouy-angle quadrature resolves even micrometer-scale internal focal waists exactly
                e_j = max(ray.energy_mj, 0.0) * 1e-3
                p_peak_w = 0.9394372786996513 * e_j / max(ray.pulse_fs * 1e-15, 1e-24)
                lam_cm = max(ray.wavelength_nm * 1e-7, 1e-9)
                lam_eff_mm = max(ray.m2, 1.0) * ray.wavelength_nm * 1e-6
                z_rt = max(ray.q_t.imag, 1e-6)
                s0_t = -ray.q_t.real
                w0_t = math.sqrt(max(lam_eff_mm * z_rt / math.pi, 1e-18))
                n_quad = 12
                inv_area_int_mm = 0.0
                for sa, sb in air_intervals:
                    psi_a = math.atan2(sa - s0_t, z_rt)
                    psi_b = math.atan2(sb - s0_t, z_rt)
                    dpsi = (psi_b - psi_a) / n_quad
                    for qi in range(n_quad):
                        psi_m = psi_a + (qi + 0.5) * dpsi
                        cos_p = max(math.cos(psi_m), 1e-9)
                        s_m = s0_t + z_rt * math.tan(psi_m)
                        ws_m = gaussian_radius_mm(ray.q_s + s_m, ray.wavelength_nm, ray.m2)
                        inv_area_int_mm += (z_rt / (w0_t * max(ws_m, 1e-9) * cos_p)) * dpsi
                seg_b = (40.0 * air_p["n2_cm2_w"] * p_peak_w / lam_cm) * inv_area_int_mm

        gdd_here = ray.gdd_fs2 + seg_gdd
        tod_here = ray.tod_fs3 + seg_tod
        b_here = ray.b_integral_rad + seg_b
        tau_here = ray.pulse_fs if ray.cw else stretched_pulse_fs(ray.tau0_fs or ray.pulse_fs, gdd_here)

        end_label = str(best_el.get("label", "")) if best_el is not None else "Free Boundary"
        end_id = str(best_el.get("id", "")) if best_el is not None else ""
        pol_lbl, pol_p_frac, pol_s_frac = jones_summary(ray.jones_p, ray.jones_s)
        segments.append({
            "x1": float(ray_o[0]),
            "y1": float(ray_o[1]),
            "x2": float(best_pt[0]),
            "y2": float(best_pt[1]),
            "w1_mm": float(w1_t),
            "w2_mm": float(w2_t),
            "q1_re": float(ray.q_t.real),
            "q1_im": float(ray.q_t.imag),
            "q2_re": float(q2_t.real),
            "q2_im": float(q2_t.imag),
            "length_mm": float(seg_len),
            "dir_deg": float(normalize_angle_deg(ray.dir_deg)),
            "wavelength_nm": float(ray.wavelength_nm),
            "m2": float(ray.m2),
            "energy_mj": float(ray.energy_mj),
            "cw": bool(ray.cw),
            "power_mw": round(float(ray.power_mw), 6),
            "pol_label": pol_lbl,
            "pol_p_frac": pol_p_frac,
            "pol_s_frac": pol_s_frac,
            "branch": ray.branch,
            "from_id": str(ray.last_element_id or ""),
            "to_id": end_id,
            "label": ray.label,
            "target_label": end_label,
            "waist_x": float(wx),
            "waist_y": float(wy),
            "waist_w_mm": float(wt_min),
            "peak_intensity_w_cm2": float(i_peak),
            "a0": float(a0_seg),
            "gdd_fs2": round(float(gdd_here), 2),
            "tod_fs3": round(float(tod_here), 2),
            "b_integral_rad": round(float(b_here), 4),
            "pulse_fs": round(float(tau_here), 3),
            "parent_hit_idx": ray.parent_hit_idx,
            "to_hit_idx": None,
            "hole_port": ray.hole_port,
        })

        if ray.branch == "main":
            main_seg_records.append((ray, seg_len, end_label))

        if best_el is None:
            continue

        # --- Evaluate Hit Physics & Safety Audit at best_el ---
        etype = str(best_el.get("type", ""))
        el_id = str(best_el.get("id", ""))
        el_label = str(best_el.get("label", el_id))
        el_ang = _f(best_el.get("angle_deg"), 0.0)
        n_hat = deg2vec(el_ang)
        dia_mm = max(_f(best_el.get("diameter_mm"), 25.4), 1.0)
        params = best_el.get("params") or {}
        if etype == "d_mirror":
            cut_frac = float(np.clip(_f(params.get("cut_fraction"), 0.5), 0.25, 0.85))
            ca_mm = max(min(_f(best_el.get("clear_aperture_mm"), dia_mm * cut_frac), dia_mm * cut_frac), 0.5)
        else:
            ca_floor = 0.005 if etype == "aperture" else 0.5
            ca_mm = max(_f(best_el.get("clear_aperture_mm"), 0.9 * dia_mm), ca_floor)
        lidt_val = max(_f(best_el.get("lidt_j_cm2"), 1.0), 1e-9)
        eff_lidt_val = lidt_val * lidt_scale
        new_opl = ray.opl_mm + seg_len

        notes: List[str] = []

        # Back-side opaque mirror interception -> STRICT BLOCKED (0% transmission!)
        if etype in REFLECTIVE_TYPES and best_back_blocked:
            cos_back = float(np.clip(-np.dot(ray_d, n_hat), -1.0, 1.0))
            inc_deg = math.degrees(math.acos(cos_back))
            i_back, _ = compute_peak_intensity_and_a0(
                ray.energy_mj, tau_here, w2_t, w2_s, ray.wavelength_nm, cw=ray.cw, power_mw=ray.power_mw
            )
            e_j = ray.energy_mj * 1e-3
            f_norm = 0.0 if ray.cw else (2.0 * e_j) / (math.pi * max(w2_t * 0.1, 1e-7) * max(w2_s * 0.1, 1e-7))
            cw_lim = max(_f(params.get("cw_lidt_w_cm2"), 1.0e6), 1.0) * lidt_scale
            lidt_pct_blk = (100.0 * (i_back * hotspot_factor) / cw_lim) if ray.cw else (100.0 * (f_norm * hotspot_factor) / eff_lidt_val)
            blk_hit_idx = len(hits)
            segments[-1]["to_hit_idx"] = blk_hit_idx
            hits.append({
                "hit_index": blk_hit_idx,
                "parent_hit_idx": ray.parent_hit_idx,
                "element_id": el_id,
                "label": el_label,
                "type": etype,
                "branch": ray.branch,
                "wavelength_nm": float(ray.wavelength_nm),
                "cw": bool(ray.cw),
                "power_mw": round(float(ray.power_mw), 6),
                "pol_label": pol_lbl,
                "pol_p_frac": pol_p_frac,
                "pol_s_frac": pol_s_frac,
                "x": round(float(best_pt[0]), 4),
                "y": round(float(best_pt[1]), 4),
                "inc_angle_deg": round(inc_deg, 3),
                "beam_dia_mm": round(2.0 * w2_t, 4),
                "ca_fill_pct": round(100.0 * (2.0 * w2_t) / ca_mm, 2),
                "peak_fluence_j_cm2": float(f_norm * hotspot_factor),
                "peak_irradiance_w_cm2": float(i_back * hotspot_factor),
                "lidt_j_cm2": float(eff_lidt_val),
                "lidt_pct": round(lidt_pct_blk, 2),
                "opl_mm": round(new_opl, 3),
                "gdd_fs2": round(float(gdd_here), 2),
                "b_integral_rad": round(float(b_here), 4),
                "pulse_fs": round(float(tau_here), 3),
                "status": "BLOCKED",
                "notes": ["Blocked by opaque hatched mirror substrate back side (0% transmission)."],
            })
            continue

        # Incidence angle relative to surface axis/normal
        if etype in REFLECTIVE_TYPES:
            cos_theta = float(np.clip(-np.dot(ray_d, n_hat), 0.0, 1.0))
        else:
            cos_theta = float(np.clip(abs(np.dot(ray_d, n_hat)), 0.0, 1.0))
        inc_deg = math.degrees(math.acos(cos_theta))
        cos_proj = max(cos_theta, 1e-3)

        # Projected footprint & clear-aperture clipping check (includes decentered impact offset + sagittal width)
        beam_dia_mm = 2.0 * w2_t
        proj_dia_mm = max(beam_dia_mm / cos_proj, 2.0 * w2_s)
        eff_dia_mm = proj_dia_mm + 2.0 * abs(best_offset_mm)
        ca_fill_pct = 100.0 * eff_dia_mm / ca_mm

        # Oblique-incidence surface peak fluence (pulsed J/cm^2) & irradiance (CW/peak W/cm^2)
        i_norm, _ = compute_peak_intensity_and_a0(
            ray.energy_mj, tau_here, w2_t, w2_s, ray.wavelength_nm, cw=ray.cw, power_mw=ray.power_mw
        )
        irrad_surf = i_norm * cos_theta * hotspot_factor
        if ray.cw:
            fluence_surf = 0.0
            cw_lim = max(_f(params.get("cw_lidt_w_cm2"), 1.0e4 if etype == "camera" else 1.0e6), 1.0) * lidt_scale
            lidt_pct = 100.0 * irrad_surf / cw_lim
        else:
            e_j = max(ray.energy_mj, 0.0) * 1e-3
            fluence_surf = ((2.0 * e_j * cos_theta) / (
                math.pi * max(w2_t * 0.1, 1e-8) * max(w2_s * 0.1, 1e-8)
            )) * hotspot_factor
            lidt_pct = 100.0 * fluence_surf / eff_lidt_val

        status = "OK"
        if ca_fill_pct > 75.0:
            clip_frac = math.exp(-2.0 / max((eff_dia_mm / ca_mm) ** 2, 1e-9))
            if ca_fill_pct > 100.0:
                notes.append(
                    f"Clear-aperture clipping: effective footprint {eff_dia_mm:.2f} mm > CA {ca_mm:.1f} mm "
                    f"({100.0 * clip_frac:.2f}% wing energy clipped)."
                )
                status = "DANGER" if ca_fill_pct >= 125.0 else "WARN"
            else:
                notes.append(
                    f"Tight clear-aperture margin: footprint fills {ca_fill_pct:.1f}% of CA {ca_mm:.1f} mm "
                    f"(recommended <= 75% to avoid diffraction rings)."
                )
                if status == "OK":
                    status = "WARN"

        if lidt_pct >= 100.0:
            margin_tag = f" [{hotspot_factor:g}x hotspot, {lidt_mode}]" if (hotspot_factor > 1.0 or lidt_mode == "S-on-1") else ""
            if ray.cw:
                notes.append(
                    f"CW irradiance limit exceeded: {irrad_surf:.3g} W/cm² ({lidt_pct:.1f}% of CW threshold{margin_tag})."
                )
            else:
                notes.append(
                    f"LIDT exceeded: peak fluence {fluence_surf:.3g} J/cm² is {lidt_pct:.1f}% of {eff_lidt_val:.3g} J/cm² threshold{margin_tag}."
                )
            status = "DANGER"
        elif lidt_pct >= 50.0:
            margin_tag = f" [{hotspot_factor:g}x hotspot, {lidt_mode}]" if (hotspot_factor > 1.0 or lidt_mode == "S-on-1") else ""
            if ray.cw:
                notes.append(f"Elevated CW irradiance: {irrad_surf:.3g} W/cm² ({lidt_pct:.1f}% of CW limit{margin_tag}).")
            else:
                notes.append(f"Elevated fluence: {fluence_surf:.3g} J/cm² ({lidt_pct:.1f}% of LIDT{margin_tag}).")
            if status == "OK":
                status = "WARN"

        if etype == "aperture" and abs(best_offset_mm) >= 0.5 * ca_mm - 1e-9:
            status = "BLOCKED"
            notes.append(
                f"Beam center offset ({abs(best_offset_mm):.3f} mm) blocked by opaque aperture blade "
                f"(clear aperture radius {0.5 * ca_mm:.3f} mm)."
            )

        # Camera pixel & coherent Nyquist sampling audit
        sampling_audit: Optional[Dict[str, Any]] = None
        if etype == "camera":
            sampling_audit = analyze_camera_sampling(
                params, ray.wavelength_nm, q2_t, w2_t, w2_s, ray.m2, ca_mm, q_s=q2_s
            )
            if sampling_audit["undersampled"]:
                notes.append(
                    f"Camera sampling check (p={sampling_audit['pixel_um']:g} um): spot={sampling_audit['spot_dia_px']:.1f} px, "
                    f"Nyquist lambda*f/#/p = {sampling_audit['nyquist_ratio']:.2f}x (recommend >= 2.0x)."
                )
                if sampling_audit["severe_aliasing"] and status == "OK":
                    status = "WARN"

        # Unidirectional Faraday isolator check (blocks reverse cat's-eye return beam)
        if etype == "filter" and params.get("is_isolator"):
            fwd_deg = _f(params.get("forward_angle_deg"), 0.0)
            fwd_vec = deg2vec(fwd_deg)
            if float(np.dot(ray_d, fwd_vec)) < 0.0:
                status = "BLOCKED"
                iso_db = _f(params.get("isolation_db"), 35.0)
                notes.append(f"Reverse return beam rejected by Faraday isolator ({iso_db:.0f} dB cat's-eye protection).")

        # OAP off-axis alignment check
        if etype == "oap":
            oaa_nom = _f(params.get("oaa_deg"), 90.0)
            actual_defl = 2.0 * inc_deg
            if abs(actual_defl - oaa_nom) > 1.5:
                notes.append(
                    f"OAP off-axis angle mismatch: 2*theta_i = {actual_defl:.1f}° vs design OAA {oaa_nom:.1f}°."
                )
                if status == "OK":
                    status = "WARN"

        # Deformable mirror oblique-incidence (AOI > 15 deg) & pupil-underfill (< 40% CA) engineering audit
        dm_audit: Optional[Dict[str, Any]] = None
        if etype == "deformable_mirror" and status != "BLOCKED":
            cos_dm = max(math.cos(math.radians(inc_deg)), 1e-6)
            opd_eff_pct = 100.0 * cos_dm
            elong_x = 1.0 / cos_dm
            warn_oblique = inc_deg > 15.0
            warn_underfill = ca_fill_pct < 40.0
            dm_audit = {
                "aoi_deg": round(inc_deg, 2),
                "opd_efficiency_pct": round(opd_eff_pct, 1),
                "footprint_elongation": round(elong_x, 3),
                "ca_fill_pct": round(ca_fill_pct, 1),
                "warn_oblique": bool(warn_oblique),
                "warn_underfill": bool(warn_underfill),
            }
            if warn_oblique:
                notes.append(
                    f"DM oblique incidence (AOI={inc_deg:.1f}° > 15°): effective OPD stroke drops to "
                    f"{opd_eff_pct:.1f}% (cos θ), beam elongates {elong_x:.2f}x on facesheet, and defocus "
                    f"couples into oblique astigmatism; prefer near-normal AOI <= 10°."
                )
                if status == "OK":
                    status = "WARN"
            if warn_underfill:
                notes.append(
                    f"DM pupil underfilled ({ca_fill_pct:.1f}% < 40% of clear aperture): actuator spatial "
                    f"resolution is underutilized (target 60–75% CA fill)."
                )
                if status == "OK":
                    status = "WARN"

        # Narrowband filter & Fabry-Perot etalon converging-beam (f/#), tilt & IndWFE audit
        filter_audit = analyze_spectral_filter_hit(
            etype, params, ray.wavelength_nm, inc_deg, q2_t, w2_t, ray.m2, q_s=q2_s, w_s_mm=w2_s
        )
        if filter_audit is not None:
            if filter_audit["warn_tilt"]:
                notes.append(
                    f"Tilt blueshift {filter_audit['blueshift_nm']:+.3f} nm exceeds 0.5x passband "
                    f"(FWHM {filter_audit['fwhm_0_nm']:.3f} nm, n_eff={filter_audit['n_eff']})."
                )
                if status == "OK":
                    status = "WARN"
            if filter_audit["warn_cone"]:
                notes.append(
                    f"Converging beam (f/{filter_audit['f_number_loc']:.1f}) cone spread "
                    f"{filter_audit['cone_spread_nm']:.3f} nm broadens FWHM to {filter_audit['fwhm_eff_nm']:.3f} nm "
                    f"(peak T x{filter_audit['trans_factor']:.2f})."
                )
                if status == "OK":
                    status = "WARN"
            if filter_audit.get("warn_wfe"):
                notes.append(
                    f"Converging-cone induced wavefront error ({filter_audit['cavities']}-cav): "
                    f"IndWFE = {filter_audit['ind_wfe_rms_nm']:.1f} nm RMS (est. Strehl {filter_audit['est_strehl']:.2f} < 0.80)."
                )
                if status == "OK":
                    status = "WARN"
            if etype == "etalon" and filter_audit["fsr_nm"] is not None:
                notes.append(
                    f"Fabry-Perot etalon: FSR={filter_audit['fsr_nm']:.3f} nm, "
                    f"F={filter_audit['finesse']:.1f}, FWHM_eff={filter_audit['fwhm_eff_nm']:.4f} nm, "
                    f"IndWFE={filter_audit['ind_wfe_rms_nm']:.1f} nm."
                )

        # Substrate material dispersion (GDD/TOD) & nonlinear Kerr B-integral for transmissive optics
        el_gdd = _f(params.get("gdd_fs2"), 0.0)
        el_tod = _f(params.get("tod_fs3"), 0.0)
        el_b = 0.0
        if etype in ("lens", "beamsplitter", "pbs", "waveplate", "filter", "etalon", "prism"):
            mat_name = str(params.get("material") or "fused_silica")
            path_mm = max(_f(best_el.get("thickness_mm"), 2.0 if etype == "waveplate" else 5.0), 0.0)
            if etype == "etalon":
                path_mm = max(_f(params.get("thickness_um"), 75.0) * 1e-3, 0.001)
            elif etype == "pbs":
                path_mm = max(_f(best_el.get("diameter_mm"), 25.4), 5.0)
            mprops = material_dispersion_props(mat_name, ray.wavelength_nm)
            if params.get("gdd_fs2") is None:
                el_gdd = mprops["gvd_fs2_mm"] * path_mm
            if params.get("tod_fs3") is None:
                el_tod = mprops["tod_fs3_mm"] * path_mm
            if not ray.cw and path_mm > 1e-4 and mprops["n2_cm2_w"] > 0.0:
                i_loc, _ = compute_peak_intensity_and_a0(ray.energy_mj, tau_here, w2_t, w2_s, ray.wavelength_nm)
                el_b = (2.0 * math.pi / max(ray.wavelength_nm * 1e-7, 1e-9)) * mprops["n2_cm2_w"] * i_loc * (path_mm * 0.1)

        gdd_after = gdd_here + el_gdd
        tod_after = tod_here + el_tod
        b_after = b_here + el_b
        tau0_eff = ray.tau0_fs or ray.pulse_fs
        tau_after = tau_here if ray.cw else stretched_pulse_fs(tau0_eff, gdd_after)

        if not ray.cw and b_after >= 1.0 and (el_b > 0.01 or seg_b > 0.01):
            src_med = params.get("material", "fused_silica") if el_b >= seg_b else "air path"
            if b_after >= 3.0:
                notes.append(
                    f"DANGER High nonlinear B-integral: cumulative B = {b_after:.2f} rad "
                    f"(delta +{el_b + seg_b:.2f} rad in {src_med}; severe self-focusing >= 3 rad)."
                )
                if status != "BLOCKED":
                    status = "DANGER"
            else:
                notes.append(
                    f"Elevated B-integral: cumulative B = {b_after:.2f} rad "
                    f"(delta +{el_b + seg_b:.2f} rad in {src_med}; self-focusing risk >= 1 rad)."
                )
                if status == "OK":
                    status = "WARN"

        # 180-deg pupil inversion (x,y)->(-x,-y) whenever a converging beam crosses a real intermediate focus
        crossed_focus = bool(ray.converging_t and q2_t.real >= -1e-3)
        z_def_in = float(ray.z_defocus_rad)
        z_ast_in = float(ray.z_astig_rad)
        z_a45_in = float(ray.z_astig45_rad)
        z_com_in = float(-ray.z_coma_rad if crossed_focus else ray.z_coma_rad)
        z_sph_in = float(ray.z_spherical_rad)
        conv_after_seg = bool(ray.converging_t and not crossed_focus)

        cur_hit_idx = len(hits)
        segments[-1]["to_hit_idx"] = cur_hit_idx
        hits.append({
            "hit_index": cur_hit_idx,
            "parent_hit_idx": ray.parent_hit_idx,
            "element_id": el_id,
            "label": el_label,
            "type": etype,
            "branch": ray.branch,
            "wavelength_nm": float(ray.wavelength_nm),
            "cw": bool(ray.cw),
            "power_mw": round(float(ray.power_mw), 6),
            "pol_label": pol_lbl,
            "pol_p_frac": pol_p_frac,
            "pol_s_frac": pol_s_frac,
            "x": round(float(best_pt[0]), 4),
            "y": round(float(best_pt[1]), 4),
            "inc_angle_deg": round(inc_deg, 3),
            "beam_dia_mm": round(beam_dia_mm, 4),
            "ca_fill_pct": round(ca_fill_pct, 2),
            "ca_fill_pct_raw": float(ca_fill_pct),
            "peak_fluence_j_cm2": float(fluence_surf),
            "peak_irradiance_w_cm2": float(irrad_surf),
            "lidt_j_cm2": float(eff_lidt_val),
            "lidt_pct": round(lidt_pct, 2),
            "opl_mm": round(new_opl, 3),
            "gdd_fs2": round(float(gdd_after), 2),
            "b_integral_rad": round(float(b_after), 4),
            "pulse_fs": round(float(tau_after), 3),
            "filter_audit": filter_audit,
            "sampling_audit": sampling_audit,
            "dm_audit": dm_audit,
            "upstream_zernike": {
                "defocus_rad": round(z_def_in, 5),
                "astig_rad": round(z_ast_in, 5),
                "astig45_rad": round(-z_a45_in if etype in REFLECTIVE_TYPES else z_a45_in, 5),
                "coma_rad": round(-z_com_in if etype in REFLECTIVE_TYPES else z_com_in, 5),
                "spherical_rad": round(z_sph_in, 5),
            },
            "status": status,
            "notes": notes,
        })

        if include_mech and status != "BLOCKED" and ray.branch in ("main", "split") and etype in ("lens", "filter", "etalon", "beamsplitter"):
            ghost_candidates.append({
                "element": best_el,
                "hit_pt": best_pt.copy(),
                "ray_d": ray_d.copy(),
                "n_hat": n_hat.copy(),
                "q2_t": q2_t,
                "q2_s": q2_s,
                "wavelength_nm": float(ray.wavelength_nm),
                "m2": float(ray.m2),
                "energy_mj": float(ray.energy_mj),
                "power_mw": float(ray.power_mw),
                "pulse_fs": float(tau_here),
                "cw": bool(ray.cw),
                "inc_deg": float(inc_deg),
            })

        if status == "BLOCKED" or etype in SENSOR_STOP_TYPES or etype == "laser_source":
            if etype == "laser_source":
                src_p = best_el.get("params") or {}
                src_base = _source_initial_power_mw(src_p, True) if ray.cw else max(_f(src_p.get("energy_mj"), 1.0), 1e-12)
                ret_val = ray.power_mw if ray.cw else ray.energy_mj
                ret_frac = ret_val / src_base
                iso_db = -10.0 * math.log10(max(ret_frac, 1e-9))
                hits[-1]["notes"].append(
                    f"Return feedback into laser aperture: {100.0 * ret_frac:.3f}% ({iso_db:.1f} dB isolation)."
                )
                if ret_frac >= 0.10:
                    hits[-1]["status"] = "DANGER"
                elif ret_frac >= 0.01 and hits[-1]["status"] == "OK":
                    hits[-1]["status"] = "WARN"
            continue

        # --- Spawn Outgoing Rays by Element Physics ---
        hx, hy = float(best_pt[0]), float(best_pt[1])
        t_hat = np.array([-n_hat[1], n_hat[0]], dtype=np.float64)
        jp_refl, js_refl = jones_normalize(ray.jones_p, -ray.jones_s)
        # In-plane reflection flips horizontal pupil coordinate x -> -x: odd-in-x Zernike modes (astig45, coma) invert sign
        rz_def = z_def_in
        rz_ast = z_ast_in
        rz_a45 = -z_a45_in
        rz_com = -z_com_in
        rz_sph = z_sph_in

        if etype in ("flat_mirror", "d_mirror", "deformable_mirror"):
            k_out = ray_d - 2.0 * float(np.dot(ray_d, n_hat)) * n_hat
            out_deg = normalize_angle_deg(vec2deg(k_out))
            refl = _f(params.get("reflectivity_pct"), 99.5) / 100.0
            f_val = best_el.get("focal_length_mm")
            if f_val is not None and abs(_f(f_val, 0.0)) > 1e-6:
                fv = _f(f_val, 0.0)
                qt_out = apply_focusing_power(q2_t, fv * cos_proj)
                qs_out = apply_focusing_power(q2_s, fv / cos_proj)
                out_conv = _is_real_focus_converging(qt_out)
            else:
                qt_out, qs_out = q2_t, q2_s
                out_conv = conv_after_seg
            out_z_def, out_z_ast, out_z_a45, out_z_com, out_z_sph = rz_def, rz_ast, rz_a45, rz_com, rz_sph
            if etype == "deformable_mirror":
                out_z_def += _f(params.get("defocus_rad"), 0.0)
                out_z_ast += _f(params.get("astig_rad"), 0.0)
                out_z_a45 += _f(params.get("astig45_rad"), 0.0)
                out_z_com += _f(params.get("coma_rad"), 0.0)
                out_z_sph += _f(params.get("spherical_rad"), 0.0)
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * refl,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * refl,
                jones_p=jp_refl, jones_s=js_refl,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=out_z_def, z_astig_rad=out_z_ast, z_astig45_rad=out_z_a45,
                z_coma_rad=out_z_com, z_spherical_rad=out_z_sph,
                converging_t=out_conv,
                parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "hole_mirror":
            k_out = ray_d - 2.0 * float(np.dot(ray_d, n_hat)) * n_hat
            out_deg = normalize_angle_deg(vec2deg(k_out))
            refl = _f(params.get("reflectivity_pct"), 99.5) / 100.0
            hole_d = float(np.clip(_f(params.get("hole_dia_mm"), 12.0), 0.5, dia_mm * 0.9))
            r_h = 0.5 * hole_d * cos_proj
            hits[-1]["hole_dia_projected_mm"] = round(2.0 * r_h, 4)
            f_core = 1.0 - math.exp(-2.0 * ((r_h / max(w2_t, 1e-6)) ** 2))
            f_ann = max(0.0, 1.0 - f_core)
            hits[-1]["notes"].append(
                f"Annular reflection {100.0 * f_ann:.1f}% | Central hole (dia {hole_d:g} mm) transmission {100.0 * f_core:.1f}%."
            )
            # Reflected annular beam (primary branch)
            if f_ann * refl > 1e-4:
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=out_deg, q_t=q2_t, q_s=q2_s,
                    wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * refl * f_ann,
                    pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                    label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                    cw=ray.cw, power_mw=ray.power_mw * refl * f_ann,
                    jones_p=jp_refl, jones_s=js_refl,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=rz_def, z_astig_rad=rz_ast, z_astig45_rad=rz_a45,
                    z_coma_rad=rz_com, z_spherical_rad=rz_sph,
                    converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
                    hole_port="annular",
                ))
            # Transmitted central core branch through hole
            if f_core > 1e-4:
                w_core = min(w2_t, max(r_h, 0.25))
                lam_eff_mm = ray.m2 * ray.wavelength_nm * 1e-6
                inv_r = (1.0 / q2_t).real
                inv_im = -lam_eff_mm / (math.pi * max(w_core ** 2, 1e-8))
                q_core = 1.0 / complex(inv_r, inv_im)
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=ray.dir_deg, q_t=q_core, q_s=q_core,
                    wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * f_core,
                    pulse_fs=tau_after, m2=ray.m2, branch="split" if ray.branch == "main" else ray.branch,
                    label=f"{el_label} Core", opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                    cw=ray.cw, power_mw=ray.power_mw * f_core,
                    jones_p=ray.jones_p, jones_s=ray.jones_s,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                    z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                    z_spherical_rad=z_sph_in,
                    converging_t=_is_real_focus_converging(q_core),
                    parent_hit_idx=cur_hit_idx,
                    hole_port="core",
                ))

        elif etype == "grating":
            n_lpmm = max(_f(params.get("groove_density_lpmm"), 1200.0), 10.0)
            d_nm = 1.0e6 / n_lpmm
            order_m = int(round(_f(params.get("order"), -1)))
            refl = _f(params.get("reflectivity_pct"), 90.0) / 100.0
            k_back = -ray_d
            sin_a = float(np.dot(k_back, t_hat))
            cos_a = max(float(np.dot(k_back, n_hat)), 1e-6)
            sin_b = (order_m * ray.wavelength_nm / d_nm) - sin_a
            if abs(sin_b) >= 0.999:
                hits[-1]["status"] = "BLOCKED"
                hits[-1]["notes"].append(
                    f"Diffraction order m={order_m} is evanescent at {n_lpmm:g} l/mm (|sin beta|={abs(sin_b):.3f} >= 1)."
                )
                continue
            cos_b = math.sqrt(max(1.0 - sin_b * sin_b, 1e-9))
            k_out = cos_b * n_hat + sin_b * t_hat
            out_deg = normalize_angle_deg(vec2deg(k_out))
            mag_t = cos_b / cos_a
            qt_out = (mag_t * mag_t) * q2_t
            qs_out = q2_s

            # Single-pass Treacy grating-pair negative GDD & positive TOD (Treacy 1969)
            # At parallel grating G2, inter-grating diffraction angle theta_d equals G2 incidence angle alpha_2 (cos_a, sin_a).
            gdd_grating = gdd_after
            tod_grating = tod_after
            treacy_note = ""
            if (
                ray.prev_grating_d_nm is not None
                and abs(ray.prev_grating_d_nm - d_nm) / d_nm < 0.02
                and order_m != 0
                and abs(order_m) == abs(ray.prev_grating_order or order_m)
                and seg_len > 1.0
            ):
                lam_um = ray.wavelength_nm * 1e-3
                d_um = d_nm * 1e-3
                l_um = seg_len * 1000.0
                c_um_fs = 0.299792458
                gdd_pair = -(
                    (order_m ** 2) * (lam_um ** 3) * l_um
                ) / (2.0 * math.pi * (c_um_fs ** 2) * (d_um ** 2) * max(cos_a ** 2, 1e-4))
                tod_pair = -gdd_pair * (3.0 * lam_um / (2.0 * math.pi * c_um_fs)) * (
                    1.0 + (order_m * lam_um / d_um) * (sin_a / max(cos_a ** 2, 1e-4))
                )
                gdd_grating += gdd_pair
                tod_grating += tod_pair
                treacy_note = f" | Treacy pair GDD {gdd_pair:+.0f} fs² (L={seg_len:.1f} mm)"
            tau_grating = tau_after if ray.cw else stretched_pulse_fs(tau0_eff, gdd_grating)
            hits[-1]["gdd_fs2"] = round(float(gdd_grating), 2)
            hits[-1]["pulse_fs"] = round(float(tau_grating), 3)
            hits[-1]["notes"].append(
                f"Grating {n_lpmm:g} l/mm (m={order_m}): alpha={math.degrees(math.asin(np.clip(sin_a,-1,1))):.1f}°, "
                f"beta={math.degrees(math.asin(sin_b)):.1f}°, anamorphic M={mag_t:.2f}x{treacy_note}."
            )
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * refl,
                pulse_fs=tau_grating, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_grating, tod_fs3=tod_grating, b_integral_rad=b_after,
                prev_grating_d_nm=None if ray.prev_grating_d_nm is not None else d_nm,
                prev_grating_order=None if ray.prev_grating_d_nm is not None else order_m,
                cw=ray.cw, power_mw=ray.power_mw * refl,
                jones_p=jp_refl, jones_s=js_refl,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=rz_def, z_astig_rad=rz_ast, z_astig45_rad=rz_a45,
                z_coma_rad=rz_com, z_spherical_rad=rz_sph,
                converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "prism":
            apex_deg = float(np.clip(_f(params.get("apex_deg"), 60.0), 5.0, 120.0))
            apex_rad = math.radians(apex_deg)
            mat_name = str(params.get("material") or "fused_silica")
            deflect_sign = 1.0 if _f(params.get("deflect_sign"), 1.0) >= 0 else -1.0
            tr = _f(params.get("transmission_pct"), 98.0) / 100.0
            mprops = material_dispersion_props(mat_name, ray.wavelength_nm)
            n_idx = mprops["n"]
            sin_half = n_idx * math.sin(0.5 * apex_rad)
            if sin_half >= 0.999:
                hits[-1]["status"] = "BLOCKED"
                hits[-1]["notes"].append(f"Total internal reflection inside {apex_deg:g}° {mat_name} prism (n={n_idx:.4f}).")
                continue
            delta_min = 2.0 * math.asin(sin_half) - apex_rad
            defl_deg = deflect_sign * math.degrees(delta_min)
            out_deg = normalize_angle_deg(ray.dir_deg + defl_deg)
            hits[-1]["notes"].append(
                f"Prism ({mat_name}, A={apex_deg:g}°, n={n_idx:.4f}): min-dev deflection {defl_deg:+.2f}°, ΔGDD {el_gdd:+.1f} fs²."
            )
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=q2_t, q_s=q2_s,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * tr,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * tr,
                jones_p=ray.jones_p, jones_s=ray.jones_s,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                z_spherical_rad=z_sph_in,
                converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "focusing_mirror":
            k_out = ray_d - 2.0 * float(np.dot(ray_d, n_hat)) * n_hat
            out_deg = normalize_angle_deg(vec2deg(k_out))
            refl = _f(params.get("reflectivity_pct"), 99.5) / 100.0
            f_nom = _f(best_el.get("focal_length_mm") or params.get("focal_length_mm"), 500.0)
            ft = f_nom * cos_proj
            fs = f_nom / cos_proj
            qt_out = apply_focusing_power(q2_t, ft)
            qs_out = apply_focusing_power(q2_s, fs)
            zt = -qt_out.real
            zs = -qs_out.real
            dz_astig = zs - zt
            zrt = max(abs(qt_out.imag), 1e-9)
            zrs = max(abs(qs_out.imag), 1e-9)
            zr_mean = math.sqrt(zrt * zrs)
            astig_over_zr = abs(dz_astig) / zr_mean
            # Exact circle of least confusion: solve w_t(z) == w_s(z) on [min(zt, zs), max(zt, zs)]
            if zt > 0.0 and zs > 0.0 and abs(zs - zt) > 1e-6:
                lo_z, hi_z = (zt, zs) if zt < zs else (zs, zt)
                def _diff_w(zv: float) -> float:
                    return (
                        gaussian_radius_mm(qt_out + zv, ray.wavelength_nm, ray.m2)
                        - gaussian_radius_mm(qs_out + zv, ray.wavelength_nm, ray.m2)
                    )
                f_lo = _diff_w(lo_z)
                f_hi = _diff_w(hi_z)
                if f_lo * f_hi <= 0.0:
                    a_b, b_b = lo_z, hi_z
                    fa_b = f_lo
                    for _ in range(36):
                        m_b = 0.5 * (a_b + b_b)
                        fm_b = _diff_w(m_b)
                        if fa_b * fm_b <= 0.0:
                            b_b = m_b
                        else:
                            a_b = m_b
                            fa_b = fm_b
                    z_clc = 0.5 * (a_b + b_b)
                else:
                    z_clc = 0.5 * (zt + zs)
                w_clc_um = 1000.0 * max(
                    gaussian_radius_mm(qt_out + z_clc, ray.wavelength_nm, ray.m2),
                    gaussian_radius_mm(qs_out + z_clc, ray.wavelength_nm, ray.m2),
                )
            elif zt > 0.0 and zs > 0.0:
                z_clc = 0.5 * (zt + zs)
                w_clc_um = 1000.0 * max(
                    gaussian_radius_mm(qt_out + z_clc, ray.wavelength_nm, ray.m2),
                    gaussian_radius_mm(qs_out + z_clc, ray.wavelength_nm, ray.m2),
                )
            else:
                z_clc = 0.5 * (zt + zs)
                w_clc_um = None
            severe_astig = (inc_deg > 1.0) and (abs(dz_astig) > 0.5) and (astig_over_zr > 2.0)
            hits[-1]["astig_audit"] = {
                "f_nom_mm": round(float(f_nom), 3),
                "f_t_mm": round(float(ft), 3),
                "f_s_mm": round(float(fs), 3),
                "z_waist_t_mm": round(float(zt), 3),
                "z_waist_s_mm": round(float(zs), 3),
                "delta_z_astig_mm": round(float(dz_astig), 3),
                "z_clc_mm": round(float(z_clc), 3),
                "w_clc_um": round(float(w_clc_um), 2) if w_clc_um is not None else None,
                "zr_mean_mm": round(float(zr_mean), 4),
                "astig_over_zr": round(float(astig_over_zr), 2),
                "severe": bool(severe_astig),
            }
            if inc_deg > 1.0 and abs(dz_astig) > 0.01:
                hits[-1]["notes"].append(
                    f"Coddington oblique astigmatism (theta={inc_deg:.2f}°): f_t={ft:.2f} mm, f_s={fs:.2f} mm, "
                    f"delta_z={dz_astig:+.2f} mm ({astig_over_zr:.1f}x z_R)."
                )
                if severe_astig and hits[-1]["status"] == "OK":
                    hits[-1]["status"] = "WARN"
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * refl,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * refl,
                jones_p=jp_refl, jones_s=js_refl,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=rz_def + _f(params.get("defocus_rad"), 0.0),
                z_astig_rad=rz_ast + _f(params.get("astig_rad"), 0.0),
                z_astig45_rad=rz_a45 + _f(params.get("astig45_rad"), 0.0),
                z_coma_rad=rz_com + _f(params.get("coma_rad"), 0.0),
                z_spherical_rad=rz_sph + _f(params.get("spherical_rad"), 0.0),
                converging_t=_is_real_focus_converging(qt_out),
                parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "oap":
            k_out = ray_d - 2.0 * float(np.dot(ray_d, n_hat)) * n_hat
            out_deg = normalize_angle_deg(vec2deg(k_out))
            refl = _f(params.get("reflectivity_pct"), 99.0) / 100.0
            efl = _f(params.get("efl_mm") or best_el.get("focal_length_mm"), 300.0)
            # Stigmatic off-axis parabolic focusing (f_t = f_s = EFL at design vertex)
            qt_out = apply_focusing_power(q2_t, efl)
            qs_out = apply_focusing_power(q2_s, efl)
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * refl,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * refl,
                jones_p=jp_refl, jones_s=js_refl,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=rz_def + _f(params.get("defocus_rad"), 0.0),
                z_astig_rad=rz_ast + _f(params.get("astig_rad"), 0.0),
                z_astig45_rad=rz_a45 + _f(params.get("astig45_rad"), 0.0),
                z_coma_rad=rz_com + _f(params.get("coma_rad"), 0.0),
                z_spherical_rad=rz_sph + _f(params.get("spherical_rad"), 0.0),
                converging_t=_is_real_focus_converging(qt_out),
                parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "lens":
            f_lens = _f(best_el.get("focal_length_mm") or params.get("efl_mm"), 100.0)
            if not bool(params.get("achromatic", False)):
                lam_ref = _f(params.get("design_wavelength_nm"), ray.ref_wavelength_nm or ray.wavelength_nm)
                if abs(ray.wavelength_nm - lam_ref) > 1e-3:
                    mat_name = str(params.get("material") or "fused_silica")
                    n_ref = material_dispersion_props(mat_name, lam_ref)["n"]
                    n_cur = material_dispersion_props(mat_name, ray.wavelength_nm)["n"]
                    if n_cur > 1.0001 and n_ref > 1.0001:
                        f_lens = f_lens * ((n_ref - 1.0) / (n_cur - 1.0))
            tr = _f(params.get("transmission_pct"), 99.0) / 100.0
            qt_out = apply_focusing_power(q2_t, f_lens)
            qs_out = apply_focusing_power(q2_s, f_lens)
            # Exact paraxial thin-lens chief-ray refraction for off-axis incidence: dtheta = -sign * atan(y_off / f)
            sign_pass = 1.0 if float(np.dot(ray_d, n_hat)) >= 0.0 else -1.0
            if abs(f_lens) > 1e-6 and abs(best_offset_mm) > 1e-9:
                defl_deg = math.degrees(-sign_pass * math.atan(best_offset_mm / f_lens))
                out_deg = normalize_angle_deg(ray.dir_deg + defl_deg)
            else:
                out_deg = ray.dir_deg
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=out_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * tr,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * tr,
                jones_p=ray.jones_p, jones_s=ray.jones_s,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=z_def_in + _f(params.get("defocus_rad"), 0.0),
                z_astig_rad=z_ast_in + _f(params.get("astig_rad"), 0.0),
                z_astig45_rad=z_a45_in + _f(params.get("astig45_rad"), 0.0),
                z_coma_rad=z_com_in + _f(params.get("coma_rad"), 0.0),
                z_spherical_rad=z_sph_in + _f(params.get("spherical_rad"), 0.0),
                converging_t=_is_real_focus_converging(qt_out),
                parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "waveplate":
            retarder = str(params.get("retarder") or "qwp").strip().lower()
            fast_ax = _f(params.get("fast_axis_deg"), 45.0)
            ret_waves = params.get("retardance_waves")
            ret_w_f = float(ret_waves) if (ret_waves is not None and ret_waves != "") else None
            tr = _f(params.get("transmission_pct"), 99.5) / 100.0
            reverse_pass = float(np.dot(ray_d, n_hat)) < 0.0
            jp_out, js_out = apply_waveplate_jones(
                ray.jones_p, ray.jones_s,
                retarder=retarder, fast_axis_deg=fast_ax,
                retardance_waves=ret_w_f, reverse_pass=reverse_pass,
            )
            out_pol, _, _ = jones_summary(jp_out, js_out)
            hits[-1]["notes"].append(
                f"Waveplate ({retarder.upper()}, fast axis {fast_ax:g}°, {'rev' if reverse_pass else 'fwd'} pass): "
                f"pol {pol_lbl} -> {out_pol}."
            )
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=ray.dir_deg, q_t=q2_t, q_s=q2_s,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * tr,
                pulse_fs=tau_after, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * tr,
                jones_p=jp_out, jones_s=js_out,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                z_spherical_rad=z_sph_in,
                converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
            ))

        elif etype == "pbs":
            tp = float(np.clip(_f(params.get("T_p_pct"), 98.0) / 100.0, 0.0, 1.0))
            rs = float(np.clip(_f(params.get("R_s_pct"), 99.5) / 100.0, 0.0, 1.0))
            er = max(_f(params.get("extinction_ratio"), 1000.0), 10.0)
            ts = min(1.0 / er, max(0.0, 1.0 - rs))
            rp = min(1.0 / er, max(0.0, 1.0 - tp))
            jp_n, js_n = jones_normalize(ray.jones_p, ray.jones_s)
            p_in = float(abs(jp_n) ** 2)
            s_in = float(abs(js_n) ** 2)
            t_frac = float(np.clip(tp * p_in + ts * s_in, 0.0, 1.0))
            r_frac = float(np.clip(rp * p_in + rs * s_in, 0.0, max(0.0, 1.0 - t_frac)))

            dot_rn = float(np.dot(ray_d, n_hat))
            n_eff = -n_hat if dot_rn > 0.0 else n_hat
            k_refl = ray_d - 2.0 * float(np.dot(ray_d, n_eff)) * n_eff
            refl_deg = normalize_angle_deg(vec2deg(k_refl))

            jp_t, js_t = jones_normalize(math.sqrt(max(tp, 0.0)) * jp_n, math.sqrt(max(ts, 0.0)) * js_n)
            jp_r, js_r = jones_normalize(math.sqrt(max(rp, 0.0)) * jp_n, -math.sqrt(max(rs, 0.0)) * js_n)
            dom_t = t_frac >= r_frac
            t_branch = ray.branch if dom_t else ("split" if ray.branch == "main" else ray.branch)
            r_branch = ray.branch if not dom_t else ("split" if ray.branch == "main" else ray.branch)
            minor_frac = min(t_frac, r_frac)
            major_frac = max(t_frac, r_frac, 1e-12)
            iso_db = -10.0 * math.log10(max(minor_frac / major_frac, 1e-6))
            hits[-1]["pbs_t_pct"] = round(100.0 * t_frac, 3)
            hits[-1]["pbs_r_pct"] = round(100.0 * r_frac, 3)
            hits[-1]["pbs_isolation_db"] = round(iso_db, 2)
            hits[-1]["notes"].append(
                f"PBS ({pol_lbl} in): T={100.0 * t_frac:.2f}% (P), R={100.0 * r_frac:.2f}% (S) | port ratio {iso_db:.1f} dB."
            )

            if t_frac > 1e-5:
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=ray.dir_deg, q_t=q2_t, q_s=q2_s,
                    wavelength_nm=ray.wavelength_nm,
                    energy_mj=ray.energy_mj * t_frac,
                    pulse_fs=tau_after, m2=ray.m2, branch=t_branch,
                    label=ray.label if t_branch == "main" else f"{el_label} P-Trans",
                    opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                    cw=ray.cw, power_mw=ray.power_mw * t_frac,
                    jones_p=jp_t, jones_s=js_t,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                    z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                    z_spherical_rad=z_sph_in,
                    converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
                ))
            if r_frac > 1e-5:
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=refl_deg, q_t=q2_t, q_s=q2_s,
                    wavelength_nm=ray.wavelength_nm,
                    energy_mj=ray.energy_mj * r_frac,
                    pulse_fs=tau_here, m2=ray.m2, branch=r_branch,
                    label=ray.label if r_branch == "main" else f"{el_label} S-Refl",
                    opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_here, tod_fs3=tod_here, b_integral_rad=b_here,
                    cw=ray.cw, power_mw=ray.power_mw * r_frac,
                    jones_p=jp_r, jones_s=js_r,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=rz_def, z_astig_rad=rz_ast, z_astig45_rad=rz_a45,
                    z_coma_rad=rz_com, z_spherical_rad=rz_sph,
                    converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
                ))

        elif etype == "beamsplitter":
            coating = str(params.get("coating") or "fixed").strip().lower()
            jp_n, js_n = jones_normalize(ray.jones_p, ray.jones_s)
            if coating in ("fresnel", "uncoated", "brewster"):
                mat_name = str(params.get("material") or "fused_silica")
                n_mat = material_dispersion_props(mat_name, ray.wavelength_nm)["n"]
                rs_a, rp_a, ts_a, tp_a = fresnel_amplitudes(inc_deg, n_mat)
                rs_f, rp_f = rs_a * rs_a, rp_a * rp_a
                p_in = float(abs(jp_n) ** 2)
                s_in = float(abs(js_n) ** 2)
                r_frac = float(np.clip(rp_f * p_in + rs_f * s_in, 0.0, 1.0))
                t_frac = max(0.0, 1.0 - r_frac)
                r_pct = 100.0 * r_frac
                t_pct = 100.0 * t_frac
                # Signed Fresnel reflection amplitudes preserve exact r_p phase reversal above Brewster's angle
                jp_t, js_t = jones_normalize(tp_a * jp_n, ts_a * js_n)
                jp_r, js_r = jones_normalize(rp_a * jp_n, rs_a * js_n)
                hits[-1]["notes"].append(
                    f"Fresnel interface ({mat_name}, n={n_mat:.4f}, theta={inc_deg:.1f}°): "
                    f"R_s={100.0 * rs_f:.2f}%, R_p={100.0 * rp_f:.2f}% -> R={r_pct:.2f}%."
                )
            else:
                r_pct = _f(params.get("R_pct"), 50.0)
                t_pct = _f(params.get("T_pct"), max(0.0, 100.0 - r_pct))
                jp_t, js_t = jp_n, js_n
                jp_r, js_r = jp_refl, js_refl
            primary_port = str(params.get("primary_port", "T" if t_pct >= r_pct else "R")).upper()

            # Effective normal opposing incoming ray so BS works cleanly on both forward & return passes
            dot_rn = float(np.dot(ray_d, n_hat))
            n_eff = -n_hat if dot_rn > 0.0 else n_hat
            k_refl = ray_d - 2.0 * float(np.dot(ray_d, n_eff)) * n_eff
            refl_deg = normalize_angle_deg(vec2deg(k_refl))

            if dot_rn > 0.0 and params.get("return_reflect_main"):
                primary_port = "R"

            t_branch = ray.branch if primary_port == "T" else ("split" if ray.branch == "main" else ray.branch)
            r_branch = ray.branch if primary_port == "R" else ("split" if ray.branch == "main" else ray.branch)

            if t_pct > 0.01:
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=ray.dir_deg, q_t=q2_t, q_s=q2_s,
                    wavelength_nm=ray.wavelength_nm,
                    energy_mj=ray.energy_mj * (t_pct / 100.0),
                    pulse_fs=tau_after, m2=ray.m2, branch=t_branch,
                    label=ray.label if t_branch == "main" else f"{el_label} Transmitted",
                    opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                    cw=ray.cw, power_mw=ray.power_mw * (t_pct / 100.0),
                    jones_p=jp_t, jones_s=js_t,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                    z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                    z_spherical_rad=z_sph_in,
                    converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
                ))
            if r_pct > 0.01:
                queue.append(BeamRay(
                    x=hx, y=hy, dir_deg=refl_deg, q_t=q2_t, q_s=q2_s,
                    wavelength_nm=ray.wavelength_nm,
                    energy_mj=ray.energy_mj * (r_pct / 100.0),
                    pulse_fs=tau_here, m2=ray.m2, branch=r_branch,
                    label=ray.label if r_branch == "main" else f"{el_label} Split",
                    opl_mm=new_opl, depth=ray.depth + 1,
                    last_element_id=el_id, source_label=el_label,
                    tau0_fs=tau0_eff, gdd_fs2=gdd_here, tod_fs3=tod_here, b_integral_rad=b_here,
                    cw=ray.cw, power_mw=ray.power_mw * (r_pct / 100.0),
                    jones_p=jp_r, jones_s=js_r,
                    ref_wavelength_nm=ray.ref_wavelength_nm,
                    z_defocus_rad=rz_def, z_astig_rad=rz_ast, z_astig45_rad=rz_a45,
                    z_coma_rad=rz_com, z_spherical_rad=rz_sph,
                    converging_t=conv_after_seg,
                    parent_hit_idx=cur_hit_idx,
                ))

        elif etype in ("filter", "etalon", "aperture"):
            tr = _f(params.get("transmission_pct"), 95.0 if etype in ("filter", "etalon") else 100.0) / 100.0
            out_pulse_fs = tau_after
            out_tau0_fs = tau0_eff
            # Narrowband spectral bandpass / etalon filtering of broadband ultrafast pulses
            if filter_audit is not None:
                fwhm_eff = max(float(filter_audit["fwhm_eff_nm"]), 1e-4)
                tr *= float(filter_audit["trans_factor"])
                if not ray.cw:
                    bw_pulse_nm = (0.4413 * (ray.wavelength_nm ** 2)) / (299.792458 * max(tau0_eff, 0.1))
                    if fwhm_eff < bw_pulse_nm:
                        tr *= fwhm_eff / bw_pulse_nm
                        out_tau0_fs = (0.4413 * (ray.wavelength_nm ** 2)) / (299.792458 * fwhm_eff)
                        out_pulse_fs = stretched_pulse_fs(out_tau0_fs, gdd_after)
            qt_out, qs_out = q2_t, q2_s
            # Smooth C^inf Gaussian aperture clipping transmission; hard mode-radius clip when 2w > CA
            if etype == "aperture":
                tr *= 1.0 - math.exp(-2.0 * ((0.5 * ca_mm / max(w2_t, 1e-6)) ** 2))
                if (2.0 * w2_t) > ca_mm:
                    w_clipped = 0.5 * ca_mm
                    lam_eff_mm = ray.m2 * ray.wavelength_nm * 1e-6
                    inv_r = (1.0 / q2_t).real
                    inv_im = -lam_eff_mm / (math.pi * max(w_clipped ** 2, 1e-8))
                    qt_out = 1.0 / complex(inv_r, inv_im)
                    qs_out = qt_out
            queue.append(BeamRay(
                x=hx, y=hy, dir_deg=ray.dir_deg, q_t=qt_out, q_s=qs_out,
                wavelength_nm=ray.wavelength_nm, energy_mj=ray.energy_mj * tr,
                pulse_fs=out_pulse_fs, m2=ray.m2, branch=ray.branch,
                label=ray.label, opl_mm=new_opl, depth=ray.depth + 1,
                last_element_id=el_id, source_label=el_label,
                tau0_fs=out_tau0_fs, gdd_fs2=gdd_after, tod_fs3=tod_after, b_integral_rad=b_after,
                cw=ray.cw, power_mw=ray.power_mw * tr,
                jones_p=ray.jones_p, jones_s=ray.jones_s,
                ref_wavelength_nm=ray.ref_wavelength_nm,
                z_defocus_rad=z_def_in, z_astig_rad=z_ast_in,
                z_astig45_rad=z_a45_in, z_coma_rad=z_com_in,
                z_spherical_rad=z_sph_in,
                converging_t=_is_real_focus_converging(qt_out) if (etype == "aperture" and (2.0 * w2_t) > ca_mm) else conv_after_seg,
                parent_hit_idx=cur_hit_idx,
            ))

    # --- Build 240-Point Continuous Axial Profile w(z) & Fluence(z) Along Main Beam ---
    profile: List[Dict[str, Any]] = []
    total_main_opl = sum(sl for _, sl, _ in main_seg_records)
    if include_profile and total_main_opl > 1e-6 and main_seg_records:
        n_total_samples = 240
        z_cursor = 0.0
        for s_ray, s_len, s_target in main_seg_records:
            if s_len <= 1e-6:
                continue
            n_seg = max(int(round(n_total_samples * (s_len / total_main_opl))), 6)
            ds_arr = np.linspace(0.0, s_len, n_seg, endpoint=True)
            e_j = max(s_ray.energy_mj, 0.0) * 1e-3
            for idx_pt, ds in enumerate(ds_arr):
                if idx_pt == 0 and profile:
                    continue
                qt_z = s_ray.q_t + float(ds)
                qs_z = s_ray.q_s + float(ds)
                wt_z = gaussian_radius_mm(qt_z, s_ray.wavelength_nm, s_ray.m2)
                ws_z = gaussian_radius_mm(qs_z, s_ray.wavelength_nm, s_ray.m2)
                fl_z = 0.0 if s_ray.cw else (2.0 * e_j) / (math.pi * max(wt_z * 0.1, 1e-8) * max(ws_z * 0.1, 1e-8))
                irrad_z = (2.0 * max(s_ray.power_mw, 0.0) * 1e-3) / (math.pi * max(wt_z * 0.1, 1e-8) * max(ws_z * 0.1, 1e-8)) if s_ray.cw else 0.0
                lbl_here = s_target if idx_pt == len(ds_arr) - 1 else s_ray.source_label
                profile.append({
                    "z_mm": round(z_cursor + float(ds), 3),
                    "w_mm": round(wt_z, 6),
                    "fluence_j_cm2": float(fl_z),
                    "irradiance_w_cm2": float(irrad_z),
                    "cw": bool(s_ray.cw),
                    "element_label": lbl_here,
                })
            z_cursor += s_len

    # --- Build Bill of Materials (BOM) & Safety Table ---
    # Index worst hit per element_id (highest severity always wins; main branch only breaks ties)
    status_rank = {"OK": 0, "WARN": 1, "DANGER": 2, "BLOCKED": 3}
    hits_by_el: Dict[str, Dict[str, Any]] = {}
    for h in hits:
        eid = h["element_id"]
        prev = hits_by_el.get(eid)
        if prev is None or (
            status_rank.get(h["status"], 0) > status_rank.get(prev["status"], 0)
            or (
                status_rank.get(h["status"], 0) == status_rank.get(prev["status"], 0)
                and h["branch"] == "main"
                and prev["branch"] != "main"
            )
        ):
            hits_by_el[eid] = h

    bom: List[Dict[str, Any]] = []
    for el in elements:
        etype = str(el.get("type", ""))
        eid = str(el.get("id", ""))
        el_lbl = str(el.get("label", eid))
        ex = _f(el.get("x"), 0.0)
        ey = _f(el.get("y"), 0.0)
        eang = _f(el.get("angle_deg"), 0.0)
        edia = _f(el.get("diameter_mm") or (el.get("params") or {}).get("width_mm"), 25.4)
        eca = _f(el.get("clear_aperture_mm"), 0.9 * edia)
        efl = el.get("focal_length_mm")
        if efl is None and etype == "oap":
            efl = (el.get("params") or {}).get("efl_mm")

        h_rec = hits_by_el.get(eid)
        b_irrad = 0.0
        b_cw = False
        if etype == "laser_source":
            sp = el.get("params") or {}
            w0_src = max(_f(sp.get("w0_mm"), 3.0), 1e-4)
            is_cw_el = is_cw_source(sp)
            if is_cw_el:
                pw_w = max(_f(sp.get("power_mw"), 1.0), 0.0) * 1e-3
                b_fl = 0.0
                b_irrad = (2.0 * pw_w) / (math.pi * max(w0_src * 0.1, 1e-7) ** 2)
                b_cw = True
            else:
                e_src_j = max(_f(sp.get("energy_mj"), 1.0), 1e-12) * 1e-3
                b_fl = float((2.0 * e_src_j) / (math.pi * max(w0_src * 0.1, 1e-7) ** 2))
            b_dia = round(2.0 * w0_src, 4)
            b_lidt_pct = 0.0
            b_stat = "OK"
        elif h_rec is not None:
            b_dia = h_rec["beam_dia_mm"]
            b_fl = h_rec["peak_fluence_j_cm2"]
            b_irrad = float(h_rec.get("peak_irradiance_w_cm2", 0.0))
            b_cw = bool(h_rec.get("cw", False))
            b_lidt_pct = h_rec["lidt_pct"]
            b_stat = h_rec["status"]
        else:
            b_dia = 0.0
            b_fl = 0.0
            b_lidt_pct = 0.0
            b_stat = "PASSIVE" if etype == "chamber" else "UNHIT"

        bom.append({
            "id": eid,
            "label": el_lbl,
            "type": etype,
            "x_mm": round(ex, 2),
            "y_mm": round(ey, 2),
            "hole_idx": nearest_m6_hole_index(ex, ey, grid_mm),
            "angle_deg": round(normalize_angle_deg(eang), 2),
            "diameter_mm": round(edia, 2),
            "ca_mm": round(eca, 4 if eca < 1.0 else 2),
            "focal_length_mm": round(_f(efl, 0.0), 2) if efl is not None else None,
            "beam_dia_mm": b_dia,
            "fluence_j_cm2": b_fl,
            "irradiance_w_cm2": b_irrad,
            "cw": b_cw,
            "lidt_pct": b_lidt_pct,
            "status": b_stat,
            "part_hint": str((el.get("params") or {}).get("part_hint") or PART_HINTS.get(etype, "Optical Component")),
        })

    # --- Summary Aggregate Metrics ---
    non_ref_segs = [s for s in segments if s["branch"] in ("main", "split")]
    eval_segs = non_ref_segs if non_ref_segs else segments
    if eval_segs:
        min_waist_um = min(s["waist_w_mm"] for s in eval_segs) * 1000.0
        max_int = max(s["peak_intensity_w_cm2"] for s in eval_segs)
        max_a0 = max(s["a0"] for s in eval_segs)
    else:
        min_waist_um = 0.0
        max_int = 0.0
        max_a0 = 0.0

    warn_cnt = sum(1 for h in hits if h["status"] == "WARN")
    danger_cnt = sum(1 for h in hits if h["status"] == "DANGER")
    blocked_cnt = sum(1 for h in hits if h["status"] == "BLOCKED")

    if include_mech:
        mech_audit = audit_mechanical_and_efl(scene, segments)
        ghost_hazards = audit_ghost_reflections(
            elements, ghost_candidates, width_mm, height_mm,
            hotspot_factor=hotspot_factor, lidt_scale=lidt_scale,
        )
        mech_audit["ghost_hazards"] = ghost_hazards
        mech_audit["alignment_dof"] = audit_alignment_dof(elements, hits, segments)
    else:
        mech_audit = {"mount_collisions": [], "beam_clearances": [], "nonstandard_efl": [], "ghost_hazards": [], "alignment_dof": []}
    mount_coll_cnt = sum(1 for c in mech_audit["mount_collisions"] if c["severity"] == "COLLISION")
    tight_mount_cnt = sum(1 for c in mech_audit["mount_collisions"] if c["severity"] == "TIGHT")
    beam_clr_cnt = len(mech_audit["beam_clearances"])
    nonstd_efl_cnt = len(mech_audit["nonstandard_efl"])
    ghost_cnt = len(mech_audit["ghost_hazards"])
    align_dof_issue_cnt = sum(1 for r in mech_audit["alignment_dof"] if r.get("status") != "OK")
    cam_under_cnt = sum(1 for h in hits if (h.get("sampling_audit") or {}).get("undersampled"))

    main_segs = [s for s in segments if s["branch"] == "main"]
    last_main = main_segs[-1] if main_segs else (eval_segs[-1] if eval_segs else None)
    src_el = next((e for e in elements if e.get("type") == "laser_source"), None)
    src_p = (src_el.get("params") or {}) if src_el else {}
    is_cw_src = is_cw_source(src_p) if src_el else False
    tl_pulse_fs = _f(src_p.get("pulse_fs"), 1.0e9 if is_cw_src else 50.0) if src_el else 0.0
    src_init_gdd = _f(src_p.get("initial_gdd_fs2"), 0.0) if src_el else 0.0
    init_pulse_fs = tl_pulse_fs if is_cw_src else stretched_pulse_fs(tl_pulse_fs, src_init_gdd)
    total_gdd_fs2 = float(last_main.get("gdd_fs2", 0.0)) if last_main else 0.0
    total_tod_fs3 = float(last_main.get("tod_fs3", 0.0)) if last_main else 0.0
    output_pulse_fs = float(last_main.get("pulse_fs", init_pulse_fs)) if last_main else init_pulse_fs
    max_b_rad = max((float(s.get("b_integral_rad", 0.0)) for s in eval_segs), default=0.0)
    if hits:
        max_b_rad = max(max_b_rad, max(float(h.get("b_integral_rad", 0.0)) for h in hits))

    summary = {
        "total_opl_mm": round(total_main_opl, 3),
        "min_waist_um": round(float(min_waist_um), 4),
        "max_intensity_w_cm2": float(max_int),
        "max_a0": round(float(max_a0), 5),
        "cw": bool(is_cw_src),
        "total_gdd_fs2": round(total_gdd_fs2, 2),
        "total_tod_fs3": round(total_tod_fs3, 2),
        "initial_pulse_fs": round(init_pulse_fs, 3),
        "transform_limited_pulse_fs": round(tl_pulse_fs, 3),
        "output_pulse_fs": round(output_pulse_fs, 3),
        "max_b_integral_rad": round(max_b_rad, 4),
        "warnings_count": int(warn_cnt),
        "dangers_count": int(danger_cnt),
        "blocked_count": int(blocked_cnt),
        "mount_collision_count": int(mount_coll_cnt),
        "tight_mount_count": int(tight_mount_cnt),
        "beam_clearance_count": int(beam_clr_cnt),
        "nonstandard_efl_count": int(nonstd_efl_cnt),
        "ghost_hazard_count": int(ghost_cnt),
        "alignment_dof_issue_count": int(align_dof_issue_cnt),
        "camera_undersampled_count": int(cam_under_cnt),
        "hotspot_factor": round(hotspot_factor, 2),
        "lidt_mode": lidt_mode,
        "output_pol_label": str(last_main.get("pol_label", "P")) if last_main else "P",
    }

    return {
        "segments": segments,
        "hits": hits,
        "profile": profile,
        "summary": summary,
        "bom": bom,
        "mechanical_audit": mech_audit,
    }


# ==============================================================================
# Real-Time (<0.05 s) 2D-FFT Focal-Plane PSF & Strehl Ratio Preview Renderer
# ==============================================================================
_ZERNIKE_KEYS: Tuple[str, ...] = (
    "defocus_rad",
    "astig_rad",
    "astig45_rad",
    "coma_rad",
    "spherical_rad",
)
_ZERNIKE_DEFAULTS: Dict[str, float] = {
    "defocus_rad": 0.0,
    "astig_rad": 0.0,
    "astig45_rad": 0.0,
    "coma_rad": 0.0,
    "spherical_rad": 0.0,
}


def _resolve_focus_zernikes(
    hit_info: Optional[Dict[str, Any]],
    element: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Resolve (element_zernike, upstream_zernike, net_zernike) consistently across
    focal PSF rendering, tolerance Strehl audits, and closed-loop DM optimization.
    """
    el = element or {}
    params = dict(el.get("params") or {})
    hit = hit_info if isinstance(hit_info, dict) else {}
    up_raw = hit.get("upstream_zernike") if isinstance(hit.get("upstream_zernike"), dict) else {}

    el_z: Dict[str, float] = {}
    up_z: Dict[str, float] = {}
    net_z: Dict[str, float] = {}
    for key in _ZERNIKE_KEYS:
        dflt = _ZERNIKE_DEFAULTS[key]
        raw_v = hit.get(key) if hit.get(key) is not None else params.get(key)
        ev = _f(raw_v, dflt)
        uv = _f(up_raw.get(key), 0.0)
        el_z[key] = round(float(ev), 5)
        up_z[key] = round(float(uv), 5)
        net_z[key] = round(float(ev + uv), 5)
    return el_z, up_z, net_z


def render_focal_psf_preview(
    hit_info: Optional[Dict[str, Any]] = None,
    element: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute genuine 128x128 2D-FFT focal-plane diffraction PSFs for a focusing
    optic (lens, focusing_mirror, or oap): side-by-side comparison of the
    diffraction-limited Airy PSF (left) and the Zernike-aberrated focal PSF
    (right) on a strictly fixed upstream pupil amplitude |A_pupil(k_perp)|,
    combining propagated upstream DM/optic wavefronts with the element's own
    Zernike weights.
    """
    el = element or {}
    params = dict(el.get("params") or {})
    hit = hit_info if isinstance(hit_info, dict) else {}

    # Combine element aberrations + upstream propagated DM/optic wavefront (strictly fixed pupil!)
    el_z, up_z, net_z = _resolve_focus_zernikes(hit, el)
    c_def = net_z["defocus_rad"]
    c_ast = net_z["astig_rad"]
    c_a45 = net_z["astig45_rad"]
    c_com = net_z["coma_rad"]
    c_sph = net_z["spherical_rad"]

    wl_nm = _f(hit.get("wavelength_nm") or params.get("wavelength_nm"), 800.0)
    f_mm = abs(_f(el.get("focal_length_mm") or params.get("efl_mm"), 200.0))
    d_eff_mm = _f(hit.get("beam_dia_mm") or el.get("clear_aperture_mm") or el.get("diameter_mm"), 25.0)
    d_eff_mm = max(d_eff_mm, 0.5)
    f_num = f_mm / d_eff_mm
    airy_um = 1.22 * (wl_nm * 1e-3) * f_num  # 1.22 * lambda(um) * f/#

    N = 128
    R_pup = 24.0  # 128 / 48 = 2.67 px per (lambda*f/D)
    coords = (np.arange(N, dtype=np.float64) - N * 0.5) / R_pup
    X, Y = np.meshgrid(coords, coords)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    mask = R <= 1.0
    mask_f = mask.astype(np.float64)
    r_c = np.minimum(R, 1.0)

    # Standard Zernike polynomials on unit circular pupil
    Z_def = (2.0 * r_c ** 2 - 1.0) * mask_f
    Z_ast = (r_c ** 2 * np.cos(2.0 * TH)) * mask_f
    Z_a45 = (r_c ** 2 * np.sin(2.0 * TH)) * mask_f
    Z_com = ((3.0 * r_c ** 3 - 2.0 * r_c) * np.cos(TH)) * mask_f
    Z_sph = (6.0 * r_c ** 4 - 6.0 * r_c ** 2 + 1.0) * mask_f

    # Strictly fixed Gaussian-apodized circular pupil amplitude |A_pupil(k_perp)|
    A_pup = np.exp(-0.35 * (r_c ** 2)) * mask_f
    Phi = c_def * Z_def + c_ast * Z_ast + c_a45 * Z_a45 + c_com * Z_com + c_sph * Z_sph

    # Amplitude-weighted RMS wavefront error (piston removed)
    w_amp = A_pup ** 2
    w_sum = max(float(np.sum(w_amp)), 1e-30)
    phi_mean = float(np.sum(w_amp * Phi)) / w_sum
    wfe_rad = math.sqrt(max(float(np.sum(w_amp * ((Phi - phi_mean) ** 2))) / w_sum, 0.0))
    wfe_waves = wfe_rad / (2.0 * math.pi)

    E_ideal = A_pup.astype(np.complex128)
    E_aberr = A_pup * np.exp(1j * Phi)
    pupil_energy_ratio = float(np.sum(np.abs(E_aberr) ** 2)) / max(float(np.sum(np.abs(E_ideal) ** 2)), 1e-30)
    field_stack = np.stack([E_ideal, E_aberr], axis=0)
    F_stack = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(field_stack, axes=(-2, -1)), axes=(-2, -1)),
        axes=(-2, -1),
    )
    I_stack = np.abs(F_stack) ** 2
    I_ideal = I_stack[0]
    I_aberr = I_stack[1]

    peak_ideal = max(float(np.max(I_ideal)), 1e-30)
    peak_aberr = float(np.max(I_aberr))
    strehl = float(np.clip(peak_aberr / peak_ideal, 0.0, 1.0))

    # Encircled energy radii (EE50, EE80) around peak of aberrated PSF in um
    py, px = np.unravel_index(int(np.argmax(I_aberr)), I_aberr.shape)
    yy, xx = np.indices(I_aberr.shape)
    dr_px = np.hypot(xx - px, yy - py)
    px_scale_um = ((wl_nm * 1e-3) * f_num) * (2.0 * R_pup / N)
    order = np.argsort(dr_px.ravel())
    I_sorted = I_aberr.ravel()[order]
    r_sorted = dr_px.ravel()[order] * px_scale_um
    cdf = np.cumsum(I_sorted) / max(float(np.sum(I_sorted)), 1e-30)
    ee50_um = float(r_sorted[int(np.searchsorted(cdf, 0.50))])
    ee80_um = float(r_sorted[int(np.searchsorted(cdf, 0.80))])

    # Render side-by-side 2-panel composite PNG (Ideal Airy | Aberrated Focal PSF)
    half_crop = 32  # 64x64 crop -> upsampled 3x = 192x192 per tile
    c0 = N // 2
    scale_up = 3
    tile_px = 2 * half_crop * scale_up  # 192 px
    gap = 8
    pad = 8
    canvas_w = 2 * pad + 2 * tile_px + gap
    canvas_h = 2 * pad + tile_px
    canvas = np.full((canvas_h, canvas_w, 3), fill_value=17, dtype=np.uint8)
    canvas[:, :, 0] = 17
    canvas[:, :, 1] = 21
    canvas[:, :, 2] = 27

    panels = [
        ("AIRY", I_ideal / peak_ideal, (58, 70, 88), (180, 220, 255)),
        ("PSF",  I_aberr / peak_ideal, (41, 204, 138), (255, 220, 175)),
    ]
    for idx, (tag_str, I_norm, border_rgb, tag_rgb) in enumerate(panels):
        x0 = pad + idx * (tile_px + gap)
        y0 = pad
        sub = np.power(np.clip(I_norm[c0 - half_crop:c0 + half_crop, c0 - half_crop:c0 + half_crop], 0.0, 1.0), 0.42)
        idx_lut = np.clip((sub * 255.0).astype(np.int32), 0, 255)
        rgb_tile = np.repeat(np.repeat(_INFERNO_LUT[idx_lut], scale_up, axis=0), scale_up, axis=1)
        canvas[y0:y0 + tile_px, x0:x0 + tile_px] = rgb_tile

        b_col = np.array(border_rgb, dtype=np.uint8)
        bw = 2 if idx == 1 else 1
        canvas[y0:y0 + bw, x0:x0 + tile_px] = b_col
        canvas[y0 + tile_px - bw:y0 + tile_px, x0:x0 + tile_px] = b_col
        canvas[y0:y0 + tile_px, x0:x0 + bw] = b_col
        canvas[y0:y0 + tile_px, x0 + tile_px - bw:x0 + tile_px] = b_col
        _stamp_tag(canvas, y0 + 6, x0 + 6, tag_str, tag_rgb, scale=2)

    png_bytes = _encode_rgb_png_bytes(canvas)
    return {
        "png_base64": base64.b64encode(png_bytes).decode("ascii"),
        "metrics": {
            "strehl": round(strehl, 4),
            "wfe_rms_waves": round(wfe_waves, 4),
            "wfe_rms_nm": round(wfe_waves * wl_nm, 2),
            "airy_radius_um": round(airy_um, 2),
            "ee50_radius_um": round(ee50_um, 2),
            "ee80_radius_um": round(ee80_um, 2),
            "f_number": round(f_num, 2),
            "wavelength_nm": round(wl_nm, 1),
            "focal_length_mm": round(f_mm, 2),
            "pupil_dia_mm": round(d_eff_mm, 2),
            "pupil_energy_ratio": round(pupil_energy_ratio, 6),
            "element_zernike": el_z,
            "upstream_zernike": up_z,
            "net_zernike": net_z,
        },
    }


# ==============================================================================
# Alignment Sensitivity Tornado & Monte Carlo Tolerance Analyzer (v1.6)
# ==============================================================================
def _pick_primary_detector(
    elements: List[Dict[str, Any]],
    hits: List[Dict[str, Any]],
    detector_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if detector_id:
        el = next((e for e in elements if str(e.get("id") or "") == str(detector_id)), None)
        if el is not None:
            return el
    det_ids = {str(e.get("id") or "") for e in elements if e.get("type") in ("camera", "target")}
    for h in reversed(hits):
        if h.get("branch") == "main" and str(h.get("element_id") or "") in det_ids:
            return next((e for e in elements if str(e.get("id") or "") == str(h["element_id"])), None)
    for h in reversed(hits):
        if str(h.get("element_id") or "") in det_ids:
            return next((e for e in elements if str(e.get("id") or "") == str(h["element_id"])), None)
    for e in reversed(elements):
        if e.get("type") in ("camera", "target"):
            return e
    if hits:
        last_id = str(hits[-1].get("element_id") or "")
        return next((e for e in elements if str(e.get("id") or "") == last_id), None)
    return None


def _find_detector_hit(hits: List[Dict[str, Any]], det_id: str) -> Optional[Dict[str, Any]]:
    for h in hits:
        if str(h.get("element_id") or "") == det_id and h.get("branch") == "main":
            return h
    for h in hits:
        if str(h.get("element_id") or "") == det_id:
            return h
    return None


def _fixed_pupil_strehl(
    wl_nm: float,
    f_mm: float,
    d_eff_mm: float,
    c_def: float,
    c_ast: float,
    c_com: float,
    c_sph: float,
    c_a45: float = 0.0,
) -> float:
    """Fast 64x64 fixed-pupil k-space 2D-FFT Strehl ratio (strictly fixed |A_pupil|)."""
    N = 64
    R_pup = 16.0
    coords = (np.arange(N, dtype=np.float64) - N * 0.5) / R_pup
    X, Y = np.meshgrid(coords, coords)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)
    mask_f = (R <= 1.0).astype(np.float64)
    r_c = np.minimum(R, 1.0)
    A_pup = np.exp(-0.35 * (r_c ** 2)) * mask_f
    Phi = (
        c_def * (2.0 * r_c ** 2 - 1.0)
        + c_ast * (r_c ** 2 * np.cos(2.0 * TH))
        + c_a45 * (r_c ** 2 * np.sin(2.0 * TH))
        + c_com * ((3.0 * r_c ** 3 - 2.0 * r_c) * np.cos(TH))
        + c_sph * (6.0 * r_c ** 4 - 6.0 * r_c ** 2 + 1.0)
    ) * mask_f
    F0 = np.fft.fft2(A_pup.astype(np.complex128))
    F1 = np.fft.fft2(A_pup * np.exp(1j * Phi))
    p0 = max(float(np.max(np.abs(F0) ** 2)), 1e-30)
    p1 = float(np.max(np.abs(F1) ** 2))
    return float(np.clip(p1 / p0, 0.0, 1.0))


def run_tolerance_analysis(
    scene: Dict[str, Any],
    detector_id: Optional[str] = None,
    sigma_angle_deg: float = 0.02,
    sigma_pos_mm: float = 0.25,
    delta_angle_deg: float = 0.05,
    delta_pos_mm: float = 0.50,
    n_trials: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Deterministic per-element alignment sensitivity tornado + Monte Carlo
    simultaneous angular/positional perturbation tolerance audit.

    Computes exact ray/ABCD beam wander on the target detector, clear-aperture
    margin degradation, fixed-pupil k-space Strehl sensitivity for focusing
    optics, and Monte Carlo hit/safety pass rates.
    """
    sigma_ang = float(np.clip(_f(sigma_angle_deg, 0.02), 1e-4, 5.0))
    sigma_pos = float(np.clip(_f(sigma_pos_mm, 0.25), 0.0, 25.0))
    d_ang = float(np.clip(_f(delta_angle_deg, 0.05), 1e-3, 5.0))
    d_pos = float(np.clip(_f(delta_pos_mm, 0.50), 0.01, 25.0))
    trials = int(np.clip(int(_f(n_trials, 100)), 10, 500))
    seed_val = int(_f(seed, 42))
    if seed_val < 0:
        raise ValueError("seed must be a non-negative integer.")
    rng = np.random.default_rng(seed_val)

    base_scene = copy.deepcopy(scene)
    elements: List[Dict[str, Any]] = list(base_scene.get("elements") or [])
    base_trace = trace_scene(base_scene, include_profile=False, include_mech=False)
    base_hits = base_trace.get("hits") or []
    base_sum = base_trace.get("summary") or {}

    det = _pick_primary_detector(elements, base_hits, detector_id=detector_id)
    if det is None:
        return {"error": "No detector or optical element found in scene for tolerance analysis."}

    det_id = str(det.get("id") or "")
    det_label = str(det.get("label") or det_id)
    det_ca_floor = 0.005 if str(det.get("type") or "") == "aperture" else 0.5
    det_ca = max(_f(det.get("clear_aperture_mm"), _f(det.get("diameter_mm"), 24.0)), det_ca_floor)
    det_ang_rad = math.radians(_f(det.get("angle_deg"), 180.0))
    det_tx, det_ty = -math.sin(det_ang_rad), math.cos(det_ang_rad)

    base_det_hit = _find_detector_hit(base_hits, det_id)
    x0 = _f(base_det_hit.get("x"), _f(det.get("x"), 0.0)) if base_det_hit else _f(det.get("x"), 0.0)
    y0 = _f(base_det_hit.get("y"), _f(det.get("y"), 0.0)) if base_det_hit else _f(det.get("y"), 0.0)
    dia0 = _f(base_det_hit.get("beam_dia_mm"), 0.0) if base_det_hit else 0.0
    ca_fill0 = _f(base_det_hit.get("ca_fill_pct"), 0.0) if base_det_hit else 0.0

    adj_indices: List[int] = [
        idx for idx, el in enumerate(elements)
        if str(el.get("type") or "") not in ("chamber", "camera", "target")
        and str(el.get("id") or "") != det_id
    ]

    d_mrad = d_ang * (math.pi / 180.0) * 1000.0
    tornado: List[Dict[str, Any]] = []

    for idx in adj_indices:
        el = elements[idx]
        eid = str(el.get("id") or "")
        etype = str(el.get("type") or "")
        elbl = str(el.get("label") or eid)
        el_params = el.get("params") or {}

        # 1. Angular sensitivity (+/- d_ang)
        ang_wanders: List[float] = []
        ang_dia_deltas: List[float] = []
        ang_missed = False
        delta_blueshift_nm = 0.0

        base_el_hit = _find_detector_hit(base_hits, eid)
        base_bs = float((base_el_hit.get("filter_audit") or {}).get("blueshift_nm", 0.0)) if base_el_hit else 0.0

        for sgn in (+1.0, -1.0):
            sc_p = copy.deepcopy(base_scene)
            sc_p["elements"][idx]["angle_deg"] = normalize_angle_deg(_f(el.get("angle_deg"), 0.0) + sgn * d_ang)
            tr_p = trace_scene(sc_p, include_profile=False, include_mech=False)
            dh = _find_detector_hit(tr_p.get("hits") or [], det_id)
            if dh is None or dh.get("status") == "BLOCKED":
                ang_missed = True
                ang_wanders.append(det_ca)
            else:
                dr = math.hypot(_f(dh.get("x"), x0) - x0, _f(dh.get("y"), y0) - y0)
                ang_wanders.append(dr)
                ang_dia_deltas.append(abs(_f(dh.get("beam_dia_mm"), dia0) - dia0))
            if etype in ("filter", "etalon"):
                eh = _find_detector_hit(tr_p.get("hits") or [], eid)
                if eh and isinstance(eh.get("filter_audit"), dict):
                    delta_blueshift_nm = max(delta_blueshift_nm, abs(float(eh["filter_audit"].get("blueshift_nm", 0.0)) - base_bs))

        tilt_wander_mm = max(ang_wanders) if ang_wanders else 0.0
        mm_per_mrad = tilt_wander_mm / max(d_mrad, 1e-6)

        # 2. Positional sensitivity (+/- d_pos in x and y)
        pos_wanders: List[float] = []
        pos_dia_deltas: List[float] = []
        pos_missed = False
        for axis in ("x", "y"):
            for sgn in (+1.0, -1.0):
                sc_p = copy.deepcopy(base_scene)
                sc_p["elements"][idx][axis] = _f(el.get(axis), 0.0) + sgn * d_pos
                tr_p = trace_scene(sc_p, include_profile=False, include_mech=False)
                dh = _find_detector_hit(tr_p.get("hits") or [], det_id)
                if dh is None or dh.get("status") == "BLOCKED":
                    pos_missed = True
                    pos_wanders.append(det_ca)
                else:
                    dr = math.hypot(_f(dh.get("x"), x0) - x0, _f(dh.get("y"), y0) - y0)
                    pos_wanders.append(dr)
                    pos_dia_deltas.append(abs(_f(dh.get("beam_dia_mm"), dia0) - dia0))

        pos_wander_mm = max(pos_wanders) if pos_wanders else 0.0
        dia_delta_mm = max(ang_dia_deltas + pos_dia_deltas, default=0.0)

        # 3. Fixed-pupil k-space Strehl sensitivity for focusing optics under tilt d_ang
        strehl_nom = None
        strehl_drop = 0.0
        if etype in FOCUS_OPTIC_TYPES and base_el_hit is not None:
            wl_nm = _f(base_el_hit.get("wavelength_nm"), 800.0)
            f_mm = abs(_f(el.get("focal_length_mm") or el_params.get("efl_mm"), 200.0))
            d_eff = max(_f(base_el_hit.get("beam_dia_mm"), 10.0), 0.5)
            f_num = max(f_mm / d_eff, 0.5)
            up_z = base_el_hit.get("upstream_zernike") if isinstance(base_el_hit.get("upstream_zernike"), dict) else {}
            c_def = _f(el_params.get("defocus_rad"), 0.0) + _f(up_z.get("defocus_rad"), 0.0)
            c_ast = _f(el_params.get("astig_rad"), 0.0) + _f(up_z.get("astig_rad"), 0.0)
            c_a45 = _f(el_params.get("astig45_rad"), 0.0) + _f(up_z.get("astig45_rad"), 0.0)
            c_com = _f(el_params.get("coma_rad"), 0.0) + _f(up_z.get("coma_rad"), 0.0)
            c_sph = _f(el_params.get("spherical_rad"), 0.0) + _f(up_z.get("spherical_rad"), 0.0)
            s0 = _fixed_pupil_strehl(wl_nm, f_mm, d_eff, c_def, c_ast, c_com, c_sph, c_a45=c_a45)
            d_rad = math.radians(d_ang)
            if etype == "oap":
                d_coma = (2.0 * math.pi / (wl_nm * 1e-6)) * (d_rad * d_eff) / (16.0 * (f_num ** 2))
                d_ast = 0.25 * d_coma
            else:
                d_ast = (2.0 * math.pi / (wl_nm * 1e-6)) * (d_eff * (d_rad ** 2)) / (16.0 * f_num)
                d_coma = 0.2 * d_ast
            s1 = _fixed_pupil_strehl(wl_nm, f_mm, d_eff, c_def, c_ast + d_ast, c_com + d_coma, c_sph, c_a45=c_a45)
            strehl_nom = round(s0, 4)
            strehl_drop = round(max(0.0, s0 - s1), 4)

        tornado.append({
            "element_id": eid,
            "label": elbl,
            "type": etype,
            "tilt_wander_mm": round(tilt_wander_mm, 4),
            "pos_wander_mm": round(pos_wander_mm, 4),
            "max_wander_mm": round(max(tilt_wander_mm, pos_wander_mm), 4),
            "mm_per_mrad": round(mm_per_mrad, 4),
            "dia_delta_mm": round(dia_delta_mm, 4),
            "strehl_nominal": strehl_nom,
            "strehl_drop": strehl_drop,
            "delta_blueshift_nm": round(delta_blueshift_nm, 4),
            "missed_on_tilt": bool(ang_missed),
            "missed_on_pos": bool(pos_missed),
        })

    tornado.sort(key=lambda r: (r["missed_on_tilt"] or r["missed_on_pos"], r["max_wander_mm"], r["strehl_drop"], r["dia_delta_mm"]), reverse=True)

    # 4. Monte Carlo simultaneous perturbation trials
    hit_ok_cnt = 0
    safe_ok_cnt = 0
    wanders_r: List[float] = []
    dias_mc: List[float] = []
    gdds_mc: List[float] = []
    bs_mc: List[float] = []
    scatter_samples: List[Dict[str, Any]] = []

    base_angles = [_f(elements[i].get("angle_deg"), 0.0) for i in adj_indices]
    base_xs = [_f(elements[i].get("x"), 0.0) for i in adj_indices]
    base_ys = [_f(elements[i].get("y"), 0.0) for i in adj_indices]

    ang_draws = rng.normal(0.0, sigma_ang, size=(trials, len(adj_indices))) if adj_indices else np.zeros((trials, 0))
    dx_draws = rng.normal(0.0, sigma_pos, size=(trials, len(adj_indices))) if adj_indices else np.zeros((trials, 0))
    dy_draws = rng.normal(0.0, sigma_pos, size=(trials, len(adj_indices))) if adj_indices else np.zeros((trials, 0))

    trial_scene = copy.deepcopy(base_scene)
    trial_elems = trial_scene["elements"]

    for t_i in range(trials):
        for k, e_idx in enumerate(adj_indices):
            trial_elems[e_idx]["angle_deg"] = normalize_angle_deg(base_angles[k] + float(ang_draws[t_i, k]))
            trial_elems[e_idx]["x"] = base_xs[k] + float(dx_draws[t_i, k])
            trial_elems[e_idx]["y"] = base_ys[k] + float(dy_draws[t_i, k])

        tr_t = trace_scene(trial_scene, include_profile=False, include_mech=False)
        t_hits = tr_t.get("hits") or []
        t_sum = tr_t.get("summary") or {}
        dh = _find_detector_hit(t_hits, det_id)

        hit_ok = dh is not None and dh.get("status") != "BLOCKED"
        non_tgt_dangers = sum(1 for h in t_hits if h.get("status") == "DANGER" and h.get("type") != "target")
        safe_ok = hit_ok and int(t_sum.get("blocked_count", 0)) == 0 and non_tgt_dangers == 0

        if hit_ok:
            hit_ok_cnt += 1
            dx_hit = _f(dh.get("x"), x0) - x0
            dy_hit = _f(dh.get("y"), y0) - y0
            dr_hit = math.hypot(dx_hit, dy_hit)
            du_hit = dx_hit * det_tx + dy_hit * det_ty
            dn_hit = -dx_hit * det_ty + dy_hit * det_tx
            wanders_r.append(dr_hit)
            dias_mc.append(_f(dh.get("beam_dia_mm"), dia0))
            if len(scatter_samples) < 250:
                scatter_samples.append({
                    "dx_mm": round(dx_hit, 4),
                    "dy_mm": round(dy_hit, 4),
                    "du_mm": round(du_hit, 4),
                    "dn_mm": round(dn_hit, 4),
                    "dr_mm": round(dr_hit, 4),
                    "safe": bool(safe_ok),
                })
        if safe_ok:
            safe_ok_cnt += 1
        gdds_mc.append(float(t_sum.get("total_gdd_fs2", 0.0)))
        bs_mc.append(float(t_sum.get("max_b_integral_rad", 0.0)))

    if wanders_r:
        w_arr = np.array(wanders_r, dtype=np.float64)
        wander_rms = float(np.sqrt(np.mean(w_arr ** 2)))
        wander_p95 = float(np.percentile(w_arr, 95))
        wander_max = float(np.max(w_arr))
    else:
        wander_rms = wander_p95 = wander_max = 0.0

    dia_arr = np.array(dias_mc, dtype=np.float64) if dias_mc else np.array([dia0], dtype=np.float64)
    gdd_arr = np.array(gdds_mc, dtype=np.float64) if gdds_mc else np.array([0.0], dtype=np.float64)
    b_arr = np.array(bs_mc, dtype=np.float64) if bs_mc else np.array([0.0], dtype=np.float64)

    return {
        "detector": {
            "id": det_id,
            "label": det_label,
            "clear_aperture_mm": round(det_ca, 4 if det_ca < 1.0 else 2),
            "nominal_x_mm": round(x0, 3),
            "nominal_y_mm": round(y0, 3),
            "nominal_beam_dia_mm": round(dia0, 4),
            "nominal_ca_fill_pct": round(ca_fill0, 2),
        },
        "params": {
            "sigma_angle_deg": sigma_ang,
            "sigma_pos_mm": sigma_pos,
            "delta_angle_deg": d_ang,
            "delta_pos_mm": d_pos,
            "n_trials": trials,
            "seed": seed_val,
        },
        "tornado": tornado,
        "monte_carlo": {
            "n_trials": trials,
            "hit_rate_pct": round(100.0 * hit_ok_cnt / trials, 2),
            "safe_rate_pct": round(100.0 * safe_ok_cnt / trials, 2),
            "wander_rms_mm": round(wander_rms, 4),
            "wander_p95_mm": round(wander_p95, 4),
            "wander_max_mm": round(wander_max, 4),
            "beam_dia_mean_mm": round(float(np.mean(dia_arr)), 4),
            "beam_dia_std_mm": round(float(np.std(dia_arr)), 4),
            "gdd_std_fs2": round(float(np.std(gdd_arr)), 2),
            "b_p95_rad": round(float(np.percentile(b_arr, 95)), 4),
            "samples": scatter_samples,
        },
        "baseline_summary": {
            "total_opl_mm": base_sum.get("total_opl_mm", 0.0),
            "min_waist_um": base_sum.get("min_waist_um", 0.0),
        },
    }


# ==============================================================================
# Raw-Data-First Measured Beam Profile Comparison Analyzer (v1.6)
# ==============================================================================
def _fit_1d_gaussian_width_mm(axis_mm: np.ndarray, raw_vals: np.ndarray, center_mm: float) -> Optional[float]:
    """Compute unweighted log-linear 1/e^2 diameter (2w) above 13.5% peak as scalar metric only."""
    v = np.asarray(raw_vals, dtype=np.float64)
    vmax = float(np.max(v)) if v.size else 0.0
    if vmax <= 1e-12:
        return None
    norm = v / vmax
    mask = norm > 0.135335  # 1/e^2 threshold
    if int(np.sum(mask)) < 4:
        return None
    r2 = (axis_mm[mask] - center_mm) ** 2
    y_log = np.log(np.maximum(norm[mask], 1e-12))
    denom = float(np.sum((r2 - np.mean(r2)) ** 2))
    if denom <= 1e-15:
        return None
    slope = float(np.sum((r2 - np.mean(r2)) * (y_log - np.mean(y_log)))) / denom
    if slope >= -1e-12:
        return None
    w_mm = math.sqrt(-2.0 / slope)
    return 2.0 * w_mm


def _pearson_r2_and_rmse(raw_slice: np.ndarray, sim_slice: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(raw_slice, dtype=np.float64)
    b = np.asarray(sim_slice, dtype=np.float64)
    if a.size < 3 or float(np.max(a)) <= 1e-12 or float(np.max(b)) <= 1e-12:
        return 0.0, 1.0
    an = a / float(np.max(a))
    bn = b / float(np.max(b))
    da = an - float(np.mean(an))
    db = bn - float(np.mean(bn))
    den = math.sqrt(float(np.sum(da * da) * np.sum(db * db)))
    r = float(np.sum(da * db)) / den if den > 1e-15 else 0.0
    r2 = max(0.0, min(1.0, r * r))
    rmse = math.sqrt(float(np.mean((an - bn) ** 2)))
    return r2, rmse


def _render_raw_2d_preview_png(img: np.ndarray, cx_px: float, cy_px: float) -> str:
    """Render an unblurred nearest-neighbor 192x192 raw pixel intensity PNG (zero smoothing/blur)."""
    h, w = img.shape
    v_min = float(np.min(img))
    v_max = float(np.max(img))
    span = max(v_max - v_min, 1e-12)
    norm = np.clip((img - v_min) / span, 0.0, 1.0)

    tile = 192
    ys = np.clip(np.floor(np.linspace(0, h - 1e-6, tile)).astype(np.int32), 0, h - 1)
    xs = np.clip(np.floor(np.linspace(0, w - 1e-6, tile)).astype(np.int32), 0, w - 1)
    sampled = norm[np.ix_(ys, xs)]
    idx_lut = np.clip((sampled * 255.0).astype(np.int32), 0, 255)
    rgb = _INFERNO_LUT[idx_lut].copy()

    cx_t = int(np.clip(round((cx_px / max(w - 1, 1)) * (tile - 1)), 0, tile - 1))
    cy_t = int(np.clip(round((cy_px / max(h - 1, 1)) * (tile - 1)), 0, tile - 1))
    tick_col = np.array([56, 166, 255], dtype=np.uint8)
    rgb[0:6, max(0, cx_t - 1):min(tile, cx_t + 2)] = tick_col
    rgb[tile - 6:tile, max(0, cx_t - 1):min(tile, cx_t + 2)] = tick_col
    rgb[max(0, cy_t - 1):min(tile, cy_t + 2), 0:6] = tick_col
    rgb[max(0, cy_t - 1):min(tile, cy_t + 2), tile - 6:tile] = tick_col

    return base64.b64encode(_encode_rgb_png_bytes(rgb)).decode("ascii")


def _enclosed_dark_regions(lit_mask: np.ndarray) -> np.ndarray:
    """
    Exact 4-connected topological interior-hole detector using O(runs) scanline BFS.
    Returns a boolean mask of dark (~lit_mask) pixels strictly enclosed by lit_mask
    (i.e. unreachable from the outer image boundary via 4-connected dark pixels).
    """
    from collections import deque

    h, w = lit_mask.shape
    ph, pw = h + 2, w + 2
    dark = np.ones((ph, pw), dtype=bool)
    dark[1:h + 1, 1:w + 1] = ~lit_mask

    row_runs: List[List[Tuple[int, int]]] = []
    for r in range(ph):
        row = dark[r]
        if not np.any(row):
            row_runs.append([])
            continue
        padded = np.empty(pw + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:pw + 1] = row
        padded[pw + 1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        row_runs.append([(int(s), int(e)) for s, e in zip(starts, ends)])

    visited: List[List[bool]] = [[False] * len(runs) for runs in row_runs]
    q: deque[Tuple[int, int]] = deque()
    if row_runs[0]:
        visited[0][0] = True
        q.append((0, 0))

    while q:
        r, idx = q.popleft()
        a0, a1 = row_runs[r][idx]
        for nr in (r - 1, r + 1):
            if 0 <= nr < ph:
                n_runs = row_runs[nr]
                n_vis = visited[nr]
                for ni, (b0, b1) in enumerate(n_runs):
                    if b0 >= a1:
                        break
                    if not n_vis[ni] and b1 > a0:
                        n_vis[ni] = True
                        q.append((nr, ni))

    enclosed = np.zeros((h, w), dtype=bool)
    for r in range(1, h + 1):
        for idx, (c0, c1) in enumerate(row_runs[r]):
            if not visited[r][idx]:
                enclosed[r - 1, max(0, c0 - 1):min(w, c1 - 1)] = True
    return enclosed


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return the largest 4-connected component of a boolean mask via O(runs) scanline BFS."""
    from collections import deque

    h, w = mask.shape
    row_runs: List[List[Tuple[int, int]]] = []
    for r in range(h):
        row = mask[r]
        if not np.any(row):
            row_runs.append([])
            continue
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:w + 1] = row
        padded[w + 1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        row_runs.append([(int(s), int(e)) for s, e in zip(starts, ends)])

    visited: List[List[bool]] = [[False] * len(runs) for runs in row_runs]
    best_nodes: List[Tuple[int, int, int]] = []
    best_area = 0

    for r in range(h):
        for idx in range(len(row_runs[r])):
            if visited[r][idx]:
                continue
            visited[r][idx] = True
            q: deque[Tuple[int, int]] = deque([(r, idx)])
            comp: List[Tuple[int, int, int]] = []
            area = 0
            while q:
                cr, ci = q.popleft()
                a0, a1 = row_runs[cr][ci]
                comp.append((cr, a0, a1))
                area += (a1 - a0)
                for nr in (cr - 1, cr + 1):
                    if 0 <= nr < h:
                        n_runs = row_runs[nr]
                        n_vis = visited[nr]
                        for ni, (b0, b1) in enumerate(n_runs):
                            if b0 >= a1:
                                break
                            if not n_vis[ni] and b1 > a0:
                                n_vis[ni] = True
                                q.append((nr, ni))
            if area > best_area:
                best_area = area
                best_nodes = comp

    out = np.zeros((h, w), dtype=bool)
    for cr, c0, c1 in best_nodes:
        out[cr, c0:c1] = True
    return out


def _analyze_annular_geometry(
    w_pos: np.ndarray,
    px_mm: float,
    cx_px: float,
    cy_px: float,
) -> Dict[str, Any]:
    """
    Exact unsmoothed annular (doughnut) beam geometry analyzer from raw 2D pixel intensities.
    Uses exact 4-connected topological hole detection so concentric, eccentric, sparse-ring,
    and flat-top annular profiles are measured accurately without smoothing or bin-0 artifacts.
    """
    h, w = w_pos.shape
    i_max = float(np.max(w_pos)) if w_pos.size else 0.0
    if i_max <= 1e-12:
        return {
            "has_central_hole": False,
            "outer_dia_mm": 0.0,
            "outer_fwhm_mm": 0.0,
            "inner_hole_dia_mm": 0.0,
            "obscuration_ratio": 0.0,
            "area_obscuration_pct": 0.0,
            "hole_dx_mm": 0.0,
            "hole_dy_mm": 0.0,
            "concentricity_offset_mm": 0.0,
            "center_extinction_pct": 0.0,
            "outer_center_px": (cx_px, cy_px),
            "radial_r_mm": [],
            "radial_raw": [],
        }

    # Robust reference intensity above median floor (immune to 1 ADU background on sparse rings)
    i_bg = float(np.median(w_pos))
    span_bg = max(i_max - i_bg, 0.0)
    nz = w_pos[w_pos > (i_bg + 0.05 * span_bg)]
    i_ref = float(np.percentile(nz, 99.0)) if nz.size >= 20 else i_max
    if i_ref <= 1e-12:
        i_ref = i_max

    # 1. Filled outer 1/e^2 envelope via exact topological hole filling
    lit_e2 = w_pos >= (0.135335 * i_ref)
    enclosed_e2 = _enclosed_dark_regions(lit_e2)
    filled_e2 = _largest_connected_component(lit_e2 | enclosed_e2) if np.any(lit_e2) else lit_e2
    f_ys, f_xs = np.nonzero(filled_e2)
    if f_xs.size >= 9:
        ox_px = float(np.mean(f_xs))
        oy_px = float(np.mean(f_ys))
    else:
        ox_px, oy_px = cx_px, cy_px

    # 2. Pure unsmoothed azimuthal bin average using floor(r) shells [k, k+1)
    #    (avoids empty bin-0 on even-sized grids where center pixels sit at r = 0.707 px)
    yy_g, xx_g = np.indices((h, w), dtype=np.float64)
    rr_px = np.hypot(xx_g - ox_px, yy_g - oy_px)
    r_max = max(2, int(min(h, w) * 0.5))
    r_int = np.floor(rr_px).astype(np.int32)
    in_b = r_int <= r_max
    counts = np.bincount(r_int[in_b], minlength=r_max + 1).astype(np.float64)
    sums = np.bincount(r_int[in_b], weights=w_pos[in_b], minlength=r_max + 1)
    i_rad = np.divide(sums, np.maximum(counts, 1.0))

    r_peak_px = int(np.argmax(i_rad))
    i_ring_peak = max(float(i_rad[r_peak_px]), 1e-12)
    thr_half = 0.5 * i_ring_peak
    thr_e2 = 0.135335 * i_ring_peak

    # 3. Exact 2D topological inner hole detection & concentricity (handles arbitrary eccentricity)
    lit_half = w_pos >= thr_half
    enclosed_half = _enclosed_dark_regions(lit_half)
    hole_union = (enclosed_e2 & filled_e2) | (enclosed_half & filled_e2)
    has_hole = False
    r_in_px = 0.0
    hx_px, hy_px = ox_px, oy_px
    hole_comp = np.zeros((h, w), dtype=bool)
    if np.any(hole_union):
        cand_comp = _largest_connected_component(hole_union)
        h_ys, h_xs = np.nonzero(cand_comp)
        if h_xs.size >= 4 and float(np.min(w_pos[cand_comp])) < thr_half:
            has_hole = True
            hole_comp = cand_comp
            hx_px = float(np.mean(h_xs))
            hy_px = float(np.mean(h_ys))
            r_in_px = math.sqrt(float(h_xs.size) / math.pi)

    inner_hole_dia_mm = 2.0 * r_in_px * px_mm
    hole_dx_mm = (hx_px - ox_px) * px_mm
    hole_dy_mm = (hy_px - oy_px) * px_mm
    conc_mm = math.hypot(hole_dx_mm, hole_dy_mm)

    # Hole-masked outer radial profile (removes eccentric hole pixels from outer-wing estimation!)
    outer_valid = in_b & (~hole_comp)
    o_counts = np.bincount(r_int[outer_valid], minlength=r_max + 1).astype(np.float64)
    o_sums = np.bincount(r_int[outer_valid], weights=w_pos[outer_valid], minlength=r_max + 1)
    i_rad_out = np.divide(o_sums, np.maximum(o_counts, 1.0))
    o_peak_px = int(np.argmax(np.where(o_counts > 0, i_rad_out, -1.0)))
    o_peak_val = max(float(i_rad_out[o_peak_px]), 1e-12)
    thr_out_half = 0.5 * o_peak_val
    thr_out_e2 = 0.135335 * o_peak_val

    def _crossing_outward(arr_r: np.ndarray, cnt_r: np.ndarray, start_r: int, thr: float) -> float:
        for ri in range(start_r, r_max):
            if cnt_r[ri] <= 0 or cnt_r[ri + 1] <= 0:
                continue
            v0, v1 = float(arr_r[ri]), float(arr_r[ri + 1])
            if v0 >= thr and v1 < thr:
                frac = (v0 - thr) / max(v0 - v1, 1e-12)
                return float(ri) + 0.5 + frac
        return float(r_max)

    r_out_e2_px = _crossing_outward(i_rad_out, o_counts, o_peak_px, thr_out_e2)
    r_out_fwhm_px = _crossing_outward(i_rad_out, o_counts, o_peak_px, thr_out_half)
    outer_dia_thr_mm = 2.0 * r_out_e2_px * px_mm
    outer_fwhm_mm = 2.0 * r_out_fwhm_px * px_mm

    # 4. Exact discriminator: centered clipped Gaussian I0*exp(-2 r^2/w^2) vs displaced ring I0*exp(-2(r-r0)^2/s^2)
    #    Centered Gaussian has ln(I) linear in r^2; any displaced ring has ln(I) strictly better fit by (r - r_peak)^2.
    outer_dia_mm = outer_dia_thr_mm
    wing_start = min(o_peak_px + 2, r_max)
    wing_rs = (np.arange(wing_start, r_max + 1, dtype=np.float64) + 0.5) * px_mm
    wing_is = i_rad_out[wing_start:r_max + 1]
    wing_cnts = o_counts[wing_start:r_max + 1]
    w_mask = (wing_cnts >= 4.0) & (wing_is > (0.08 * o_peak_val))
    if int(np.sum(w_mask)) >= 5:
        rs_m = wing_rs[w_mask]
        y_log_w = np.log(np.maximum(wing_is[w_mask], 1e-12))
        y_mean = float(np.mean(y_log_w))
        ss_tot = float(np.sum((y_log_w - y_mean) ** 2))

        # Model 1: Centered Gaussian (x1 = r^2)
        x_cen = rs_m ** 2
        xc_m = float(np.mean(x_cen))
        den_c = float(np.sum((x_cen - xc_m) ** 2))
        if den_c > 1e-15 and ss_tot > 1e-15:
            slope_c = float(np.sum((x_cen - xc_m) * (y_log_w - y_mean))) / den_c
            if slope_c < -1e-12:
                pred_c = y_mean + slope_c * (x_cen - xc_m)
                ss_res_c = float(np.sum((y_log_w - pred_c) ** 2))
                r2_cen = 1.0 - (ss_res_c / ss_tot)

                # Model 2: Displaced ring (x2 = (r - r_peak)^2)
                r_pk_mm = (float(o_peak_px) + 0.5) * px_mm
                x_disp = (rs_m - r_pk_mm) ** 2
                xd_m = float(np.mean(x_disp))
                den_d = float(np.sum((x_disp - xd_m) ** 2))
                ss_res_d = ss_tot
                if den_d > 1e-15:
                    slope_d = float(np.sum((x_disp - xd_m) * (y_log_w - y_mean))) / den_d
                    if slope_d < -1e-12:
                        pred_d = y_mean + slope_d * (x_disp - xd_m)
                        ss_res_d = float(np.sum((y_log_w - pred_d) ** 2))

                cand_outer_mm = 2.0 * math.sqrt(-2.0 / slope_c)
                cand_w_px = 0.5 * cand_outer_mm / max(px_mm, 1e-9)
                pred_r_e2_px = math.hypot(float(o_peak_px) + 0.5, cand_w_px)
                r_e2_rel_err = abs(pred_r_e2_px - r_out_e2_px) / max(r_out_e2_px, 1.0)
                # Adopt centered-Gaussian 2w ONLY when centered model strictly beats displaced-ring model
                centered_wins = (o_peak_px <= 1) or (ss_res_c < 0.75 * ss_res_d)
                if (
                    centered_wins
                    and r2_cen >= 0.96
                    and r_e2_rel_err <= 0.14
                    and cand_outer_mm > inner_hole_dia_mm * 1.05
                    and cand_outer_mm <= outer_dia_thr_mm * 1.05
                ):
                    outer_dia_mm = cand_outer_mm

    # Enforce physical invariant: outer diameter >= inner hole diameter
    if outer_dia_mm < inner_hole_dia_mm:
        outer_dia_mm = max(outer_dia_thr_mm, inner_hole_dia_mm)
    obs_ratio = min(inner_hole_dia_mm / max(outer_dia_mm, 1e-6), 1.0)

    # Exact central intensity around hole center (or beam center when solid)
    rr_ctr = np.hypot(xx_g - (hx_px if has_hole else ox_px), yy_g - (hy_px if has_hole else oy_px))
    ctr_rad = max(1.0, min(2.0, 0.25 * r_in_px) if has_hole else 1.0)
    ctr_mask = rr_ctr <= max(ctr_rad, float(np.min(rr_ctr)) + 0.5)
    i_ctr = float(np.mean(w_pos[ctr_mask])) if np.any(ctr_mask) else float(i_rad[0])
    center_ext = 100.0 * (1.0 - max(0.0, i_ctr) / max(i_ring_peak, 1e-12))

    return {
        "has_central_hole": bool(has_hole),
        "outer_dia_mm": round(outer_dia_mm, 4),
        "outer_fwhm_mm": round(outer_fwhm_mm, 4),
        "inner_hole_dia_mm": round(inner_hole_dia_mm, 4),
        "obscuration_ratio": round(obs_ratio, 4),
        "area_obscuration_pct": round(100.0 * (obs_ratio ** 2), 2),
        "hole_dx_mm": round(hole_dx_mm, 4),
        "hole_dy_mm": round(hole_dy_mm, 4),
        "concentricity_offset_mm": round(conc_mm, 4),
        "center_extinction_pct": round(float(np.clip(center_ext, 0.0, 100.0)), 2),
        "outer_center_px": (ox_px, oy_px),
        "radial_r_mm": [round((float(r_i) + 0.5) * px_mm, 5) for r_i in range(r_max + 1)],
        "radial_raw": [round(float(v), 5) for v in i_rad],
    }


def analyze_measured_beam_profile(
    image_base64: Optional[str] = None,
    csv_text: Optional[str] = None,
    pixel_um: float = 5.5,
    sim_dia_x_mm: Optional[float] = None,
    sim_dia_y_mm: Optional[float] = None,
    sample_mode: bool = False,
    sample_seed: int = 7,
    profile_mode: str = "gaussian",
    sim_hole_dia_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Raw-data-first measured camera beam profile analyzer & ABCD simulation comparator.

    Supports 8-bit PNG/JPG/BMP, 16-bit raw grayscale TIFF (full 0..65535 ADU preserved),
    and 1D/2D CSV files in both `gaussian` and `annular` (doughnut) analysis modes.
    Applies ZERO unrequested smoothing, Gaussian blur, or background subtraction.
    """
    if profile_mode is None or profile_mode == "":
        pmode = "gaussian"
    elif isinstance(profile_mode, str):
        pmode = profile_mode.strip().lower()
    else:
        raise ValueError("Field 'profile_mode' must be a string ('gaussian' or 'annular').")
    if pmode not in ("gaussian", "annular"):
        raise ValueError(f"Unsupported profile_mode '{profile_mode}'. Use 'gaussian' or 'annular'.")

    def _check_opt_num(val: Any, name: str, default: float) -> float:
        if val is None or val == "":
            return float(default)
        if isinstance(val, bool) or is_nonfinite_raw(val):
            raise ValueError(f"Field '{name}' must be a finite number.")
        try:
            fv = float(val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Field '{name}' must be a finite number.") from exc
        if not math.isfinite(fv):
            raise ValueError(f"Field '{name}' must be a finite number.")
        return fv

    px_um_raw = _check_opt_num(pixel_um, "pixel_um", 5.5)
    if px_um_raw <= 0.0:
        raise ValueError("Field 'pixel_um' must be positive.")
    px_um = float(np.clip(px_um_raw, 0.1, 500.0))
    px_mm = px_um * 1e-3
    sim_dx = max(_check_opt_num(sim_dia_x_mm, "sim_dia_x_mm", 4.0), 1e-4)
    sim_dy = max(_check_opt_num(sim_dia_y_mm, "sim_dia_y_mm", sim_dx), 1e-4)
    sim_hole_explicit = sim_hole_dia_mm is not None and sim_hole_dia_mm != ""
    sim_hole_raw = _check_opt_num(sim_hole_dia_mm, "sim_hole_dia_mm", 0.42 * min(sim_dx, sim_dy)) if pmode == "annular" else 0.0
    if sim_hole_raw < 0.0:
        raise ValueError("Field 'sim_hole_dia_mm' must be non-negative.")
    sim_hole = sim_hole_raw if pmode == "annular" else 0.0
    if pmode == "annular" and sim_hole >= 0.95 * min(sim_dx, sim_dy):
        if sim_hole_explicit:
            raise ValueError("Field 'sim_hole_dia_mm' must be smaller than 95% of simulated beam diameter.")
        sim_hole = 0.42 * min(sim_dx, sim_dy)
    seed_int = int(_check_opt_num(sample_seed, "sample_seed", 7))

    source_kind = "uploaded_image"
    bit_depth = 12
    img: Optional[np.ndarray] = None

    if sample_mode or (not image_base64 and not csv_text):
        n_px = 160
        px_mm = max((2.6 * max(sim_dx, sim_dy)) / n_px, 1e-4)
        px_um = px_mm * 1000.0
        rng = np.random.default_rng(seed_int)
        coords = (np.arange(n_px, dtype=np.float64) - 0.5 * (n_px - 1)) * px_mm
        XX, YY = np.meshgrid(coords, coords)
        wx_true = 0.5 * sim_dx * 1.045
        wy_true = 0.5 * sim_dy * 0.965
        off_x = 0.035 * sim_dx
        off_y = -0.025 * sim_dy
        if pmode == "annular":
            source_kind = "synthetic_annular_16bit_raw"
            bit_depth = 16
            clean = 52000.0 * np.exp(-2.0 * (((XX - off_x) / wx_true) ** 2 + ((YY - off_y) / wy_true) ** 2))
            hx_true = off_x + 0.028 * sim_dx
            hy_true = off_y - 0.020 * sim_dy
            r_hole_true = 0.5 * sim_hole * 1.02
            rr_hole = np.hypot(XX - hx_true, YY - hy_true)
            # Crisp physical aperture hole mask (0% core transmission, realistic 16-bit shot noise)
            clean = np.where(rr_hole >= r_hole_true, clean, 0.0)
            shot = rng.normal(0.0, np.sqrt(np.maximum(clean, 0.0)) * 3.5)
            img = np.clip(np.round(clean + shot), 0.0, 65535.0)
        else:
            source_kind = "synthetic_sample_raw"
            bit_depth = 12
            clean = 3600.0 * np.exp(-2.0 * (((XX - off_x) / wx_true) ** 2 + ((YY - off_y) / wy_true) ** 2))
            # Realistic photon shot noise (sqrt(I)) without artificial DC background offset
            shot = rng.normal(0.0, np.sqrt(np.maximum(clean, 0.0)) * 1.4)
            img = np.clip(np.round(clean + shot), 0.0, 4095.0)
    elif csv_text:
        source_kind = "uploaded_csv"
        bit_depth = 32
        rows: List[List[float]] = []
        for row in csv.reader(io.StringIO(csv_text.strip())):
            nums: List[float] = []
            non_empty = [c.strip() for c in row if c.strip()]
            if not non_empty:
                continue
            parsed_any_num = False
            saw_non_finite = False
            for c in non_empty:
                try:
                    fv = float(c)
                except ValueError:
                    nums = []
                    break
                if not math.isfinite(fv):
                    saw_non_finite = True
                    break
                parsed_any_num = True
                nums.append(fv)
            if saw_non_finite:
                raise ValueError("CSV contains non-finite (NaN or Inf) values.")
            if nums and parsed_any_num:
                if len(rows) >= 16384:
                    raise ValueError("Uploaded CSV exceeds maximum supported row count (16384).")
                rows.append(nums)
        if not rows:
            raise ValueError("CSV contains no numeric intensity rows.")
        if len(rows) >= 6 and all(len(r) == 2 for r in rows):
            if len(rows) > 8192:
                raise ValueError("Uploaded 1D CSV exceeds maximum supported length (8192 points).")
            arr1d = np.array(rows, dtype=np.float64)
            x_mm_1d = arr1d[:, 0]
            raw_x = arr1d[:, 1]
            w_pos = np.maximum(raw_x, 0.0)
            s_tot = max(float(np.sum(w_pos)), 1e-15)
            cx_mm = float(np.sum(x_mm_1d * w_pos)) / s_tot
            d4_x = 4.0 * math.sqrt(max(float(np.sum(((x_mm_1d - cx_mm) ** 2) * w_pos)) / s_tot, 0.0))
            fit_x = _fit_1d_gaussian_width_mm(x_mm_1d, raw_x, cx_mm)
            pk = max(float(np.max(raw_x)), 1e-12)
            ann_1d: Optional[Dict[str, Any]] = None
            if pmode == "annular":
                lit1 = w_pos >= (0.135335 * pk)
                li1 = np.flatnonzero(lit1)
                if li1.size >= 2:
                    ocx_1d = 0.5 * (float(x_mm_1d[li1[0]]) + float(x_mm_1d[li1[-1]]))
                    outer_thr_1d = abs(float(x_mm_1d[li1[-1]]) - float(x_mm_1d[li1[0]]))
                else:
                    ocx_1d, outer_thr_1d = cx_mm, d4_x
                lit_h1 = np.flatnonzero(w_pos >= 0.5 * pk)
                outer_fwhm_1d = abs(float(x_mm_1d[lit_h1[-1]]) - float(x_mm_1d[lit_h1[0]])) if lit_h1.size >= 2 else outer_thr_1d
                has_h1 = False
                inner_1d = 0.0
                hdx_1d = 0.0
                ctr_idx = int(np.argmin(np.abs(x_mm_1d - ocx_1d)))
                ext_1d = 100.0 * (1.0 - max(0.0, float(w_pos[ctr_idx])) / pk)
                if lit_h1.size >= 2:
                    i_lo, i_hi = int(lit_h1[0]), int(lit_h1[-1])
                    mid_slice = w_pos[i_lo:i_hi + 1]
                    dark_mid = np.flatnonzero(mid_slice < 0.5 * pk)
                    if dark_mid.size >= 1:
                        has_h1 = True
                        d0 = i_lo + int(dark_mid[0])
                        d1 = i_lo + int(dark_mid[-1])
                        x_left = 0.5 * (float(x_mm_1d[max(0, d0 - 1)]) + float(x_mm_1d[d0])) if d0 > 0 else float(x_mm_1d[d0])
                        x_right = 0.5 * (float(x_mm_1d[d1]) + float(x_mm_1d[min(x_mm_1d.size - 1, d1 + 1)])) if d1 + 1 < x_mm_1d.size else float(x_mm_1d[d1])
                        inner_1d = max(0.0, abs(x_right - x_left))
                        hdx_1d = 0.5 * (x_left + x_right) - ocx_1d
                        ext_1d = 100.0 * (1.0 - max(0.0, float(np.min(mid_slice))) / pk)
                # Hole-invariant outer Gaussian 2w fit on outer wings (|x - ocx| > 0.5*inner_1d)
                outer_1d = outer_thr_1d
                r1_abs = np.abs(x_mm_1d - ocx_1d)
                w1_mask = (r1_abs >= (0.5 * inner_1d + 1e-6)) & (w_pos > 0.08 * pk)
                if int(np.sum(w1_mask)) >= 5:
                    r1_m = r1_abs[w1_mask]
                    y1_log = np.log(np.maximum(w_pos[w1_mask], 1e-12))
                    y1_mean = float(np.mean(y1_log))
                    ss_tot1 = float(np.sum((y1_log - y1_mean) ** 2))
                    x1_cen = r1_m ** 2
                    x1_cm = float(np.mean(x1_cen))
                    den1 = float(np.sum((x1_cen - x1_cm) ** 2))
                    if den1 > 1e-15 and ss_tot1 > 1e-15:
                        slp1 = float(np.sum((x1_cen - x1_cm) * (y1_log - y1_mean))) / den1
                        if slp1 < -1e-12:
                            pred1 = y1_mean + slp1 * (x1_cen - x1_cm)
                            r2_1 = 1.0 - float(np.sum((y1_log - pred1) ** 2)) / ss_tot1
                            cand1 = 2.0 * math.sqrt(-2.0 / slp1)
                            if r2_1 >= 0.96 and cand1 > inner_1d * 1.05 and cand1 <= outer_thr_1d * 1.05:
                                outer_1d = cand1
                outer_1d = max(outer_1d, inner_1d)
                obs_1d = min(inner_1d / max(outer_1d, 1e-6), 1.0)
                if sim_hole > 0.0:
                    g1 = np.exp(-2.0 * (((x_mm_1d - ocx_1d) / (0.5 * sim_dx)) ** 2))
                    sim_u1 = np.where(np.abs(x_mm_1d - ocx_1d) >= 0.5 * sim_hole, g1, 0.0)
                    sim_x = pk * (sim_u1 / max(float(np.max(sim_u1)), 1e-12))
                else:
                    sim_x = pk * np.exp(-2.0 * (((x_mm_1d - ocx_1d) / (0.5 * sim_dx)) ** 2))
                ann_1d = {
                    "has_central_hole": bool(has_h1),
                    "outer_dia_mm": round(outer_1d, 4),
                    "outer_fwhm_mm": round(outer_fwhm_1d, 4),
                    "inner_hole_dia_mm": round(inner_1d, 4),
                    "sim_hole_dia_mm": round(sim_hole, 4),
                    "obscuration_ratio": round(obs_1d, 4),
                    "area_obscuration_pct": round(100.0 * (obs_1d ** 2), 2),
                    "hole_dx_mm": round(hdx_1d, 4),
                    "hole_dy_mm": 0.0,
                    "concentricity_offset_mm": round(abs(hdx_1d), 4),
                    "center_extinction_pct": round(float(np.clip(ext_1d, 0.0, 100.0)), 2),
                }
            else:
                sim_x = pk * np.exp(-2.0 * (((x_mm_1d - cx_mm) / (0.5 * sim_dx)) ** 2))
            r2_x, rmse_x = _pearson_r2_and_rmse(raw_x, sim_x)
            m1d: Dict[str, Any] = {
                "d4sigma_x_mm": round(d4_x, 4),
                "d4sigma_y_mm": None,
                "d4sigma_major_mm": round(d4_x, 4),
                "d4sigma_minor_mm": None,
                "orientation_deg": 0.0,
                "fit_2w_x_mm": round(fit_x, 4) if fit_x is not None else None,
                "fit_2w_y_mm": None,
                "sim_dia_x_mm": round(sim_dx, 4),
                "sim_dia_y_mm": round(sim_dy, 4),
                "delta_x_pct": round(100.0 * (d4_x - sim_dx) / sim_dx, 2),
                "delta_y_pct": None,
                "centroid_x_mm": round(cx_mm, 4),
                "centroid_y_mm": 0.0,
                "ellipticity": None,
                "r2_x": round(r2_x, 4),
                "r2_y": None,
                "rmse_x": round(rmse_x, 4),
                "rmse_y": None,
                "bit_depth": int(bit_depth),
                "raw_min_adu": round(float(np.min(raw_x)), 3),
                "raw_peak_adu": round(float(np.max(raw_x)), 3),
            }
            if ann_1d is not None:
                m1d["annular"] = ann_1d
            return {
                "source_kind": "uploaded_csv_1d",
                "profile_mode": pmode,
                "bit_depth": int(bit_depth),
                "raw_unsmoothed": True,
                "shape_px": [1, int(raw_x.size)],
                "pixel_um": round(px_um, 3),
                "preview_png_base64": "",
                "metrics": m1d,
                "slices": {
                    "x_mm": [round(float(v), 5) for v in x_mm_1d],
                    "raw_x": [round(float(v), 5) for v in raw_x],
                    "sim_x": [round(float(v), 5) for v in sim_x],
                    "y_mm": [],
                    "raw_y": [],
                    "sim_y": [],
                },
            }
        min_cols = min(len(r) for r in rows)
        if min_cols < 4 or len(rows) < 4:
            raise ValueError("2D CSV beam image must be at least 4x4 numeric pixels.")
        if len(rows) > 2048 or min_cols > 2048:
            raise ValueError("Uploaded 2D CSV exceeds maximum supported size of 2048x2048 pixels.")
        img = np.array([r[:min_cols] for r in rows], dtype=np.float64)
    else:
        b64 = str(image_base64 or "").strip()
        if "," in b64 and b64[:40].lower().startswith("data:"):
            b64 = b64.split(",", 1)[1]
        if len(b64) > 6 * 1024 * 1024:
            raise ValueError("Uploaded image exceeds 4 MiB limit.")
        try:
            raw_bytes = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 image payload: {exc}") from exc
        if len(raw_bytes) > 4 * 1024 * 1024:
            raise ValueError("Uploaded image exceeds 4 MiB limit.")

        is_tiff = len(raw_bytes) >= 4 and raw_bytes[:4] in (b"II\x2a\x00", b"MM\x00\x2a")
        # Pre-decode header dimension guard (blocks decompression bombs before allocating pixels)
        if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(raw_bytes) >= 24:
            hdr_w, hdr_h = struct.unpack(">II", raw_bytes[16:24])
            if hdr_w < 4 or hdr_h < 4 or hdr_w > 2048 or hdr_h > 2048:
                raise ValueError(f"Uploaded PNG dimensions ({hdr_w}x{hdr_h}) outside supported 4..2048 range.")
        elif raw_bytes.startswith(b"BM") and len(raw_bytes) >= 26:
            hdr_w, hdr_h = struct.unpack("<ii", raw_bytes[18:26])
            hdr_w, hdr_h = abs(hdr_w), abs(hdr_h)
            if hdr_w < 4 or hdr_h < 4 or hdr_w > 2048 or hdr_h > 2048:
                raise ValueError(f"Uploaded BMP dimensions ({hdr_w}x{hdr_h}) outside supported 4..2048 range.")

        arr = None
        try:
            from PIL import Image as _PilImage  # shipped with matplotlib
            with _PilImage.open(io.BytesIO(raw_bytes)) as pil_im:
                pw_im, ph_im = pil_im.size
                if pw_im < 4 or ph_im < 4 or pw_im > 2048 or ph_im > 2048:
                    raise ValueError(f"Uploaded image dimensions ({pw_im}x{ph_im}) outside supported 4..2048 range.")
                if pil_im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I;16S"):
                    bit_depth = 16
                    arr = np.asarray(pil_im, dtype=np.float64)
                elif pil_im.mode in ("I", "F"):
                    bit_depth = 32
                    arr = np.asarray(pil_im, dtype=np.float64)
                elif pil_im.mode == "L":
                    bit_depth = 8
                    arr = np.asarray(pil_im, dtype=np.float64)
                else:
                    bit_depth = 8
                    arr = np.asarray(pil_im.convert("RGB"), dtype=np.float64)
                if is_tiff or str(pil_im.format or "").upper() == "TIFF":
                    source_kind = f"uploaded_tiff_{bit_depth}bit"
        except ValueError:
            raise
        except ImportError:
            import matplotlib.image as mpimg
            try:
                decoded = mpimg.imread(io.BytesIO(raw_bytes))
                arr = np.asarray(decoded, dtype=np.float64)
                bit_depth = 16 if decoded.dtype == np.uint16 else 8
                if is_tiff:
                    source_kind = f"uploaded_tiff_{bit_depth}bit"
            except Exception as exc:
                raise ValueError(f"Unable to decode image file (use PNG/JPG/BMP/TIFF): {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Unable to decode image file (use PNG/JPG/BMP/TIFF): {exc}") from exc

        if arr.ndim == 3 and arr.shape[2] >= 3:
            img = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        elif arr.ndim == 2:
            img = arr
        else:
            raise ValueError("Uploaded image must be a 2D grayscale or RGB bitmap.")
        if img.shape[0] < 4 or img.shape[1] < 4:
            raise ValueError("Uploaded image must be at least 4x4 pixels.")
        if img.shape[0] > 2048 or img.shape[1] > 2048:
            raise ValueError("Uploaded image exceeds maximum supported dimensions (2048x2048).")
        if not np.all(np.isfinite(img)):
            raise ValueError("Uploaded image contains non-finite pixel values.")

    assert img is not None
    h, w = img.shape
    w_pos = np.maximum(img, 0.0)
    total_i = float(np.sum(w_pos))
    if total_i <= 1e-15:
        raise ValueError("Uploaded beam profile has zero intensity.")

    xs_px = np.arange(w, dtype=np.float64)
    ys_px = np.arange(h, dtype=np.float64)
    proj_x = np.sum(w_pos, axis=0)
    proj_y = np.sum(w_pos, axis=1)
    cx_px = float(np.sum(xs_px * proj_x)) / total_i
    cy_px = float(np.sum(ys_px * proj_y)) / total_i

    dx_px = xs_px - cx_px
    dy_px = ys_px - cy_px
    var_x = max(float(np.sum((dx_px ** 2) * proj_x)) / total_i, 0.0)
    var_y = max(float(np.sum((dy_px ** 2) * proj_y)) / total_i, 0.0)
    # Full ISO 11146 2x2 second-moment covariance tensor (rotation-invariant principal axes)
    cov_xy = float(np.sum(dy_px[:, None] * dx_px[None, :] * w_pos)) / total_i
    half_tr = 0.5 * (var_x + var_y)
    half_diff = 0.5 * (var_x - var_y)
    eig_rad = math.hypot(half_diff, cov_xy)
    var_maj = max(half_tr + eig_rad, 0.0)
    var_min = max(half_tr - eig_rad, 0.0)
    orient_deg = 0.5 * math.degrees(math.atan2(2.0 * cov_xy, var_x - var_y)) if eig_rad > 1e-12 else 0.0

    d4_x_mm = 4.0 * math.sqrt(var_x) * px_mm
    d4_y_mm = 4.0 * math.sqrt(var_y) * px_mm
    d4_maj_mm = 4.0 * math.sqrt(var_maj) * px_mm
    d4_min_mm = 4.0 * math.sqrt(var_min) * px_mm

    cx_mm = (cx_px - 0.5 * (w - 1)) * px_mm
    cy_mm = (cy_px - 0.5 * (h - 1)) * px_mm

    annular_info: Optional[Dict[str, Any]] = None
    slice_cx_px, slice_cy_px = cx_px, cy_px
    if pmode == "annular":
        annular_info = _analyze_annular_geometry(w_pos, px_mm, cx_px, cy_px)
        slice_cx_px, slice_cy_px = annular_info["outer_center_px"]

    # Exact raw 1D cross-sections through center (ZERO smoothing or filtering!)
    row_c = int(np.clip(round(slice_cy_px), 0, h - 1))
    col_c = int(np.clip(round(slice_cx_px), 0, w - 1))
    raw_x = img[row_c, :]
    raw_y = img[:, col_c]
    x_mm = (xs_px - 0.5 * (w - 1)) * px_mm
    y_mm = (ys_px - 0.5 * (h - 1)) * px_mm
    scx_mm = (slice_cx_px - 0.5 * (w - 1)) * px_mm
    scy_mm = (slice_cy_px - 0.5 * (h - 1)) * px_mm

    fit_x_mm = _fit_1d_gaussian_width_mm(x_mm, raw_x, scx_mm)
    fit_y_mm = _fit_1d_gaussian_width_mm(y_mm, raw_y, scy_mm)

    pk_x = max(float(np.max(raw_x)), 1e-12)
    pk_y = max(float(np.max(raw_y)), 1e-12)
    if pmode == "annular" and sim_hole > 0.0:
        r_sim_h = 0.5 * sim_hole
        g_x = np.exp(-2.0 * (((x_mm - scx_mm) / (0.5 * sim_dx)) ** 2))
        g_y = np.exp(-2.0 * (((y_mm - scy_mm) / (0.5 * sim_dy)) ** 2))
        sim_x_u = np.where(np.abs(x_mm - scx_mm) >= r_sim_h, g_x, 0.0)
        sim_y_u = np.where(np.abs(y_mm - scy_mm) >= r_sim_h, g_y, 0.0)
        sim_x = pk_x * (sim_x_u / max(float(np.max(sim_x_u)), 1e-12))
        sim_y = pk_y * (sim_y_u / max(float(np.max(sim_y_u)), 1e-12))
    else:
        sim_x = pk_x * np.exp(-2.0 * (((x_mm - scx_mm) / (0.5 * sim_dx)) ** 2))
        sim_y = pk_y * np.exp(-2.0 * (((y_mm - scy_mm) / (0.5 * sim_dy)) ** 2))

    r2_x, rmse_x = _pearson_r2_and_rmse(raw_x, sim_x)
    r2_y, rmse_y = _pearson_r2_and_rmse(raw_y, sim_y)
    ellip = d4_min_mm / max(d4_maj_mm, 1e-9)

    preview_b64 = _render_raw_2d_preview_png(img, slice_cx_px, slice_cy_px)

    metrics_out: Dict[str, Any] = {
        "d4sigma_x_mm": round(d4_x_mm, 4),
        "d4sigma_y_mm": round(d4_y_mm, 4),
        "d4sigma_major_mm": round(d4_maj_mm, 4),
        "d4sigma_minor_mm": round(d4_min_mm, 4),
        "orientation_deg": round(orient_deg, 2),
        "fit_2w_x_mm": round(fit_x_mm, 4) if fit_x_mm is not None else None,
        "fit_2w_y_mm": round(fit_y_mm, 4) if fit_y_mm is not None else None,
        "sim_dia_x_mm": round(sim_dx, 4),
        "sim_dia_y_mm": round(sim_dy, 4),
        "delta_x_pct": round(100.0 * (d4_x_mm - sim_dx) / sim_dx, 2),
        "delta_y_pct": round(100.0 * (d4_y_mm - sim_dy) / sim_dy, 2),
        "centroid_x_mm": round(cx_mm, 4),
        "centroid_y_mm": round(cy_mm, 4),
        "ellipticity": round(ellip, 4),
        "r2_x": round(r2_x, 4),
        "r2_y": round(r2_y, 4),
        "rmse_x": round(rmse_x, 4),
        "rmse_y": round(rmse_y, 4),
        "bit_depth": int(bit_depth),
        "raw_min_adu": round(float(np.min(img)), 3),
        "raw_peak_adu": round(float(np.max(img)), 3),
    }
    slices_out: Dict[str, Any] = {
        "x_mm": [round(float(v), 5) for v in x_mm],
        "raw_x": [round(float(v), 5) for v in raw_x],
        "sim_x": [round(float(v), 5) for v in sim_x],
        "y_mm": [round(float(v), 5) for v in y_mm],
        "raw_y": [round(float(v), 5) for v in raw_y],
        "sim_y": [round(float(v), 5) for v in sim_y],
    }
    if annular_info is not None:
        metrics_out["annular"] = {
            "has_central_hole": annular_info["has_central_hole"],
            "outer_dia_mm": annular_info["outer_dia_mm"],
            "outer_fwhm_mm": annular_info["outer_fwhm_mm"],
            "inner_hole_dia_mm": annular_info["inner_hole_dia_mm"],
            "sim_hole_dia_mm": round(sim_hole, 4),
            "obscuration_ratio": annular_info["obscuration_ratio"],
            "area_obscuration_pct": annular_info["area_obscuration_pct"],
            "hole_dx_mm": annular_info["hole_dx_mm"],
            "hole_dy_mm": annular_info["hole_dy_mm"],
            "concentricity_offset_mm": annular_info["concentricity_offset_mm"],
            "center_extinction_pct": annular_info["center_extinction_pct"],
        }
        slices_out["radial_r_mm"] = annular_info["radial_r_mm"]
        slices_out["radial_raw"] = annular_info["radial_raw"]

    return {
        "source_kind": source_kind,
        "profile_mode": pmode,
        "raw_unsmoothed": True,
        "shape_px": [int(h), int(w)],
        "pixel_um": round(px_um, 3),
        "bit_depth": int(bit_depth),
        "preview_png_base64": preview_b64,
        "metrics": metrics_out,
        "slices": slices_out,
    }


# ==============================================================================
# Polychromatic Multi-Wavelength Dispersion Fan & Spatial Chirp / PFT (v1.8)
# ==============================================================================
_FAN_PALETTE = ("#38bdf8", "#22d3ee", "#a3e635", "#facc15", "#fb923c", "#f43f5e", "#e11d48")


def _fan_color_for_index(idx: int, total: int) -> str:
    if total <= 1:
        return "#facc15"
    pos = int(round((idx / (total - 1)) * (len(_FAN_PALETTE) - 1)))
    return _FAN_PALETTE[max(0, min(len(_FAN_PALETTE) - 1, pos))]


def trace_polychromatic_fan(
    scene: Dict[str, Any],
    bandwidth_nm: Optional[float] = None,
    n_waves: int = 5,
    detector_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trace a polychromatic spectral fan [lambda_0 - dlam/2 .. lambda_0 + dlam/2]
    through the optical bench to quantify:
      - Lateral chromatic spread (mm) & lateral dispersion (um/nm) at detector
      - Angular dispersion d(theta)/d(lambda) (mrad/nm)
      - Longitudinal chromatic focal shift delta_f (mm) across singlet lenses
      - Spatial chirp (mm) & exact Bor/Martinez Pulse-Front Tilt PFT = -(lam0/c)*(dtheta/dlam) [fs/mm]
    """
    base_scene = copy.deepcopy(scene)
    elements: List[Dict[str, Any]] = list(base_scene.get("elements") or [])
    src = next((e for e in elements if e.get("type") == "laser_source"), None)
    if src is None:
        return {"error": "No laser_source found in scene for polychromatic analysis."}

    sp = src.get("params") or {}
    lam0 = max(_f(sp.get("wavelength_nm"), 800.0), 180.0)
    is_cw = is_cw_source(sp)
    if bandwidth_nm is not None:
        bw_val = float(bandwidth_nm)
        if not math.isfinite(bw_val) or bw_val <= 0.0:
            raise ValueError("bandwidth_nm must be a finite positive number.")
    elif sp.get("bandwidth_nm") is not None and sp.get("bandwidth_nm") != "":
        bw_val = _f(sp.get("bandwidth_nm"), 20.0)
    elif not is_cw:
        tau0 = max(_f(sp.get("pulse_fs"), 50.0), 1.0)
        bw_val = (0.4413 * (lam0 ** 2)) / (299.792458 * tau0)
    else:
        bw_val = 20.0
    bw_nm = float(np.clip(bw_val, 0.2, min(400.0, 0.6 * lam0)))

    try:
        nw = int(n_waves)
    except (TypeError, ValueError):
        raise ValueError("n_waves must be an integer between 3 and 7.")
    if nw < 3 or nw > 7:
        raise ValueError("n_waves must be between 3 and 7.")
    if nw % 2 == 0:
        nw += 1

    wls = np.linspace(lam0 - 0.5 * bw_nm, lam0 + 0.5 * bw_nm, nw)
    base_trace = trace_scene(base_scene, include_profile=False, include_mech=False, ref_wavelength_nm=lam0)
    det = _pick_primary_detector(elements, base_trace.get("hits") or [], detector_id=detector_id)
    det_id = str(det.get("id") or "") if det else ""
    det_c = np.array([_f(det.get("x"), 0.0), _f(det.get("y"), 0.0)], dtype=np.float64) if det else np.zeros(2)
    det_n = deg2vec(_f(det.get("angle_deg"), 0.0)) if det else np.array([1.0, 0.0])
    det_t = np.array([-det_n[1], det_n[0]], dtype=np.float64)

    fan_segments: List[Dict[str, Any]] = []
    per_wave: List[Dict[str, Any]] = []

    for idx, wl in enumerate(wls):
        wl_f = float(wl)
        col_hex = _fan_color_for_index(idx, nw)
        sc_w = copy.deepcopy(base_scene)
        for el in sc_w.get("elements") or []:
            if el.get("type") == "laser_source":
                el.setdefault("params", {})["wavelength_nm"] = wl_f
        tr_w = trace_scene(sc_w, include_profile=False, include_mech=False, ref_wavelength_nm=lam0)
        segs_w = tr_w.get("segments") or []
        hits_w = tr_w.get("hits") or []
        main_segs_w = [s for s in segs_w if s.get("branch") == "main"]
        for s in main_segs_w:
            fan_segments.append({
                "x1": round(float(s["x1"]), 3),
                "y1": round(float(s["y1"]), 3),
                "x2": round(float(s["x2"]), 3),
                "y2": round(float(s["y2"]), 3),
                "wavelength_nm": round(wl_f, 3),
                "color": col_hex,
                "from_id": s.get("from_id", ""),
                "to_id": s.get("to_id", ""),
            })

        # Measure arrival position & direction on target detector (or final main segment)
        det_hit = _find_detector_hit(hits_w, det_id) if det_id else None
        arr_seg = None
        if det_id:
            arr_seg = next((s for s in reversed(main_segs_w) if s.get("to_id") == det_id), None)
            if arr_seg is None:
                arr_seg = next((s for s in reversed(segs_w) if s.get("to_id") == det_id), None)
        if arr_seg is None and main_segs_w:
            arr_seg = main_segs_w[-1]

        u_lat = None
        dir_deg = None
        if det_hit is not None:
            hp = np.array([float(det_hit["x"]), float(det_hit["y"])], dtype=np.float64)
            u_lat = float(np.dot(hp - det_c, det_t))
        if arr_seg is not None:
            dir_deg = float(arr_seg["dir_deg"])
            if u_lat is None and det is not None:
                # Project spectral ray cleanly onto the infinite detector plane (never mix planes!)
                r_o = np.array([float(arr_seg["x1"]), float(arr_seg["y1"])], dtype=np.float64)
                r_d = deg2vec(dir_deg)
                denom = float(np.dot(r_d, det_n))
                if abs(denom) > 1e-6:
                    t_plane = float(np.dot(det_c - r_o, det_n)) / denom
                    if t_plane > 0.0:
                        p_plane = r_o + t_plane * r_d
                        u_lat = float(np.dot(p_plane - det_c, det_t))

        # Track exact waist distance s_waist = -q1_re strictly relative to a focusing optic (never laser_source z0!)
        el_type_by_id = {str(e.get("id") or ""): str(e.get("type") or "") for e in elements}
        s_waist_mm = None
        focus_from_id = ""
        for s in main_segs_w:
            q1_re = float(s.get("q1_re", 0.0))
            fid = str(s.get("from_id") or "")
            if q1_re < -1e-3 and el_type_by_id.get(fid) in FOCUS_OPTIC_TYPES:
                s_waist_mm = -q1_re
                focus_from_id = fid

        path_sig = tuple(str(s.get("from_id") or "") for s in main_segs_w)
        per_wave.append({
            "wavelength_nm": round(wl_f, 3),
            "color": col_hex,
            "hit_detector": det_hit is not None,
            "lateral_u_mm": round(u_lat, 5) if u_lat is not None else None,
            "arrival_dir_deg": round(dir_deg, 5) if dir_deg is not None else None,
            "z_waist_mm": round(s_waist_mm, 4) if s_waist_mm is not None else None,
            "focus_from_id": focus_from_id,
            "path_sig": list(path_sig),
            "gdd_fs2": float(tr_w.get("summary", {}).get("total_gdd_fs2", 0.0)),
        })

    # Enforce strict optical-path consistency with the central wavelength (reject stray rays missing an optic!)
    center_rec = per_wave[len(per_wave) // 2] if per_wave else None
    center_path = center_rec["path_sig"] if center_rec else []
    center_focus_id = center_rec["focus_from_id"] if center_rec else ""
    consistent = [r for r in per_wave if r["path_sig"] == center_path]
    valid_u = [(r["wavelength_nm"], r["lateral_u_mm"]) for r in consistent if r["lateral_u_mm"] is not None]
    valid_a = [(r["wavelength_nm"], r["arrival_dir_deg"]) for r in consistent if r["arrival_dir_deg"] is not None and r["lateral_u_mm"] is not None]
    valid_z = [
        (r["wavelength_nm"], r["z_waist_mm"])
        for r in consistent
        if r["z_waist_mm"] is not None and (not center_focus_id or r["focus_from_id"] == center_focus_id)
    ]

    lat_spread_mm = 0.0
    lat_disp_um_nm = 0.0
    if len(valid_u) >= 2:
        u_vals = [v[1] for v in valid_u]
        lat_spread_mm = float(max(u_vals) - min(u_vals))
        dlam_span = max(valid_u[-1][0] - valid_u[0][0], 1e-6)
        lat_disp_um_nm = 1000.0 * (valid_u[-1][1] - valid_u[0][1]) / dlam_span

    ang_disp_mrad_nm = 0.0
    pft_fs_mm = 0.0
    if len(valid_a) >= 2:
        # Unwrap arrival angles around central wavelength so +-180 deg boundaries never corrupt dtheta/dlam
        a_ref = valid_a[len(valid_a) // 2][1]
        a_unwrapped = [a_ref + normalize_angle_deg(a - a_ref) for _, a in valid_a]
        dlam_span = max(valid_a[-1][0] - valid_a[0][0], 1e-6)
        dtheta_rad_per_nm = math.radians(a_unwrapped[-1] - a_unwrapped[0]) / dlam_span
        ang_disp_mrad_nm = 1000.0 * dtheta_rad_per_nm
        # Exact Bor/Martinez PFT = -(lam0 / c) * (dtheta / dlam), with c = 0.000299792458 mm/fs
        pft_fs_mm = -(lam0 * dtheta_rad_per_nm) / 0.000299792458

    long_shift_mm = 0.0
    if len(valid_z) >= 2:
        long_shift_mm = float(valid_z[-1][1] - valid_z[0][1])

    # Collect Coddington astigmatism & converging filter IndWFE hits from central trace
    astig_hits = [
        {"element_id": h["element_id"], "label": h["label"], **h["astig_audit"]}
        for h in (base_trace.get("hits") or [])
        if isinstance(h.get("astig_audit"), dict)
    ]
    filter_wfe_hits = [
        {"element_id": h["element_id"], "label": h["label"], **h["filter_audit"]}
        for h in (base_trace.get("hits") or [])
        if isinstance(h.get("filter_audit"), dict)
    ]

    return {
        "center_wavelength_nm": round(lam0, 3),
        "bandwidth_nm": round(bw_nm, 3),
        "n_waves": int(nw),
        "detector_id": det_id,
        "detector_label": str(det.get("label") or det_id) if det else "",
        "metrics": {
            "lateral_spread_mm": round(lat_spread_mm, 4),
            "lateral_disp_um_per_nm": round(lat_disp_um_nm, 3),
            "angular_disp_mrad_per_nm": round(ang_disp_mrad_nm, 4),
            "longitudinal_shift_mm": round(long_shift_mm, 4),
            "spatial_chirp_mm": round(lat_spread_mm, 4),
            "pft_fs_per_mm": round(pft_fs_mm, 3),
            "consistent_rays": int(len(consistent)),
        },
        "per_wavelength": per_wave,
        "fan_segments": fan_segments,
        "astigmatism_hits": astig_hits,
        "filter_wfe_hits": filter_wfe_hits,
    }


# ==============================================================================
# Deterministic Fail-Closed Optical Layout & Closed-Loop DM Optimizer (v1.9)
# ==============================================================================
def is_nonfinite_raw(val: Any) -> bool:
    """Return True if val is a non-finite/overflowing int/float/numpy scalar or string parsing to NaN/Inf."""
    if isinstance(val, (bool, np.bool_)) or val is None:
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        try:
            return not math.isfinite(float(val))
        except OverflowError:
            return True
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return False
        try:
            return not math.isfinite(float(s))
        except OverflowError:
            return True
        except ValueError:
            return False
    return False


def validate_scene_structure_and_finiteness(scene: Any) -> None:
    """Validate basic scene schema types and reject any NaN/Inf/overflowing numeric values."""
    if not isinstance(scene, dict):
        raise ValueError("Scene must be a JSON object.")
    tbl = scene.get("table")
    if tbl is not None and not isinstance(tbl, dict):
        raise ValueError("Field 'scene.table' must be a JSON object.")
    elems = scene.get("elements")
    if elems is not None:
        if not isinstance(elems, list):
            raise ValueError("Field 'scene.elements' must be a JSON array.")
        for idx_e, el in enumerate(elems):
            if not isinstance(el, dict):
                raise ValueError(f"Element at index {idx_e} must be a JSON object.")
            ep = el.get("params")
            if ep is not None and not isinstance(ep, dict):
                raise ValueError(f"Field 'elements[{idx_e}].params' must be a JSON object.")

    def _chk(obj: Any, path: str) -> None:
        if is_nonfinite_raw(obj):
            raise ValueError(f"Non-finite numeric value '{obj}' at '{path}'.")
        if isinstance(obj, dict):
            for k, v in obj.items():
                _chk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _chk(v, f"{path}[{i}]")

    _chk(tbl or {}, "table")
    _chk(elems or [], "elements")


def _validate_scene_finite_numbers(scene: Dict[str, Any]) -> None:
    validate_scene_structure_and_finiteness(scene)


def _downstream_reachable_ids(
    segments: List[Dict[str, Any]],
    start_id: str,
    exclude_ids: set[str],
) -> set[str]:
    """Return start_id plus all element IDs reachable downstream without entering exclude_ids."""
    adj: Dict[str, set[str]] = {}
    for s in segments:
        fid = str(s.get("from_id") or "")
        tid = str(s.get("to_id") or "")
        if fid and tid:
            adj.setdefault(fid, set()).add(tid)
    visited: set[str] = {start_id}
    frontier: List[str] = [start_id]
    while frontier:
        cur = frontier.pop(0)
        for nxt in adj.get(cur, ()):
            if nxt in exclude_ids or nxt in visited:
                continue
            visited.add(nxt)
            frontier.append(nxt)
    return visited


def _bounds_shift_interval(
    elements: List[Dict[str, Any]],
    move_ids: set[str],
    u_vec: np.ndarray,
    width_mm: float,
    height_mm: float,
    edge_margin_mm: float = 2.0,
) -> Tuple[float, float]:
    """
    Compute exact [d_min, d_max] translation along u_vec keeping EVERY corner of
    every moved element's mechanical mount/body OBB strictly inside [0, W] x [0, H].
    """
    d_lo = -1.0e6
    d_hi = 1.0e6
    ux, uy = float(u_vec[0]), float(u_vec[1])
    x_min, x_max = edge_margin_mm, max(width_mm - edge_margin_mm, edge_margin_mm)
    y_min, y_max = edge_margin_mm, max(height_mm - edge_margin_mm, edge_margin_mm)
    for el in elements:
        if str(el.get("id") or "") not in move_ids:
            continue
        obb = _element_obb(el)
        if obb is not None:
            pts = [obb["corners"][i] for i in range(4)]
        else:
            ex = _f(el.get("x"), 0.0)
            ey = _f(el.get("y"), 0.0)
            pts = [
                np.array([ex - 15.0, ey - 15.0]),
                np.array([ex + 15.0, ey - 15.0]),
                np.array([ex + 15.0, ey + 15.0]),
                np.array([ex - 15.0, ey + 15.0]),
            ]
        for pt in pts:
            cx, cy = float(pt[0]), float(pt[1])
            if abs(ux) > 1e-9:
                t1 = (x_min - cx) / ux
                t2 = (x_max - cx) / ux
                d_lo = max(d_lo, min(t1, t2))
                d_hi = min(d_hi, max(t1, t2))
            elif cx < x_min or cx > x_max:
                return (1.0, -1.0)
            if abs(uy) > 1e-9:
                t1 = (y_min - cy) / uy
                t2 = (y_max - cy) / uy
                d_lo = max(d_lo, min(t1, t2))
                d_hi = min(d_hi, max(t1, t2))
            elif cy < y_min or cy > y_max:
                return (1.0, -1.0)
    return (d_lo, d_hi)


def is_intentional_focus_target_hit(hit: Dict[str, Any], element: Optional[Dict[str, Any]]) -> bool:
    """True ONLY for a pulsed focal interaction hit on a 'target' explicitly marked with
    literal boolean params['intentional_focus_target'] is True, with unrounded CA fill <= 95%
    and cumulative B-integral < 3.0 rad (never CW dumps, never string 'false', never clipped/blocked)."""
    if str(hit.get("type") or "") != "target":
        return False
    if str(hit.get("status") or "") == "BLOCKED":
        return False
    if bool(hit.get("cw")):
        return False
    if not isinstance(element, dict):
        return False
    if (element.get("params") or {}).get("intentional_focus_target") is not True:
        return False
    ca_raw = float(hit.get("ca_fill_pct_raw", hit.get("ca_fill_pct", 999.0)))
    b_rad = float(hit.get("b_integral_rad", 0.0))
    return (ca_raw <= 95.0) and (b_rad < 3.0)


def _audit_optimizer_safety(
    base_trace: Dict[str, Any],
    cand_trace: Dict[str, Any],
    elements: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """
    Per-element, per-pair safety regression auditor shared across all optimizer goals.
    Prevents trading one cleared alarm for a newly dangerous optic, a worsened DANGER,
    a new mount collision, a passing-beam edge CLIP, or a new ghost DANGER.
    """
    reasons: List[str] = []
    rank = {"OK": 0, "WARN": 1, "DANGER": 2, "BLOCKED": 3}
    el_by_id: Dict[str, Dict[str, Any]] = {
        str(e.get("id") or ""): e for e in (elements or []) if isinstance(e, dict) and e.get("id")
    }

    def _per_el_worst(hits: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for h in hits:
            eid = str(h.get("element_id") or "")
            if not eid:
                continue
            st = str(h.get("status") or "OK")
            lidt = float(h.get("lidt_pct", 0.0))
            ca = float(h.get("ca_fill_pct_raw", h.get("ca_fill_pct", 0.0)))
            if st == "DANGER" and is_intentional_focus_target_hit(h, el_by_id.get(eid)):
                r = 1
            else:
                r = rank.get(st, 0)
            prev = out.get(eid)
            if prev is None:
                out[eid] = {"rank": r, "status": st, "lidt_pct": lidt, "ca_fill_pct": ca}
            else:
                if r > prev["rank"]:
                    prev["rank"] = r
                    prev["status"] = st
                prev["lidt_pct"] = max(prev["lidt_pct"], lidt)
                prev["ca_fill_pct"] = max(prev["ca_fill_pct"], ca)
        return out

    b_el = _per_el_worst(base_trace.get("hits") or [])
    c_el = _per_el_worst(cand_trace.get("hits") or [])
    for eid, cm in c_el.items():
        bm = b_el.get(eid)
        b_rank = bm["rank"] if bm is not None else 0
        if cm["rank"] >= 3 and b_rank < 3:
            reasons.append(f"blocked beam introduced on '{eid}'")
        elif cm["rank"] >= 2 and b_rank < 2:
            reasons.append(f"new optical DANGER introduced on '{eid}' (LIDT {cm['lidt_pct']:.1f}%, CA {cm['ca_fill_pct']:.1f}%)")
        elif cm["rank"] >= 2 and b_rank >= 2 and bm is not None:
            if cm["lidt_pct"] > bm["lidt_pct"] + 1.0 or cm["ca_fill_pct"] > bm["ca_fill_pct"] + 1.0:
                reasons.append(f"existing DANGER worsened on '{eid}'")

    b_ma = base_trace.get("mechanical_audit") or {}
    c_ma = cand_trace.get("mechanical_audit") or {}

    b_colls = {
        frozenset((str(c.get("a_id") or ""), str(c.get("b_id") or "")))
        for c in (b_ma.get("mount_collisions") or [])
        if c.get("severity") == "COLLISION"
    }
    for c in (c_ma.get("mount_collisions") or []):
        if c.get("severity") == "COLLISION":
            pair = frozenset((str(c.get("a_id") or ""), str(c.get("b_id") or "")))
            if pair not in b_colls:
                reasons.append(f"mechanical mount collision introduced ({c.get('a_id')} vs {c.get('b_id')})")

    b_clip_rows = [b for b in (b_ma.get("beam_clearances") or []) if b.get("severity") == "CLIP"]
    c_clip_rows = [b for b in (c_ma.get("beam_clearances") or []) if b.get("severity") == "CLIP"]
    b_clips: Dict[Tuple[str, str], float] = {}
    for b in b_clip_rows:
        key = (str(b.get("element_id") or ""), str(b.get("branch") or "main"))
        b_clips[key] = min(b_clips.get(key, 1e9), float(b.get("clearance_mm", 0.0)))
    for b in c_clip_rows:
        key = (str(b.get("element_id") or ""), str(b.get("branch") or "main"))
        clr = float(b.get("clearance_mm", 0.0))
        if key not in b_clips:
            reasons.append(f"beam-edge CLIP introduced on '{key[0]}' ({key[1]} branch, {clr:.2f} mm)")
        elif clr < b_clips[key] - 0.05:
            reasons.append(f"beam-edge CLIP worsened on '{key[0]}' ({key[1]} branch, {b_clips[key]:.2f} -> {clr:.2f} mm)")
    if len(c_clip_rows) > len(b_clip_rows) and not any("beam-edge CLIP" in r for r in reasons):
        reasons.append(f"additional beam-edge CLIP introduced ({len(b_clip_rows)} -> {len(c_clip_rows)})")

    b_max_b = float((base_trace.get("summary") or {}).get("max_b_integral_rad", 0.0))
    c_max_b = float((cand_trace.get("summary") or {}).get("max_b_integral_rad", 0.0))
    if c_max_b >= 3.0 and (b_max_b < 3.0 or c_max_b > b_max_b + 0.05):
        reasons.append(f"high nonlinear B-integral DANGER ({b_max_b:.2f} -> {c_max_b:.2f} rad >= 3.0 rad)")

    b_ghosts = {
        (str(g.get("source_id") or ""), str(g.get("target_id") or ""))
        for g in (b_ma.get("ghost_hazards") or [])
        if g.get("severity") == "DANGER"
    }
    for g in (c_ma.get("ghost_hazards") or []):
        if g.get("severity") == "DANGER":
            gp = (str(g.get("source_id") or ""), str(g.get("target_id") or ""))
            if gp not in b_ghosts:
                reasons.append(f"new AR ghost DANGER introduced ({gp[0]} -> {gp[1]})")

    return reasons


def _trace_hit_ancestors(
    segments: List[Dict[str, Any]],
    hits: List[Dict[str, Any]],
) -> Tuple[List[Optional[int]], List[Optional[Dict[str, Any]]]]:
    """
    Return exact parent hit indices directly from trace_scene's ray lineage pointers
    (zero geometric ambiguity even across equal-OPL branches sharing optics).
    """
    parent: List[Optional[int]] = [h.get("parent_hit_idx") for h in hits]
    hit_seg: List[Optional[Dict[str, Any]]] = [None] * len(hits)
    for s in segments:
        ti = s.get("to_hit_idx")
        if isinstance(ti, int) and 0 <= ti < len(hits):
            hit_seg[ti] = s
    return parent, hit_seg


def _hit_lineage_sig(hits: List[Dict[str, Any]], hi: int) -> Tuple[str, ...]:
    """Exact ancestor element-ID lineage signature from hit `hi` back to its source."""
    sig: List[str] = []
    cur: Optional[int] = hi
    seen: set[int] = set()
    while isinstance(cur, int) and 0 <= cur < len(hits) and cur not in seen:
        seen.add(cur)
        sig.append(f"{hits[cur].get('element_id', '')}:{hits[cur].get('branch', '')}")
        cur = hits[cur].get("parent_hit_idx")
    return tuple(sig)


def _extract_grating_chain_state(
    trace: Dict[str, Any],
    g1_id: str,
    g2_id: str,
) -> Optional[Dict[str, Any]]:
    """
    Follow the exact ray-lineage chain descending from G1 -> G2 via `parent_hit_idx`/`to_hit_idx`
    so shared detectors or secondary lasers can never substitute another beam's GDD.
    """
    segs = trace.get("segments") or []
    hits = trace.get("hits") or []
    pair_seg = None
    for s in segs:
        if s.get("branch") == "main" and str(s.get("from_id") or "") == g1_id and str(s.get("to_id") or "") == g2_id:
            pair_seg = s
            break
    if pair_seg is None:
        return None

    cur_hit_idx = pair_seg.get("to_hit_idx")
    cur_seg = pair_seg
    downstream_ids: List[str] = []
    visited_hits: set[int] = set()

    while isinstance(cur_hit_idx, int) and cur_hit_idx not in visited_hits:
        visited_hits.add(cur_hit_idx)
        nxt_seg = next(
            (s for s in segs if s.get("branch") == "main" and s.get("parent_hit_idx") == cur_hit_idx),
            None,
        )
        if nxt_seg is None:
            break
        cur_seg = nxt_seg
        tid = str(cur_seg.get("to_id") or "")
        nxt_hi = cur_seg.get("to_hit_idx")
        if tid and isinstance(nxt_hi, int):
            downstream_ids.append(tid)
            cur_hit_idx = nxt_hi
        else:
            cur_hit_idx = None
            break

    if isinstance(cur_hit_idx, int) and 0 <= cur_hit_idx < len(hits):
        gdd_val = float(hits[cur_hit_idx].get("gdd_fs2", cur_seg.get("gdd_fs2", 0.0)))
        tau_val = float(hits[cur_hit_idx].get("pulse_fs", cur_seg.get("pulse_fs", 0.0)))
    else:
        gdd_val = float(cur_seg.get("gdd_fs2", 0.0))
        tau_val = float(cur_seg.get("pulse_fs", 0.0))

    return {
        "pair_seg": pair_seg,
        "downstream_ids": downstream_ids,
        "gdd_fs2": gdd_val,
        "pulse_fs": tau_val,
        "terminal_seg": cur_seg,
    }


ALIGNMENT_CRITICAL_TYPES = frozenset({
    "deformable_mirror",
    "oap",
    "grating",
    "etalon",
    "pbs",
    "aperture",
})

STEERING_MIRROR_TYPES = frozenset({
    "flat_mirror",
    "d_mirror",
})


def audit_alignment_dof(
    elements: List[Dict[str, Any]],
    hits: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Audit kinematic alignment degrees of freedom (2-mirror beam walking) upstream of every
    alignment-critical optic (DM, OAP, grating, etalon, PBS, pinhole aperture).

    Independent control of beam offset and pointing angle into a critical optic requires
    at least 2 upstream flat/D steering mirrors (M1 + M2) with non-degenerate paraxial
    optical lever arm |B_12| >= 50 mm (computed via exact ray-transfer ABCD multiplication
    across all intervening optics between M1 and M2). Evaluates every non-blocked hit on
    critical optics and aggregates per element_id by worst status so unsteered branches
    are never hidden behind an OK branch.
    """
    if not hits:
        return []
    el_by_id = {str(e.get("id") or ""): e for e in elements if isinstance(e, dict) and e.get("id")}
    parent_idx, _ = _trace_hit_ancestors(segments, hits)
    seg_by_to_hit: Dict[int, Dict[str, Any]] = {}
    for s in segments:
        thi = s.get("to_hit_idx")
        if isinstance(thi, int) and not isinstance(thi, bool) and thi not in seg_by_to_hit:
            seg_by_to_hit[thi] = s

    def _effective_lever_arm_mm(chain_his: List[int], idx1: int, idx2: int) -> float:
        """Compute exact paraxial |B_12| (mm/rad) along traced hit chain from M1 to M2."""
        m_mat = np.eye(2, dtype=np.float64)
        for k in range(idx1 + 1, idx2 + 1):
            hk = chain_his[k]
            sk = seg_by_to_hit.get(hk)
            seg_l = float(sk.get("length_mm", 0.0)) if sk is not None else 0.0
            m_mat = np.array([[1.0, seg_l], [0.0, 1.0]], dtype=np.float64) @ m_mat
            if k < idx2:
                ih = hits[hk]
                iel = el_by_id.get(str(ih.get("element_id") or "")) or {}
                itype = str(ih.get("type") or "")
                ip = iel.get("params") or {}
                if itype in ("lens", "oap", "focusing_mirror"):
                    if itype == "lens":
                        f_v = _f(iel.get("focal_length_mm") or ip.get("efl_mm"), 100.0)
                    elif itype == "oap":
                        f_v = _f(ip.get("efl_mm") or iel.get("focal_length_mm"), 300.0)
                    else:
                        f_v = _f(iel.get("focal_length_mm") or ip.get("focal_length_mm"), 500.0)
                    if abs(f_v) > 1e-6:
                        if itype == "focusing_mirror":
                            cos_i = max(math.cos(math.radians(_f(ih.get("inc_angle_deg"), 0.0))), 1e-3)
                            f_eff = f_v * cos_i
                        else:
                            f_eff = f_v
                        m_mat = np.array([[1.0, 0.0], [-1.0 / f_eff, 1.0]], dtype=np.float64) @ m_mat
                elif itype == "grating" and sk is not None:
                    sn = seg_by_to_hit.get(chain_his[k + 1])
                    if sn is not None:
                        n_g = deg2vec(_f(iel.get("angle_deg"), 0.0))
                        cos_a = max(abs(float(np.dot(-deg2vec(float(sk.get("dir_deg", 0.0))), n_g))), 1e-3)
                        cos_b = max(abs(float(np.dot(deg2vec(float(sn.get("dir_deg", 0.0))), n_g))), 1e-3)
                        mag_t = cos_b / cos_a
                        m_mat = np.array([[mag_t, 0.0], [0.0, 1.0 / mag_t]], dtype=np.float64) @ m_mat
        return abs(float(m_mat[0, 1]))

    severity_rank = {"OK": 0, "SHORT_LEVER": 1, "UNDERDETERMINED": 2}
    order_eids: List[str] = []
    worst_by_eid: Dict[str, Dict[str, Any]] = {}

    for hi, h in enumerate(hits):
        if h.get("status") == "BLOCKED":
            continue
        etype = str(h.get("type") or "")
        eid = str(h.get("element_id") or "")
        if etype not in ALIGNMENT_CRITICAL_TYPES or not eid:
            continue

        # Walk ancestor chain safely back to laser_source
        chain_his: List[int] = [hi]
        cur = parent_idx[hi] if 0 <= hi < len(parent_idx) else None
        visited: set[int] = {hi}
        while isinstance(cur, int) and not isinstance(cur, bool) and 0 <= cur < len(hits) and cur not in visited:
            visited.add(cur)
            chain_his.append(cur)
            cur = parent_idx[cur] if 0 <= cur < len(parent_idx) else None
        chain_his.reverse()  # source-side -> ... -> hi

        # Collect distinct upstream steering mirrors in propagation order (preserving last hit index per mirror)
        mirror_by_id: Dict[str, Tuple[str, int, float, float]] = {}
        mirror_order: List[str] = []
        for pos_idx, ahi in enumerate(chain_his[:-1]):
            ah = hits[ahi]
            if ah.get("status") != "BLOCKED" and str(ah.get("type") or "") in STEERING_MIRROR_TYPES:
                mid = str(ah.get("element_id") or "")
                if mid:
                    mel = el_by_id.get(mid) or {}
                    if mid not in mirror_by_id:
                        mirror_order.append(mid)
                    mirror_by_id[mid] = (
                        mid,
                        pos_idx,
                        _f(mel.get("x"), float(ah.get("x", 0.0))),
                        _f(mel.get("y"), float(ah.get("y", 0.0))),
                    )
        chain_mirrors = [mirror_by_id[mid] for mid in mirror_order]
        chain_mirrors.sort(key=lambda item: item[1])

        n_m = len(chain_mirrors)
        lever_mm: Optional[float] = None
        geom_lever_mm: Optional[float] = None
        if n_m >= 2:
            m1, m2 = chain_mirrors[-2], chain_mirrors[-1]
            geom_lever_mm = math.hypot(m2[2] - m1[2], m2[3] - m1[3])
            lever_mm = _effective_lever_arm_mm(chain_his, m1[1], m2[1])
            if lever_mm < 5.0:
                st = "UNDERDETERMINED"
                msg = (
                    f"Optically conjugate steering mirrors ({m1[0]} and {m2[0]}, effective |B12|={lever_mm:.1f} mm vs "
                    f"geometric {geom_lever_mm:.0f} mm) before '{h.get('label', eid)}': no independent position control."
                )
            elif lever_mm < 50.0:
                st = "SHORT_LEVER"
                msg = (
                    f"Short effective steering lever arm (|B12|={lever_mm:.1f} mm < 50 mm between {m1[0]} and {m2[0]}) "
                    f"before '{h.get('label', eid)}': beam walking requires large tilts."
                )
            else:
                st = "OK"
                msg = (
                    f"2-mirror beam walking available ({m1[0]} + {m2[0]}, {lever_mm:.0f} mm effective lever arm) "
                    f"before '{h.get('label', eid)}'."
                )
        else:
            st = "UNDERDETERMINED"
            msg = (
                f"Underdetermined alignment ({n_m}/2 upstream steering mirrors) before '{h.get('label', eid)}': "
                f"cannot independently walk beam position and pointing angle."
            )

        rec = {
            "element_id": eid,
            "label": str(h.get("label") or eid),
            "type": etype,
            "steering_mirrors": [m[0] for m in chain_mirrors],
            "steering_count": int(n_m),
            "lever_arm_mm": round(lever_mm, 1) if lever_mm is not None else None,
            "geometric_lever_mm": round(geom_lever_mm, 1) if geom_lever_mm is not None else None,
            "branch_count": 1,
            "status": st,
            "message": msg,
        }
        if eid not in worst_by_eid:
            order_eids.append(eid)
            worst_by_eid[eid] = rec
        else:
            prev = worst_by_eid[eid]
            bc = int(prev.get("branch_count", 1)) + 1
            prev_rank = severity_rank.get(str(prev["status"]), 0)
            cur_rank = severity_rank.get(st, 0)
            prev_lv = float(prev["lever_arm_mm"]) if prev["lever_arm_mm"] is not None else -1.0
            cur_lv = float(rec["lever_arm_mm"]) if rec["lever_arm_mm"] is not None else -1.0
            if cur_rank > prev_rank or (cur_rank == prev_rank and cur_lv < prev_lv):
                rec["branch_count"] = bc
                worst_by_eid[eid] = rec
            else:
                prev["branch_count"] = bc

    return [worst_by_eid[eid] for eid in order_eids]


def optimize_scene(
    scene: Dict[str, Any],
    goal: str,
    target_dia_mm: Optional[float] = None,
    snap_efl: bool = False,
    detector_id: Optional[str] = None,
    mirror_ids: Optional[Sequence[str]] = None,
    target_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Deterministic, fail-closed optical layout optimizer supporting four physics goals:
      1. `compress_gdd`: Tunes parallel Treacy grating-pair slant separation L so net
         cumulative GDD on that beam chain -> 0 fs^2 while rigidly translating downstream
         optics and preserving every downstream hit.
      2. `dm_strehl`: Closed-loop deformable mirror Zernike phase conjugation on a
         strictly fixed upstream pupil |A_pupil(k_perp)|, accounting for mirror reflection
         parity, 4f focal pupil inversion, double-pass optical chains, and +/-10 rad stroke.
      3. `target_beam_diameter`: Re-tunes a 2-lens relay telescope (L1, L2) focal length f2
         and confocal separation (f1 + f2) to hit `target_dia_mm` (with optional standard
         off-the-shelf EFL catalog snapping).
      4. `beam_walk`: Analytical 2-mirror kinematic beam-walking solver computing exact
         (M1, M2) mirror angles on rotated mirror planes so a displaced/tilted source beam
         passes dead-center through both Near-field and Far-field alignment targets.
    """
    g_norm = str(goal or "").strip().lower().replace("-", "_").replace(" ", "_")
    goal_aliases = {
        "compress_gdd": "compress_gdd",
        "zero_gdd": "compress_gdd",
        "gdd": "compress_gdd",
        "dm_strehl": "dm_strehl",
        "close_dm_loop": "dm_strehl",
        "strehl": "dm_strehl",
        "dm": "dm_strehl",
        "target_beam_diameter": "target_beam_diameter",
        "beam_diameter": "target_beam_diameter",
        "beam_size": "target_beam_diameter",
        "relay_diameter": "target_beam_diameter",
        "beam_walk": "beam_walk",
        "beamwalk": "beam_walk",
        "walk_beam": "beam_walk",
        "walk": "beam_walk",
        "align_beam": "beam_walk",
        "steering_pair": "beam_walk",
    }
    if g_norm not in goal_aliases:
        raise ValueError(
            f"Unsupported optimization goal '{goal}'. Use one of: compress_gdd, dm_strehl, target_beam_diameter, beam_walk."
        )
    canon_goal = goal_aliases[g_norm]
    snap_efl_bool = parse_bool_flag(snap_efl, default=False)
    validate_scene_structure_and_finiteness(scene)

    # Validate beam_walk pair parameters strictly up front (before any early fail-closed returns)
    req_m_pair: Optional[Tuple[str, str]] = None
    req_t_pair: Optional[Tuple[str, str]] = None
    if mirror_ids is not None:
        if (
            not isinstance(mirror_ids, (list, tuple))
            or len(mirror_ids) != 2
            or not all(isinstance(x, str) and x.strip() for x in mirror_ids)
        ):
            raise ValueError("mirror_ids must be a 2-element list/tuple of non-empty element id strings [m1_id, m2_id].")
        req_m_pair = (mirror_ids[0].strip(), mirror_ids[1].strip())
        if req_m_pair[0] == req_m_pair[1]:
            raise ValueError("mirror_ids must contain two distinct element IDs.")
    if target_ids is not None:
        if (
            not isinstance(target_ids, (list, tuple))
            or len(target_ids) != 2
            or not all(isinstance(x, str) and x.strip() for x in target_ids)
        ):
            raise ValueError("target_ids must be a 2-element list/tuple of non-empty element id strings [near_id, far_id].")
        req_t_pair = (target_ids[0].strip(), target_ids[1].strip())
        if req_t_pair[0] == req_t_pair[1]:
            raise ValueError("target_ids must contain two distinct element IDs.")

    base_scene = copy.deepcopy(scene)
    elements: List[Dict[str, Any]] = list(base_scene.get("elements") or [])
    el_by_id: Dict[str, Dict[str, Any]] = {}
    for idx_e, el_i in enumerate(elements):
        raw_id = el_i.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip() or raw_id != raw_id.strip():
            raise ValueError(f"Scene element[{idx_e}] must have a non-empty string 'id' with no leading/trailing whitespace.")
        sid = raw_id
        if sid in el_by_id:
            raise ValueError(f"Scene contains duplicate element id '{sid}'.")
        el_by_id[sid] = el_i
    table = base_scene.get("table") or {}
    width_mm = _f(table.get("width_mm"), 1200.0)
    height_mm = _f(table.get("height_mm"), 600.0)

    base_trace = trace_scene(base_scene, include_profile=True, include_mech=True)
    base_hits = base_trace.get("hits") or []
    base_segs = base_trace.get("segments") or []

    # ------------------------------------------------------------------
    # GOAL 0: Analytical 2-Mirror Kinematic Beam-Walking Solver
    # ------------------------------------------------------------------
    if canon_goal == "beam_walk":
        def _bw_fail(msg_err: str) -> Dict[str, Any]:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": msg_err,
                "scene": base_scene,
                "trace": base_trace,
            }

        base_parents, _ = _trace_hit_ancestors(base_segs, base_hits)
        base_seg_by_to: Dict[int, Dict[str, Any]] = {
            s["to_hit_idx"]: s
            for s in base_segs
            if isinstance(s.get("to_hit_idx"), int) and not isinstance(s.get("to_hit_idx"), bool)
        }

        def _root_source_for_hit(hi: int) -> Tuple[str, float]:
            cur = hi
            seen: set[int] = set()
            first_hi = hi
            while isinstance(cur, int) and not isinstance(cur, bool) and 0 <= cur < len(base_hits) and cur not in seen:
                seen.add(cur)
                first_hi = cur
                cur = base_parents[cur] if 0 <= cur < len(base_parents) else None
            s0 = base_seg_by_to.get(first_hi)
            if s0 is not None:
                return str(s0.get("from_id") or ""), float(s0.get("wavelength_nm", 800.0))
            return "", 800.0

        def _pick_nearest_along_ray(
            origin: np.ndarray,
            u_dir: np.ndarray,
            candidates: List[Dict[str, Any]],
            min_dot: float = 0.65,
        ) -> Optional[Dict[str, Any]]:
            best_el_c = None
            best_key = None
            for cand in candidates:
                cp = np.array([_f(cand.get("x"), 0.0), _f(cand.get("y"), 0.0)], dtype=np.float64)
                v = cp - origin
                dist = float(np.linalg.norm(v))
                if dist < 5.0:
                    continue
                proj = float(np.dot(v, u_dir))
                if proj <= 5.0:
                    continue
                cos_a = proj / dist
                if cos_a < min_dot:
                    continue
                perp = float(math.hypot(v[0] - proj * u_dir[0], v[1] - proj * u_dir[1]))
                key = (0 if perp <= max(35.0, 0.75 * _f(cand.get("diameter_mm"), 50.8)) else 1, round(perp, 2), dist)
                if best_key is None or key < best_key:
                    best_key = key
                    best_el_c = cand
            return best_el_c

        # 1. Select kinematic steering mirror pair (M1, M2) independent of elements[] array order
        if req_m_pair is not None:
            m1_id, m2_id = req_m_pair
            if m1_id not in el_by_id or m2_id not in el_by_id:
                return _bw_fail(f"Requested steering mirror pair {mirror_ids!r} not found.")
            if str(el_by_id[m1_id].get("type") or "") not in STEERING_MIRROR_TYPES or str(el_by_id[m2_id].get("type") or "") not in STEERING_MIRROR_TYPES:
                return _bw_fail("Both beam-walk steering optics must be flat_mirror or d_mirror elements.")
        else:
            # Group traced main steering-mirror hits per root laser source so multi-source
            # element reordering never mixes mirrors from unrelated sources.
            mirrors_by_src: Dict[str, List[str]] = {}
            for hi_m, h in enumerate(base_hits):
                if h.get("branch") == "main" and str(h.get("type") or "") in STEERING_MIRROR_TYPES and h.get("status") != "BLOCKED":
                    mid = str(h.get("element_id") or "")
                    if mid:
                        rsrc, _ = _root_source_for_hit(hi_m)
                        seq_m = mirrors_by_src.setdefault(rsrc, [])
                        if mid not in seq_m:
                            seq_m.append(mid)
            valid_2m_chains = sorted(
                ((rsrc, seq_m) for rsrc, seq_m in mirrors_by_src.items() if len(seq_m) >= 2),
                key=lambda item: item[0],
            )
            if valid_2m_chains:
                m1_id, m2_id = valid_2m_chains[0][1][0], valid_2m_chains[0][1][1]
            else:
                flat_cands = [e for e in elements if str(e.get("type") or "") in STEERING_MIRROR_TYPES]
                if len(flat_cands) < 2:
                    return _bw_fail("2-mirror beam walking requires at least two steering mirrors (M1 + M2).")
                single_chains = sorted(
                    ((rsrc, seq_m) for rsrc, seq_m in mirrors_by_src.items() if len(seq_m) == 1),
                    key=lambda item: item[0],
                )
                if single_chains:
                    m1_id = single_chains[0][1][0]
                    m1_tmp = el_by_id[m1_id]
                    m1_hi0 = next((i for i, h in enumerate(base_hits) if h.get("branch") == "main" and str(h.get("element_id") or "") == m1_id), None)
                    s_m1 = base_seg_by_to.get(m1_hi0) if m1_hi0 is not None else None
                    u_in_tmp = deg2vec(float(s_m1["dir_deg"])) if s_m1 is not None else deg2vec(0.0)
                    n1_tmp = deg2vec(_f(m1_tmp.get("angle_deg"), 0.0))
                    u_out1 = u_in_tmp - 2.0 * float(np.dot(u_in_tmp, n1_tmp)) * n1_tmp
                    u_out1 /= max(float(np.linalg.norm(u_out1)), 1e-12)
                    c1_tmp = np.array([_f(m1_tmp.get("x"), 0.0), _f(m1_tmp.get("y"), 0.0)], dtype=np.float64)
                    others = [e for e in flat_cands if str(e["id"]) != m1_id]
                    m2_pick = _pick_nearest_along_ray(c1_tmp, u_out1, others, min_dot=0.25) or min(
                        others, key=lambda e: math.hypot(_f(e.get("x"), 0.0) - c1_tmp[0], _f(e.get("y"), 0.0) - c1_tmp[1])
                    )
                    m2_id = str(m2_pick["id"])
                else:
                    sources_sorted = sorted((e for e in elements if e.get("type") == "laser_source"), key=lambda e: str(e["id"]))
                    if not sources_sorted:
                        return _bw_fail("No active laser source found for beam walking.")
                    src0 = sources_sorted[0]
                    o_s = np.array([_f(src0.get("x"), 0.0), _f(src0.get("y"), 0.0)], dtype=np.float64)
                    u_s = deg2vec(_f(src0.get("angle_deg"), 0.0))
                    m1_pick = _pick_nearest_along_ray(o_s, u_s, flat_cands, min_dot=0.5) or min(
                        flat_cands, key=lambda e: math.hypot(_f(e.get("x"), 0.0) - o_s[0], _f(e.get("y"), 0.0) - o_s[1])
                    )
                    m1_id = str(m1_pick["id"])
                    c1_tmp = np.array([_f(m1_pick.get("x"), 0.0), _f(m1_pick.get("y"), 0.0)], dtype=np.float64)
                    n1_tmp = deg2vec(_f(m1_pick.get("angle_deg"), 0.0))
                    u_out1 = u_s - 2.0 * float(np.dot(u_s, n1_tmp)) * n1_tmp
                    u_out1 /= max(float(np.linalg.norm(u_out1)), 1e-12)
                    others = [e for e in flat_cands if str(e["id"]) != m1_id]
                    m2_pick = _pick_nearest_along_ray(c1_tmp, u_out1, others, min_dot=0.25) or min(
                        others, key=lambda e: math.hypot(_f(e.get("x"), 0.0) - c1_tmp[0], _f(e.get("y"), 0.0) - c1_tmp[1])
                    )
                    m2_id = str(m2_pick["id"])

        m1_el, m2_el = el_by_id[m1_id], el_by_id[m2_id]
        c_m1 = np.array([_f(m1_el.get("x"), 0.0), _f(m1_el.get("y"), 0.0)], dtype=np.float64)
        c_m2 = np.array([_f(m2_el.get("x"), 0.0), _f(m2_el.get("y"), 0.0)], dtype=np.float64)
        lever_mm = float(np.linalg.norm(c_m2 - c_m1))
        if lever_mm < 10.0:
            return _bw_fail(f"Steering mirrors '{m1_id}' and '{m2_id}' are too close ({lever_mm:.1f} mm) for beam walking.")

        # 2. Identify exact incoming ray into M1, its root source ID, and wavelength
        m1_base_hi = next(
            (i for i, h in enumerate(base_hits) if h.get("branch") == "main" and str(h.get("element_id") or "") == m1_id),
            None,
        )
        in_seg_m1 = base_seg_by_to.get(m1_base_hi) if m1_base_hi is not None else None
        if in_seg_m1 is None or m1_base_hi is None:
            sources = [e for e in elements if e.get("type") == "laser_source"]
            if not sources:
                return _bw_fail("No active laser source found for beam walking.")
            src_el = min(
                sources,
                key=lambda s: math.hypot(_f(s.get("x"), 0.0) - c_m1[0], _f(s.get("y"), 0.0) - c_m1[1]),
            )
            o_in = np.array([_f(src_el.get("x"), 0.0), _f(src_el.get("y"), 0.0)], dtype=np.float64)
            u_in = deg2vec(_f(src_el.get("angle_deg"), 0.0))
            root_src_id = str(src_el["id"])
            wl_nm = max(_f((src_el.get("params") or {}).get("wavelength_nm"), 800.0), 1.0)
        else:
            o_in = np.array([float(in_seg_m1["x1"]), float(in_seg_m1["y1"])], dtype=np.float64)
            u_in = deg2vec(float(in_seg_m1["dir_deg"]))
            root_src_id, wl_nm = _root_source_for_hit(m1_base_hi)

        # 3. Select Near-field & Far-field alignment targets (optical ancestry first, then geometric forward projection — never elements[] order!)
        if req_t_pair is not None:
            near_id, far_id = req_t_pair
            if near_id not in el_by_id or far_id not in el_by_id:
                return _bw_fail(f"Requested alignment target pair {target_ids!r} not found.")
            if near_id in (m1_id, m2_id) or far_id in (m1_id, m2_id):
                return _bw_fail("Alignment targets must be distinct from the steering mirrors.")
            near_el, far_el = el_by_id[near_id], el_by_id[far_id]
        else:
            traced_down: List[Dict[str, Any]] = []
            seen_td: set[str] = {m1_id, m2_id}
            m2_base_hi = next(
                (
                    i for i, h in enumerate(base_hits)
                    if h.get("branch") == "main"
                    and str(h.get("element_id") or "") == m2_id
                    and h.get("status") != "BLOCKED"
                    and (not root_src_id or _root_source_for_hit(i)[0] == root_src_id)
                ),
                None,
            )
            if m2_base_hi is not None:
                cur_par = m2_base_hi
                for _hop in range(len(elements) + 2):
                    child_hi = next(
                        (
                            i for i, h in enumerate(base_hits)
                            if base_parents[i] == cur_par
                            and h.get("branch") == "main"
                        ),
                        None,
                    )
                    if child_hi is None:
                        break
                    cid = str(base_hits[child_hi].get("element_id") or "")
                    if cid and cid not in seen_td and cid in el_by_id:
                        cel = el_by_id[cid]
                        if str(cel.get("type") or "") not in ("laser_source", "chamber"):
                            seen_td.add(cid)
                            traced_down.append(cel)
                    if base_hits[child_hi].get("status") == "BLOCKED":
                        break
                    cur_par = child_hi

            other_optics = [
                e for e in elements
                if str(e["id"]) not in (m1_id, m2_id)
                and str(e.get("type") or "") not in ("laser_source", "chamber")
            ]
            if len(other_optics) < 2:
                return _bw_fail("2-mirror beam walking requires at least two downstream reference optics after M2.")

            u_12_nom = (c_m2 - c_m1) / max(lever_mm, 1e-9)
            n_m2_nom = deg2vec(_f(m2_el.get("angle_deg"), 0.0))
            u_m2_nom = u_12_nom - 2.0 * float(np.dot(u_12_nom, n_m2_nom)) * n_m2_nom
            u_m2_nom /= max(float(np.linalg.norm(u_m2_nom)), 1e-12)

            near_el = traced_down[0] if len(traced_down) >= 1 else _pick_nearest_along_ray(c_m2, u_m2_nom, other_optics, min_dot=0.5)
            if near_el is None:
                return _bw_fail("Could not identify a downstream near-field reference optic after M2.")
            near_id = str(near_el["id"])

            if len(traced_down) >= 2:
                far_el = traced_down[1]
            else:
                c_n0 = np.array([_f(near_el.get("x"), 0.0), _f(near_el.get("y"), 0.0)], dtype=np.float64)
                nt0 = str(near_el.get("type") or "")
                u_in_n0 = (c_n0 - c_m2) / max(float(np.linalg.norm(c_n0 - c_m2)), 1e-9)
                if nt0 in ("flat_mirror", "d_mirror", "deformable_mirror", "hole_mirror", "focusing_mirror", "oap"):
                    nn0 = deg2vec(_f(near_el.get("angle_deg"), 0.0))
                    u_out_n0 = u_in_n0 - 2.0 * float(np.dot(u_in_n0, nn0)) * nn0
                    u_out_n0 /= max(float(np.linalg.norm(u_out_n0)), 1e-12)
                elif nt0 == "grating":
                    nn0 = deg2vec(_f(near_el.get("angle_deg"), 0.0))
                    tn0 = np.array([-nn0[1], nn0[0]], dtype=np.float64)
                    gp0 = near_el.get("params") or {}
                    d0_nm = 1.0e6 / max(_f(gp0.get("groove_density_lpmm"), 1200.0), 10.0)
                    ord0 = int(round(_f(gp0.get("order"), -1)))
                    sin_a0 = float(np.dot(-u_in_n0, tn0))
                    sin_b0 = (ord0 * wl_nm / d0_nm) - sin_a0
                    if abs(sin_b0) < 0.999:
                        cos_b0 = math.sqrt(max(1.0 - sin_b0 * sin_b0, 1e-9))
                        u_out_n0 = cos_b0 * nn0 + sin_b0 * tn0
                    else:
                        u_out_n0 = u_in_n0
                else:
                    u_out_n0 = u_in_n0
                far_cands = [e for e in other_optics if str(e["id"]) != near_id]
                far_el = _pick_nearest_along_ray(c_n0, u_out_n0, far_cands, min_dot=0.75)
                if far_el is None:
                    return _bw_fail(f"Could not identify a downstream far-field reference optic after '{near_id}'.")
            far_id = str(far_el["id"])

        c_near = np.array([_f(near_el.get("x"), 0.0), _f(near_el.get("y"), 0.0)], dtype=np.float64)
        c_far = np.array([_f(far_el.get("x"), 0.0), _f(far_el.get("y"), 0.0)], dtype=np.float64)
        v_nf = c_far - c_near
        dist_nf = float(np.linalg.norm(v_nf))
        if dist_nf < 5.0:
            return _bw_fail(f"Alignment targets '{near_id}' and '{far_id}' are too close ({dist_nf:.1f} mm).")
        u_nf = v_nf / dist_nf

        # Type-specific exact inversion for required incoming ray direction u_tgt into near_el
        v_m2_near = c_near - c_m2
        u_m2_near = v_m2_near / max(float(np.linalg.norm(v_m2_near)), 1e-9)
        near_type = str(near_el.get("type") or "")
        specular_targets = ("flat_mirror", "d_mirror", "deformable_mirror", "hole_mirror", "focusing_mirror", "oap")
        transmissive_targets = ("lens", "aperture", "filter", "etalon", "waveplate", "camera", "target")

        if near_type in specular_targets:
            n_near = deg2vec(_f(near_el.get("angle_deg"), 0.0))
            if float(np.dot(u_nf, n_near)) <= 1e-4:
                return _bw_fail(f"Far target '{far_id}' lies behind reflective front surface of '{near_id}'.")
            u_tgt = u_nf - 2.0 * float(np.dot(u_nf, n_near)) * n_near
            u_tgt /= max(float(np.linalg.norm(u_tgt)), 1e-12)
            if float(np.dot(u_tgt, n_near)) >= -1e-4:
                return _bw_fail(f"Target reflective optic '{near_id}' normal cannot steer beam onto '{far_id}'.")
        elif near_type == "grating":
            n_near = deg2vec(_f(near_el.get("angle_deg"), 0.0))
            t_near = np.array([-n_near[1], n_near[0]], dtype=np.float64)
            cos_b = float(np.dot(u_nf, n_near))
            if cos_b <= 1e-4:
                return _bw_fail(f"Far target '{far_id}' lies behind front surface of grating '{near_id}'.")
            sin_b = float(np.dot(u_nf, t_near))
            gp = near_el.get("params") or {}
            d_nm = 1.0e6 / max(_f(gp.get("groove_density_lpmm"), 1200.0), 10.0)
            order_m = int(round(_f(gp.get("order"), -1)))
            sin_a = (order_m * wl_nm / d_nm) - sin_b
            if abs(sin_a) >= 0.999:
                return _bw_fail(f"No valid grating incidence angle on '{near_id}' diffracts onto '{far_id}'.")
            cos_a = math.sqrt(max(1.0 - sin_a * sin_a, 1e-9))
            u_tgt = -(cos_a * n_near + sin_a * t_near)
            u_tgt /= max(float(np.linalg.norm(u_tgt)), 1e-12)
        elif near_type in ("beamsplitter", "pbs"):
            n_near = deg2vec(_f(near_el.get("angle_deg"), 0.0))
            n_eff_m2 = -n_near if float(np.dot(u_m2_near, n_near)) > 0.0 else n_near
            u_refl_m2 = u_m2_near - 2.0 * float(np.dot(u_m2_near, n_eff_m2)) * n_eff_m2
            u_refl_m2 /= max(float(np.linalg.norm(u_refl_m2)), 1e-12)
            dot_trans = float(np.dot(u_m2_near, u_nf))
            dot_refl = float(np.dot(u_refl_m2, u_nf))
            if dot_refl > dot_trans + 1e-6 and dot_refl > 0.5:
                n_eff = n_near if float(np.dot(u_nf, n_near)) >= 0.0 else -n_near
                u_tgt = u_nf - 2.0 * float(np.dot(u_nf, n_eff)) * n_eff
                u_tgt /= max(float(np.linalg.norm(u_tgt)), 1e-12)
            else:
                u_tgt = u_nf
        elif near_type in transmissive_targets:
            u_tgt = u_nf
        else:
            return _bw_fail(
                f"First target '{near_id}' (type '{near_type}') is not supported by analytical beam_walk; "
                f"select transmissive, specular-reflective, or grating alignment targets."
            )

        # 4. Exact rotated-plane fixed-point solver for (H1, H2, ang1, ang2)
        def _mirror_normal_pair(u_inc: np.ndarray, u_out: np.ndarray) -> Optional[np.ndarray]:
            n_raw = u_out - u_inc
            n_len = float(np.linalg.norm(n_raw))
            if n_len < 1e-6:
                return None
            n_h = n_raw / n_len
            if float(np.dot(u_inc, n_h)) >= -1e-4:
                return None
            return n_h

        def _ray_plane_hit(ro: np.ndarray, rd: np.ndarray, pc: np.ndarray, pn: np.ndarray) -> Optional[Tuple[float, np.ndarray, float]]:
            denom = float(np.dot(rd, pn))
            if abs(denom) < 1e-8:
                return None
            t = float(np.dot(pc - ro, pn)) / denom
            if t <= 1e-4:
                return None
            pt = ro + t * rd
            t_hat = np.array([-pn[1], pn[0]], dtype=np.float64)
            off = float(np.dot(pt - pc, t_hat))
            return t, pt, off

        h1 = c_m1.copy()
        h2 = c_m2.copy()
        n1_sol: Optional[np.ndarray] = None
        n2_sol: Optional[np.ndarray] = None
        off1_sol = 0.0
        off2_sol = 0.0
        fp_ok = False
        for _ in range(18):
            v12 = h2 - h1
            d12 = float(np.linalg.norm(v12))
            if d12 < 1.0:
                break
            u12 = v12 / d12
            n1_c = _mirror_normal_pair(u_in, u12)
            n2_c = _mirror_normal_pair(u12, u_tgt)
            if n1_c is None or n2_c is None:
                break
            r1 = _ray_plane_hit(o_in, u_in, c_m1, n1_c)
            r2 = _ray_plane_hit(c_near, -u_tgt, c_m2, n2_c)
            if r1 is None or r2 is None:
                break
            _, h1_new, off1_c = r1
            _, h2_new, off2_c = r2
            delta_h = float(np.linalg.norm(h1_new - h1) + np.linalg.norm(h2_new - h2))
            h1, h2 = h1_new, h2_new
            n1_sol, n2_sol = n1_c, n2_c
            off1_sol, off2_sol = off1_c, off2_c
            if delta_h < 1e-9:
                fp_ok = True
                break

        if not fp_ok or n1_sol is None or n2_sol is None:
            return _bw_fail(f"2-mirror beam-walk geometry ({m1_id} -> {m2_id} -> {near_id} -> {far_id}) has no valid front-surface reflection solution.")

        d_m1 = max(_f(m1_el.get("diameter_mm"), 25.4), 2.0)
        d_m2 = max(_f(m2_el.get("diameter_mm"), 25.4), 2.0)
        if abs(off1_sol) > 0.48 * d_m1:
            return _bw_fail(f"Incoming beam misses steering mirror '{m1_id}' aperture (offset {off1_sol:+.2f} mm vs radius {0.5*d_m1:.1f} mm).")
        if abs(off2_sol) > 0.48 * d_m2:
            return _bw_fail(f"Walked beam falls outside steering mirror '{m2_id}' aperture (offset {off2_sol:+.2f} mm vs radius {0.5*d_m2:.1f} mm).")

        ang1_old = _f(m1_el.get("angle_deg"), 0.0)
        ang2_old = _f(m2_el.get("angle_deg"), 0.0)
        ang1_new = round(normalize_angle_deg(vec2deg(n1_sol)), 5)
        ang2_new = round(normalize_angle_deg(vec2deg(n2_sol)), 5)

        def _hit_offset_mm_from_hit(hh: Optional[Dict[str, Any]], c_pt: np.ndarray) -> Optional[float]:
            if hh is None:
                return None
            return float(math.hypot(float(hh["x"]) - float(c_pt[0]), float(hh["y"]) - float(c_pt[1])))

        base_near_h = next(
            (
                h for i, h in enumerate(base_hits)
                if str(h.get("element_id") or "") == near_id and h.get("branch") == "main" and h.get("status") != "BLOCKED"
                and (not root_src_id or _root_source_for_hit(i)[0] == root_src_id)
            ),
            None,
        )
        base_far_h = next(
            (
                h for i, h in enumerate(base_hits)
                if str(h.get("element_id") or "") == far_id and h.get("branch") == "main" and h.get("status") != "BLOCKED"
                and (not root_src_id or _root_source_for_hit(i)[0] == root_src_id)
            ),
            None,
        )
        before_near = _hit_offset_mm_from_hit(base_near_h, c_near)
        before_far = _hit_offset_mm_from_hit(base_far_h, c_far)

        cand_scene = copy.deepcopy(base_scene)
        for el in cand_scene.get("elements") or []:
            if str(el.get("id") or "") == m1_id:
                el["angle_deg"] = ang1_new
            elif str(el.get("id") or "") == m2_id:
                el["angle_deg"] = ang2_new

        cand_trace = trace_scene(cand_scene, include_profile=True, include_mech=True)
        cand_hits = cand_trace.get("hits") or []
        cand_segs = cand_trace.get("segments") or []

        # Single verified hit-index chain: extract (m1_hi, m2_hi, near_hi, far_hi) from ONE traced ray ancestry
        cand_parents, _ = _trace_hit_ancestors(cand_segs, cand_hits)
        cand_seg_by_to: Dict[int, Dict[str, Any]] = {
            s["to_hit_idx"]: s
            for s in cand_segs
            if isinstance(s.get("to_hit_idx"), int) and not isinstance(s.get("to_hit_idx"), bool)
        }
        matched_quad: Optional[Tuple[int, int, int, int]] = None
        for f_hi, fh in enumerate(cand_hits):
            if str(fh.get("element_id") or "") != far_id or fh.get("branch") != "main" or fh.get("status") == "BLOCKED":
                continue
            chain_his: List[int] = [f_hi]
            cur_hi = cand_parents[f_hi] if 0 <= f_hi < len(cand_parents) else None
            seen_hi: set[int] = {f_hi}
            while isinstance(cur_hi, int) and not isinstance(cur_hi, bool) and 0 <= cur_hi < len(cand_hits) and cur_hi not in seen_hi:
                seen_hi.add(cur_hi)
                chain_his.append(cur_hi)
                cur_hi = cand_parents[cur_hi] if 0 <= cur_hi < len(cand_parents) else None
            chain_his.reverse()
            if root_src_id:
                s_root = cand_seg_by_to.get(chain_his[0])
                if s_root is None or str(s_root.get("from_id") or "") != root_src_id:
                    continue
            if any(cand_hits[idx_c].get("status") == "BLOCKED" for idx_c in chain_his):
                continue
            targets_seq = (m1_id, m2_id, near_id, far_id)
            picked: List[int] = []
            t_pos = 0
            for idx_c in chain_his:
                if str(cand_hits[idx_c].get("element_id") or "") == targets_seq[t_pos]:
                    picked.append(idx_c)
                    t_pos += 1
                    if t_pos == len(targets_seq):
                        break
            if len(picked) == 4:
                matched_quad = (picked[0], picked[1], picked[2], picked[3])
                break

        if matched_quad is None:
            return _bw_fail(
                f"Fail-closed abort: walked beam failed to follow unbroken main-ray lineage "
                f"{m1_id} -> {m2_id} -> {near_id} -> {far_id}."
            )

        m1_hi, m2_hi, near_hi, far_hi = matched_quad
        h_m1_c, h_m2_c, h_near_c, h_far_c = cand_hits[m1_hi], cand_hits[m2_hi], cand_hits[near_hi], cand_hits[far_hi]
        in_near_seg = cand_seg_by_to.get(near_hi)
        if in_near_seg is None:
            return _bw_fail("Fail-closed abort: walked beam segment into near target missing.")

        after_near = _hit_offset_mm_from_hit(h_near_c, c_near)
        after_far = _hit_offset_mm_from_hit(h_far_c, c_far)
        assert after_near is not None and after_far is not None

        # Absolute clear-aperture footprint (unrounded!) & safety enforcement on BOTH steering mirrors AND BOTH targets
        cand_el_map = {str(e["id"]): e for e in cand_scene["elements"]}
        for chk_id, chk_h in ((m1_id, h_m1_c), (m2_id, h_m2_c), (near_id, h_near_c), (far_id, h_far_c)):
            ca_f = float(chk_h.get("ca_fill_pct_raw", chk_h.get("ca_fill_pct", 999.0)))
            st_c = str(chk_h.get("status") or "OK")
            is_int_foc = is_intentional_focus_target_hit(chk_h, cand_el_map.get(chk_id))
            if ca_f > 95.0:
                return _bw_fail(
                    f"Fail-closed abort: walked beam clips '{chk_id}' clear aperture ({ca_f:.3f}% > 95.0%)."
                )
            if st_c == "BLOCKED" or (st_c == "DANGER" and not is_int_foc):
                return _bw_fail(
                    f"Fail-closed abort: '{chk_id}' entered {st_c} state after beam walk (CA {ca_f:.2f}%, LIDT {float(chk_h.get('lidt_pct', 0.0)):.1f}%)."
                )

        u_actual = deg2vec(float(in_near_seg["dir_deg"]))
        pt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(u_actual, u_tgt), -1.0, 1.0))))
        safety_reasons = _audit_optimizer_safety(base_trace, cand_trace, elements=cand_scene["elements"])
        if safety_reasons:
            return _bw_fail(f"Fail-closed abort: {', '.join(safety_reasons)}.")
        if after_near > 0.15 or after_far > 0.15 or pt_err_deg > 0.05:
            return _bw_fail(
                f"Fail-closed abort: residual beam-walk error too large "
                f"(near {after_near:.3f} mm, far {after_far:.3f} mm, pointing {pt_err_deg:.3f} deg)."
            )

        b_near_s = f"{before_near:.2f} mm" if before_near is not None else "MISSED"
        b_far_s = f"{before_far:.2f} mm" if before_far is not None else "MISSED"
        msg = (
            f"2-mirror beam walk ({m1_id}: {ang1_old:.2f}°->{ang1_new:.3f}°, "
            f"{m2_id}: {ang2_old:.2f}°->{ang2_new:.3f}°) aligned '{near_id}' ({b_near_s} -> {after_near:.3f} mm) "
            f"and '{far_id}' ({b_far_s} -> {after_far:.3f} mm, pointing {pt_err_deg:.4f}°)."
        )
        return {
            "ok": True,
            "converged": True,
            "goal": canon_goal,
            "message": msg,
            "mirror_ids": [m1_id, m2_id],
            "target_ids": [near_id, far_id],
            "lever_arm_mm": round(lever_mm, 2),
            "angles_before_deg": {m1_id: round(ang1_old, 4), m2_id: round(ang2_old, 4)},
            "angles_after_deg": {m1_id: ang1_new, m2_id: ang2_new},
            "mirror_offsets_mm": {m1_id: round(off1_sol, 3), m2_id: round(off2_sol, 3)},
            "before": {
                "near_offset_mm": round(before_near, 4) if before_near is not None else None,
                "far_offset_mm": round(before_far, 4) if before_far is not None else None,
            },
            "after": {
                "near_offset_mm": round(after_near, 4),
                "far_offset_mm": round(after_far, 4),
                "pointing_err_deg": round(pt_err_deg, 5),
            },
            "scene": cand_scene,
            "trace": cand_trace,
        }

    # ------------------------------------------------------------------
    # GOAL 1: Treacy Grating-Pair Zero-GDD Compressor Auto-Tuner
    # ------------------------------------------------------------------
    if canon_goal == "compress_gdd":
        main_segs = [s for s in base_segs if s.get("branch") == "main"]
        g1_el = g2_el = None
        pair_seg = None
        seen_before_g2: set[str] = set()
        for idx_s, s in enumerate(main_segs):
            fid = str(s.get("from_id") or "")
            tid = str(s.get("to_id") or "")
            if fid:
                seen_before_g2.add(fid)
            e1 = el_by_id.get(fid)
            e2 = el_by_id.get(tid)
            if e1 and e2 and e1.get("type") == "grating" and e2.get("type") == "grating" and fid != tid:
                p1 = e1.get("params") or {}
                p2 = e2.get("params") or {}
                n1 = max(_f(p1.get("groove_density_lpmm"), 1200.0), 10.0)
                n2 = max(_f(p2.get("groove_density_lpmm"), 1200.0), 10.0)
                m1 = int(round(_f(p1.get("order"), -1)))
                m2 = int(round(_f(p2.get("order"), -1)))
                v1 = deg2vec(_f(e1.get("angle_deg"), 0.0))
                v2 = deg2vec(_f(e2.get("angle_deg"), 0.0))
                if abs(n1 - n2) / n1 < 0.02 and m1 != 0 and abs(m1) == abs(m2) and float(np.dot(v1, v2)) <= -0.999:
                    in_s = next((ps for ps in reversed(main_segs[:idx_s]) if str(ps.get("to_id") or "") == fid), None)
                    out_s = next((ns for ns in main_segs[idx_s + 1:] if str(ns.get("from_id") or "") == tid), None)
                    if in_s is not None and out_s is not None:
                        if abs(normalize_angle_deg(float(out_s["dir_deg"]) - float(in_s["dir_deg"]))) > 2.0:
                            continue
                    g1_el, g2_el, pair_seg = e1, e2, s
                    break

        if g1_el is None or g2_el is None or pair_seg is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "No parallel face-to-face Treacy diffraction-grating pair found on the main beam path.",
                "scene": base_scene,
                "trace": base_trace,
            }

        g1_id = str(g1_el["id"])
        g2_id = str(g2_el["id"])
        base_chain = _extract_grating_chain_state(base_trace, g1_id, g2_id)
        if base_chain is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Unable to trace grating compressor output chain.",
                "scene": base_scene,
                "trace": base_trace,
            }

        u12 = deg2vec(float(pair_seg["dir_deg"]))
        l0_mm = float(pair_seg["length_mm"])
        gdd0 = float(base_chain["gdd_fs2"])
        tau0 = float(base_chain["pulse_fs"])
        req_downstream = list(base_chain["downstream_ids"])

        move_ids = _downstream_reachable_ids(base_segs, g2_id, exclude_ids=seen_before_g2)
        min_l = max(35.0, 0.5 * (_f(g1_el.get("diameter_mm"), 50.0) + _f(g2_el.get("diameter_mm"), 50.0)) + 10.0)
        d_lo_tbl, d_hi_tbl = _bounds_shift_interval(elements, move_ids, u12, width_mm, height_mm, edge_margin_mm=2.0)
        d_lo = max(d_lo_tbl, min_l - l0_mm)
        d_hi = d_hi_tbl
        if d_lo > d_hi:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Insufficient optical table margin to translate grating pair without boundary overflow.",
                "scene": base_scene,
                "trace": base_trace,
            }

        def _make_shifted(dl_mm: float) -> Dict[str, Any]:
            sc = copy.deepcopy(base_scene)
            dx = float(dl_mm) * float(u12[0])
            dy = float(dl_mm) * float(u12[1])
            for el in sc.get("elements") or []:
                if str(el.get("id") or "") in move_ids:
                    el["x"] = round(_f(el.get("x"), 0.0) + dx, 4)
                    el["y"] = round(_f(el.get("y"), 0.0) + dy, 4)
            return sc

        def _eval_gdd(dl_mm: float) -> Tuple[Optional[float], Optional[Dict[str, Any]], Dict[str, Any]]:
            if dl_mm < d_lo - 1e-9 or dl_mm > d_hi + 1e-9:
                return None, None, base_trace
            sc = _make_shifted(dl_mm)
            tr = trace_scene(sc, include_profile=False, include_mech=False)
            ch = _extract_grating_chain_state(tr, g1_id, g2_id)
            if ch is None:
                return None, None, tr
            if req_downstream and ch["downstream_ids"][:len(req_downstream)] != req_downstream:
                return None, None, tr
            if int(tr["summary"].get("blocked_count", 0)) > int(base_trace["summary"].get("blocked_count", 0)):
                return None, None, tr
            return float(ch["gdd_fs2"]), ch, tr

        if abs(gdd0) < 0.5:
            return {
                "ok": True,
                "converged": True,
                "goal": canon_goal,
                "message": f"Compressor already at near-zero GDD ({gdd0:+.2f} fs^2, pulse {tau0:.2f} fs).",
                "grating_pair": [g1_id, g2_id],
                "moved_ids": sorted(move_ids),
                "delta_slant_mm": 0.0,
                "before": {"total_gdd_fs2": round(gdd0, 2), "output_pulse_fs": round(tau0, 3), "slant_mm": round(l0_mm, 3)},
                "after": {"total_gdd_fs2": round(gdd0, 2), "output_pulse_fs": round(tau0, 3), "slant_mm": round(l0_mm, 3)},
                "scene": base_scene,
                "trace": base_trace,
            }

        if d_hi >= 1.0:
            eps = 1.0
        elif d_lo <= -1.0:
            eps = -1.0
        elif d_hi > 1e-3:
            eps = 0.5 * d_hi
        elif d_lo < -1e-3:
            eps = 0.5 * d_lo
        else:
            eps = 0.0
        if abs(eps) < 1e-4:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "No safe translation range available inside optical table bounds for grating pair.",
                "scene": base_scene,
                "trace": base_trace,
            }

        gdd_eps, _, _ = _eval_gdd(eps)
        if gdd_eps is None and d_lo <= -eps <= d_hi:
            eps = -eps
            gdd_eps, _, _ = _eval_gdd(eps)
        if gdd_eps is None or abs(gdd_eps - gdd0) < 1e-6:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Grating-pair GDD sensitivity is zero or downstream alignment is lost under probe shift.",
                "scene": base_scene,
                "trace": base_trace,
            }

        x_prev, f_prev = 0.0, gdd0
        x_cur, f_cur = eps, gdd_eps
        best_dl, best_gdd = (eps, gdd_eps) if abs(gdd_eps) < abs(gdd0) else (0.0, gdd0)
        clamped = False
        for _ in range(6):
            denom = f_cur - f_prev
            if abs(denom) < 1e-9:
                break
            x_next = x_cur - f_cur * (x_cur - x_prev) / denom
            if x_next < d_lo or x_next > d_hi:
                clamped = True
                x_next = float(np.clip(x_next, d_lo, d_hi))
            f_next, _, _ = _eval_gdd(x_next)
            if f_next is None:
                break
            if abs(f_next) < abs(best_gdd):
                best_dl, best_gdd = x_next, f_next
            x_prev, f_prev = x_cur, f_cur
            x_cur, f_cur = x_next, f_next
            if abs(f_cur) < 0.25 or (clamped and abs(x_cur - x_prev) < 1e-4):
                break

        best_dl = float(np.clip(best_dl, d_lo, d_hi))
        cand_scene = _make_shifted(best_dl)
        cand_trace = trace_scene(cand_scene, include_profile=True, include_mech=True)
        cand_chain = _extract_grating_chain_state(cand_trace, g1_id, g2_id)
        unsafe_reasons = _audit_optimizer_safety(base_trace, cand_trace, elements=cand_scene["elements"])
        if cand_chain is None:
            unsafe_reasons.append("grating pair beam path broken after translation")
        elif req_downstream and cand_chain["downstream_ids"][:len(req_downstream)] != req_downstream:
            unsafe_reasons.append("downstream optical alignment lost during grating translation")
        elif abs(float(cand_chain["gdd_fs2"])) >= abs(gdd0) - 1e-3:
            unsafe_reasons.append("could not reduce residual GDD")

        if unsafe_reasons:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fail-closed abort: {', '.join(unsafe_reasons)}.",
                "scene": base_scene,
                "trace": base_trace,
            }

        assert cand_chain is not None
        gdd_after = float(cand_chain["gdd_fs2"])
        tau_after = float(cand_chain["pulse_fs"])
        converged = abs(gdd_after) < 1.0
        msg = (
            f"Grating pair ({g1_id} -> {g2_id}) slant tuned {l0_mm:.2f} -> {l0_mm + best_dl:.2f} mm "
            f"(delta {best_dl:+.2f} mm): GDD {gdd0:+.1f} -> {gdd_after:+.2f} fs^2, "
            f"output pulse {tau0:.2f} -> {tau_after:.2f} fs."
        )
        if clamped and not converged:
            msg += " (Clamped by optical table boundary before reaching 0 fs^2.)"

        return {
            "ok": True,
            "converged": bool(converged),
            "goal": canon_goal,
            "message": msg,
            "grating_pair": [g1_id, g2_id],
            "moved_ids": sorted(move_ids),
            "delta_slant_mm": round(float(best_dl), 4),
            "boundary_clamped": bool(clamped),
            "before": {"total_gdd_fs2": round(gdd0, 2), "output_pulse_fs": round(tau0, 3), "slant_mm": round(l0_mm, 3)},
            "after": {"total_gdd_fs2": round(gdd_after, 2), "output_pulse_fs": round(tau_after, 3), "slant_mm": round(l0_mm + best_dl, 3)},
            "scene": cand_scene,
            "trace": cand_trace,
        }

    # ------------------------------------------------------------------
    # GOAL 2: Closed-Loop Deformable Mirror Fixed-Pupil Strehl Maximizer
    # ------------------------------------------------------------------
    if canon_goal == "dm_strehl":
        if detector_id is not None and str(detector_id) not in el_by_id:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Requested detector/optic '{detector_id}' not found in scene.",
                "scene": base_scene,
                "trace": base_trace,
            }

        parent_idx, _ = _trace_hit_ancestors(base_segs, base_hits)

        def _ancestors_of(hi: int) -> List[int]:
            chain: List[int] = []
            cur = parent_idx[hi]
            seen_a: set[int] = set()
            while cur is not None and cur not in seen_a:
                seen_a.add(cur)
                chain.append(cur)
                cur = parent_idx[cur]
            return chain

        selected_dm_id: Optional[str] = None
        selected_focus_id: Optional[str] = None
        selected_focus_hi: Optional[int] = None

        if detector_id is not None:
            det_s = str(detector_id)
            det_his = [
                i for i, h in enumerate(base_hits)
                if str(h.get("element_id") or "") == det_s and h.get("status") != "BLOCKED"
            ]
            if not det_his:
                return {
                    "ok": False,
                    "converged": False,
                    "goal": canon_goal,
                    "error": f"Requested detector/optic '{det_s}' has no active ray hit.",
                    "scene": base_scene,
                    "trace": base_trace,
                }
            det_his.sort(key=lambda i: (0 if base_hits[i].get("branch") == "main" else 1, -float(base_hits[i].get("opl_mm", 0.0))))
            for dhi in det_his:
                anc = _ancestors_of(dhi)
                if str(el_by_id[det_s].get("type") or "") in FOCUS_OPTIC_TYPES:
                    fhi = dhi
                    f_anc = anc
                else:
                    fhi = next((ai for ai in anc if str(base_hits[ai].get("type") or "") in FOCUS_OPTIC_TYPES and base_hits[ai].get("status") != "BLOCKED"), None)
                    if fhi is None:
                        continue
                    f_anc = _ancestors_of(fhi)
                dm_hi = next((ai for ai in f_anc if str(base_hits[ai].get("type") or "") == "deformable_mirror" and base_hits[ai].get("status") != "BLOCKED"), None)
                if dm_hi is not None:
                    selected_focus_hi = fhi
                    selected_focus_id = str(base_hits[fhi]["element_id"])
                    selected_dm_id = str(base_hits[dm_hi]["element_id"])
                    break
            if selected_focus_hi is None or selected_dm_id is None or selected_focus_id is None:
                return {
                    "ok": False,
                    "converged": False,
                    "goal": canon_goal,
                    "error": f"No (deformable_mirror -> focusing optic) path feeds requested '{det_s}'.",
                    "scene": base_scene,
                    "trace": base_trace,
                }
        else:
            cand_focus_his = [
                i for i, h in enumerate(base_hits)
                if str(h.get("type") or "") in FOCUS_OPTIC_TYPES and h.get("status") != "BLOCKED"
            ]
            cand_focus_his.sort(key=lambda i: (0 if base_hits[i].get("branch") == "main" else 1, -float(base_hits[i].get("opl_mm", 0.0))))
            for fhi in cand_focus_his:
                f_anc = _ancestors_of(fhi)
                dm_hi = next((ai for ai in f_anc if str(base_hits[ai].get("type") or "") == "deformable_mirror" and base_hits[ai].get("status") != "BLOCKED"), None)
                if dm_hi is not None:
                    selected_focus_hi = fhi
                    selected_focus_id = str(base_hits[fhi]["element_id"])
                    selected_dm_id = str(base_hits[dm_hi]["element_id"])
                    break
            if selected_focus_hi is None or selected_dm_id is None or selected_focus_id is None:
                return {
                    "ok": False,
                    "converged": False,
                    "goal": canon_goal,
                    "error": "No focusing optic (lens, oap, or focusing_mirror) lies optically downstream of an active deformable_mirror.",
                    "scene": base_scene,
                    "trace": base_trace,
                }

        target_lineage = _hit_lineage_sig(base_hits, selected_focus_hi)
        same_sig_his = [
            i for i, h in enumerate(base_hits)
            if str(h.get("element_id") or "") == selected_focus_id and _hit_lineage_sig(base_hits, i) == target_lineage
        ]
        pass_occ = same_sig_his.index(selected_focus_hi)

        def _hit_at_pass(hits_list: List[Dict[str, Any]], eid: str, occ: int) -> Optional[Dict[str, Any]]:
            matches = [
                h for i, h in enumerate(hits_list)
                if str(h.get("element_id") or "") == eid and _hit_lineage_sig(hits_list, i) == target_lineage
            ]
            return matches[occ] if 0 <= occ < len(matches) else None

        base_focus_hit = base_hits[selected_focus_hi]
        base_focus_el = el_by_id[selected_focus_id]
        base_dm_el = el_by_id[selected_dm_id]

        psf_before = render_focal_psf_preview(base_focus_hit, base_focus_el)
        _, up_before, net_before = _resolve_focus_zernikes(base_focus_hit, base_focus_el)

        probe_scene = copy.deepcopy(base_scene)
        probe_dm = next(e for e in probe_scene["elements"] if str(e.get("id")) == selected_dm_id)
        probe_dm.setdefault("params", {})
        dm_old: Dict[str, float] = {}
        for k in _ZERNIKE_KEYS:
            old_v = _f((base_dm_el.get("params") or {}).get(k), 0.0)
            dm_old[k] = old_v
            probe_dm["params"][k] = old_v + 1.0
        probe_trace = trace_scene(probe_scene, include_profile=False, include_mech=False)
        probe_focus_hit = _hit_at_pass(probe_trace.get("hits") or [], selected_focus_id, pass_occ)
        if probe_focus_hit is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Focusing optic pass lost beam hit during DM wavefront Jacobian probe.",
                "scene": base_scene,
                "trace": base_trace,
            }
        _, up_probe, _ = _resolve_focus_zernikes(probe_focus_hit, base_focus_el)
        jac: Dict[str, float] = {k: float(up_probe[k] - up_before[k]) for k in _ZERNIKE_KEYS}
        if not any(abs(v) > 0.5 for v in jac.values()):
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Deformable mirror phase does not couple to the selected focusing optic pass.",
                "scene": base_scene,
                "trace": base_trace,
            }

        max_stroke = 10.0
        stroke_clamped = False
        dm_new: Dict[str, float] = {}
        cand_scene = copy.deepcopy(base_scene)
        cand_dm = next(e for e in cand_scene["elements"] if str(e.get("id")) == selected_dm_id)
        cand_dm.setdefault("params", {})
        for k in _ZERNIKE_KEYS:
            if abs(jac[k]) > 0.5:
                raw_cmd = dm_old[k] - (net_before[k] / jac[k])
                if abs(raw_cmd) > max_stroke:
                    stroke_clamped = True
                cmd = float(np.clip(raw_cmd, -max_stroke, max_stroke))
            else:
                cmd = dm_old[k]
            if not math.isfinite(cmd):
                return {
                    "ok": False,
                    "converged": False,
                    "goal": canon_goal,
                    "error": f"Non-finite DM command generated for '{k}'.",
                    "scene": base_scene,
                    "trace": base_trace,
                }
            dm_new[k] = round(cmd, 5)
            cand_dm["params"][k] = dm_new[k]

        cand_trace = trace_scene(cand_scene, include_profile=True, include_mech=True)
        after_focus_hit = _hit_at_pass(cand_trace.get("hits") or [], selected_focus_id, pass_occ)
        after_focus_el = next(e for e in cand_scene["elements"] if str(e.get("id")) == selected_focus_id)
        if after_focus_hit is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": "Focusing optic pass missing after DM update.",
                "scene": base_scene,
                "trace": base_trace,
            }
        psf_after = render_focal_psf_preview(after_focus_hit, after_focus_el)
        s_before = float(psf_before["metrics"]["strehl"])
        s_after = float(psf_after["metrics"]["strehl"])
        wfe_before_w = float(psf_before["metrics"]["wfe_rms_waves"])
        wfe_after_w = float(psf_after["metrics"]["wfe_rms_waves"])
        safety_issues = _audit_optimizer_safety(base_trace, cand_trace, elements=cand_scene["elements"])
        if (
            not math.isfinite(s_after)
            or not math.isfinite(wfe_after_w)
            or s_after > 1.0001
            or s_after < s_before - 1e-6
            or wfe_after_w > wfe_before_w + 1e-4
            or safety_issues
        ):
            err_detail = "; ".join(safety_issues) if safety_issues else f"Strehl {s_before:.4f} -> {s_after:.4f}, WFE {wfe_before_w:.4f} -> {wfe_after_w:.4f} waves"
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fixed-pupil DM invariant/safety check failed ({err_detail}).",
                "scene": base_scene,
                "trace": base_trace,
            }

        converged = (s_after >= 0.98) and (wfe_after_w <= 0.05)
        msg = (
            f"Closed-loop DM ({base_dm_el.get('label', selected_dm_id)}) conjugated "
            f"{base_focus_el.get('label', selected_focus_id)} on fixed pupil: "
            f"Strehl {s_before:.4f} -> {s_after:.4f} "
            f"(RMS WFE {psf_before['metrics']['wfe_rms_nm']:.1f} -> {psf_after['metrics']['wfe_rms_nm']:.1f} nm)."
        )
        if stroke_clamped:
            msg += " (Actuator stroke saturated at +/-10 rad.)"

        return {
            "ok": True,
            "converged": bool(converged),
            "goal": canon_goal,
            "message": msg,
            "dm_id": selected_dm_id,
            "focus_id": selected_focus_id,
            "focus_pass_index": int(pass_occ),
            "parity_jacobian": {k: round(v, 3) for k, v in jac.items()},
            "dm_zernike_rad": dm_new,
            "stroke_clamped": bool(stroke_clamped),
            "before": {
                "strehl": s_before,
                "wfe_rms_waves": wfe_before_w,
                "wfe_rms_nm": psf_before["metrics"]["wfe_rms_nm"],
                "net_zernike": psf_before["metrics"]["net_zernike"],
            },
            "after": {
                "strehl": s_after,
                "wfe_rms_waves": wfe_after_w,
                "wfe_rms_nm": psf_after["metrics"]["wfe_rms_nm"],
                "pupil_energy_ratio": psf_after["metrics"]["pupil_energy_ratio"],
                "net_zernike": psf_after["metrics"]["net_zernike"],
            },
            "psf_after": psf_after,
            "scene": cand_scene,
            "trace": cand_trace,
        }

    # ------------------------------------------------------------------
    # GOAL 3: 2-Lens Relay Target Beam Diameter Auto-Tuner
    # ------------------------------------------------------------------
    if target_dia_mm is None:
        raise ValueError("target_dia_mm is required for goal='target_beam_diameter'.")
    try:
        tgt_dia = float(target_dia_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_dia_mm must be a finite number.") from exc
    if not math.isfinite(tgt_dia) or tgt_dia < 0.1 or tgt_dia > 500.0:
        raise ValueError("target_dia_mm must be finite and within 0.1..500.0 mm.")

    if detector_id is not None and str(detector_id) not in el_by_id:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": f"Requested detector '{detector_id}' not found in scene.",
            "scene": base_scene,
            "trace": base_trace,
        }

    main_lens_hits = [h for h in base_hits if h.get("branch") == "main" and h.get("type") == "lens" and h.get("status") != "BLOCKED"]
    unique_lenses: List[Dict[str, Any]] = []
    seen_lids: set[str] = set()
    for lh in main_lens_hits:
        lid = str(lh.get("element_id") or "")
        if lid and lid not in seen_lids:
            seen_lids.add(lid)
            unique_lenses.append(lh)

    if len(unique_lenses) < 2:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": "Target beam diameter optimizer requires at least two sequential lenses (L1, L2) on the main beam.",
            "scene": base_scene,
            "trace": base_trace,
        }

    h_l1, h_l2 = unique_lenses[0], unique_lenses[1]
    l1_id, l2_id = str(h_l1["element_id"]), str(h_l2["element_id"])
    l1_el, l2_el = el_by_id[l1_id], el_by_id[l2_id]

    main_segs = [s for s in base_segs if s.get("branch") == "main"]
    in_relay = False
    sep_old = 0.0
    dist_last_inter = 0.0
    u_into_l2: Optional[np.ndarray] = None
    seen_before_l2: set[str] = set()
    for s in main_segs:
        fid = str(s.get("from_id") or "")
        tid = str(s.get("to_id") or "")
        if not in_relay and fid:
            seen_before_l2.add(fid)
        if fid == l1_id:
            in_relay = True
        if in_relay:
            if fid:
                seen_before_l2.add(fid)
            seg_l = float(s.get("length_mm", 0.0))
            sep_old += seg_l
            if tid == l2_id:
                u_into_l2 = deg2vec(float(s.get("dir_deg", 0.0)))
                break
            dist_last_inter = sep_old

    if u_into_l2 is None or sep_old <= 1e-3:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": "Could not trace a contiguous main-beam path between L1 and L2.",
            "scene": base_scene,
            "trace": base_trace,
        }

    f1 = _f(l1_el.get("focal_length_mm") or (l1_el.get("params") or {}).get("efl_mm"), 100.0)
    f2_old = _f(l2_el.get("focal_length_mm") or (l2_el.get("params") or {}).get("efl_mm"), 200.0)
    if abs(f1) < 1e-3:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": "L1 focal length is zero or undefined.",
            "scene": base_scene,
            "trace": base_trace,
        }

    det_base = _pick_primary_detector(elements, base_hits, detector_id=detector_id)
    det_id = str(det_base.get("id") or "") if det_base else l2_id
    det_hit_before = _find_detector_hit(base_hits, det_id)
    if det_hit_before is None:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": f"Detector '{det_id}' is not hit by the baseline beam.",
            "scene": base_scene,
            "trace": base_trace,
        }

    dia_before = float(det_hit_before.get("beam_dia_mm", 0.0))
    err_before = abs(dia_before - tgt_dia)
    move_ids = _downstream_reachable_ids(base_segs, l2_id, exclude_ids=seen_before_l2)

    if err_before / max(tgt_dia, 1e-6) <= 1e-4:
        return {
            "ok": True,
            "converged": True,
            "goal": canon_goal,
            "message": f"Relay already matches target beam diameter ({dia_before:.3f} mm vs target {tgt_dia:g} mm).",
            "relay_ids": [l1_id, l2_id],
            "moved_ids": [],
            "detector_id": det_id,
            "f1_mm": round(f1, 3),
            "f2_before_mm": round(f2_old, 3),
            "f2_after_mm": round(f2_old, 3),
            "snap_efl": bool(snap_efl_bool),
            "before": {"beam_dia_mm": round(dia_before, 4), "separation_mm": round(sep_old, 3)},
            "after": {"beam_dia_mm": round(dia_before, 4), "separation_mm": round(sep_old, 3), "error_pct": 0.0},
            "scene": base_scene,
            "trace": base_trace,
        }

    min_sep = max(25.0, dist_last_inter + 20.0)
    d_lo, d_hi = _bounds_shift_interval(elements, move_ids, u_into_l2, width_mm, height_mm, edge_margin_mm=2.0)

    def _build_relay_scene(f2_val: float) -> Tuple[Optional[Dict[str, Any]], Optional[float], Optional[str]]:
        sep_n = f1 + f2_val
        if sep_n < min_sep:
            return None, None, (
                f"Required confocal separation f1+f2 = {sep_n:.1f} mm is below safe clearance {min_sep:.1f} mm."
            )
        d_sep = sep_n - sep_old
        if d_sep < d_lo or d_sep > d_hi:
            return None, None, (
                f"Required L2 shift ({d_sep:+.1f} mm for f2={f2_val:.1f} mm) exceeds "
                f"mount-safe table bounds [{d_lo:+.1f}, {d_hi:+.1f}] mm."
            )
        sc = copy.deepcopy(base_scene)
        dx = d_sep * float(u_into_l2[0])
        dy = d_sep * float(u_into_l2[1])
        f_str = f"{f2_val:g}" if abs(f2_val - round(f2_val)) < 1e-3 else f"{f2_val:.2f}"
        for el in sc.get("elements") or []:
            eid = str(el.get("id") or "")
            if eid in move_ids:
                el["x"] = round(_f(el.get("x"), 0.0) + dx, 4)
                el["y"] = round(_f(el.get("y"), 0.0) + dy, 4)
            if eid == l2_id:
                el["focal_length_mm"] = round(f2_val, 3)
                ep = el.get("params")
                if isinstance(ep, dict):
                    if ep.get("efl_mm") is not None:
                        ep["efl_mm"] = round(f2_val, 3)
                    ph = str(ep.get("part_hint") or "")
                    if ph:
                        ep["part_hint"] = re.sub(
                            r"(f\s*=\s*)[-+]?\d+(?:\.\d+)?(\s*mm)",
                            rf"\g<1>{f_str}\g<2>",
                            ph,
                            flags=re.I,
                        )
                lbl = str(el.get("label") or "")
                if lbl:
                    el["label"] = re.sub(r"\(f\s*=\s*[-+]?\d+(?:\.\d+)?\s*mm\)", f"(f={f_str} mm)", lbl, flags=re.I)
        return sc, sep_n, None

    def _eval_relay_f2(f2_val: float, full: bool = False) -> Tuple[Optional[float], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]]:
        sc, sep_n, b_err = _build_relay_scene(f2_val)
        if sc is None or sep_n is None:
            return None, None, None, b_err
        tr = trace_scene(sc, include_profile=full, include_mech=full)
        dh = _find_detector_hit(tr.get("hits") or [], det_id)
        if dh is None or dh.get("status") == "BLOCKED":
            return None, sc, tr, f"beam missed or blocked at '{det_id}' for f2={f2_val:.2f} mm"
        return float(dh.get("beam_dia_mm", 0.0)), sc, tr, None

    d_in = max(float(h_l1.get("beam_dia_mm", 0.0)), 1e-4)
    mag = tgt_dia / d_in
    f2_sign = -1.0 if (f1 > 0.0 and f2_old < 0.0) else 1.0
    f2_guess = f2_sign * abs(f1) * mag

    if snap_efl_bool:
        snap_info = snap_standard_efl(f2_guess)
        base_std = float(snap_info["nearest_mm"])
        idx_std = STANDARD_EFL_MM.index(abs(base_std)) if abs(base_std) in STANDARD_EFL_MM else 0
        cand_f2s = [f2_sign * STANDARD_EFL_MM[idx_std]]
        if idx_std > 0:
            cand_f2s.append(f2_sign * STANDARD_EFL_MM[idx_std - 1])
        if idx_std + 1 < len(STANDARD_EFL_MM):
            cand_f2s.append(f2_sign * STANDARD_EFL_MM[idx_std + 1])

        best_choice = None
        last_err = "no valid catalog EFL"
        for fc in cand_f2s:
            dia_c, sc_c, tr_c, err_c = _eval_relay_f2(fc, full=True)
            if dia_c is None or sc_c is None or tr_c is None:
                last_err = err_c or last_err
                continue
            s_iss = _audit_optimizer_safety(base_trace, tr_c, elements=sc_c["elements"])
            if s_iss:
                last_err = ", ".join(s_iss)
                continue
            e_abs = abs(dia_c - tgt_dia)
            if best_choice is None or e_abs < best_choice[0]:
                best_choice = (e_abs, fc, dia_c, sc_c, tr_c)

        if best_choice is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fail-closed abort: {last_err}.",
                "scene": base_scene,
                "trace": base_trace,
            }
        _, f2_new, dia_after, cand_scene, cand_trace = best_choice
    else:
        f2_cur = round(f2_guess, 3)
        dia_cur, sc_cur, tr_cur, err_cur = _eval_relay_f2(f2_cur, full=False)
        if dia_cur is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fail-closed abort: {err_cur}.",
                "scene": base_scene,
                "trace": base_trace,
            }
        best_f2, best_err = f2_cur, abs(dia_cur - tgt_dia)
        if best_err / max(tgt_dia, 1e-6) > 1e-3:
            f2_p = round(f2_cur * 1.02 if f2_cur != 0 else f2_cur + 5.0, 3)
            dia_p, _, _, _ = _eval_relay_f2(f2_p, full=False)
            if dia_p is None:
                f2_p = round(f2_cur * 0.98, 3)
                dia_p, _, _, _ = _eval_relay_f2(f2_p, full=False)
            if dia_p is not None and abs(dia_p - dia_cur) > 1e-7:
                if abs(dia_p - tgt_dia) < best_err:
                    best_f2, best_err = f2_p, abs(dia_p - tgt_dia)
                x0, y0 = f2_cur, dia_cur - tgt_dia
                x1, y1 = f2_p, dia_p - tgt_dia
                for _ in range(4):
                    if abs(y1 - y0) < 1e-9:
                        break
                    x2 = round(x1 - y1 * (x1 - x0) / (y1 - y0), 3)
                    if x2 * f2_sign <= 0.0 or abs(x2) < 5.0 or abs(x2) > 5000.0:
                        break
                    d2, _, _, _ = _eval_relay_f2(x2, full=False)
                    if d2 is None:
                        break
                    if abs(d2 - tgt_dia) < best_err:
                        best_f2, best_err = x2, abs(d2 - tgt_dia)
                    x0, y0 = x1, y1
                    x1, y1 = x2, d2 - tgt_dia
                    if abs(y1) / max(tgt_dia, 1e-6) < 5e-4:
                        break
        f2_new = best_f2
        dia_after, cand_scene, cand_trace, err_final = _eval_relay_f2(f2_new, full=True)
        if dia_after is None or cand_scene is None or cand_trace is None:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fail-closed abort: {err_final}.",
                "scene": base_scene,
                "trace": base_trace,
            }
        safety_reasons = _audit_optimizer_safety(base_trace, cand_trace, elements=cand_scene["elements"])
        if safety_reasons:
            return {
                "ok": False,
                "converged": False,
                "goal": canon_goal,
                "error": f"Fail-closed abort: {', '.join(safety_reasons)}.",
                "scene": base_scene,
                "trace": base_trace,
            }

    err_after = abs(dia_after - tgt_dia)
    err_pct = 100.0 * err_after / max(tgt_dia, 1e-6)
    sep_new = f1 + f2_new

    if err_after > err_before + 1e-4:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": (
                f"Fail-closed abort: relay retuning worsened beam diameter error "
                f"({dia_before:.3f} -> {dia_after:.3f} mm vs target {tgt_dia:g} mm)."
            ),
            "scene": base_scene,
            "trace": base_trace,
        }
    converged = err_pct <= (5.0 if snap_efl_bool else 2.0)
    if not snap_efl_bool and not converged:
        return {
            "ok": False,
            "converged": False,
            "goal": canon_goal,
            "error": (
                f"Fail-closed abort: relay could not converge within 2% of {tgt_dia:g} mm "
                f"(best achievable {dia_after:.3f} mm, error {err_pct:.2f}%)."
            ),
            "scene": base_scene,
            "trace": base_trace,
        }

    msg = (
        f"Relay ({l1_id} f1={f1:g} mm -> {l2_id} f2={f2_old:g} -> {f2_new:g} mm, "
        f"sep {sep_old:.1f} -> {sep_new:.1f} mm): output diameter "
        f"{dia_before:.2f} -> {dia_after:.2f} mm (target {tgt_dia:g} mm)."
    )
    if snap_efl_bool:
        msg += " [Snapped to catalog EFL]"

    return {
        "ok": True,
        "converged": bool(converged),
        "goal": canon_goal,
        "message": msg,
        "relay_ids": [l1_id, l2_id],
        "moved_ids": sorted(move_ids),
        "detector_id": det_id,
        "f1_mm": round(f1, 3),
        "f2_before_mm": round(f2_old, 3),
        "f2_after_mm": round(f2_new, 3),
        "snap_efl": bool(snap_efl_bool),
        "before": {"beam_dia_mm": round(dia_before, 4), "separation_mm": round(sep_old, 3)},
        "after": {"beam_dia_mm": round(dia_after, 4), "separation_mm": round(sep_new, 3), "error_pct": round(err_pct, 3)},
        "scene": cand_scene,
        "trace": cand_trace,
    }
