#!/usr/bin/env python3
"""
OptiBench CAD v1.7 — Standard Optical Bench Presets (presets.py)

Seven universal, textbook optical-table layouts designed for laser optics,
ultrafast photonics, interferometry, adaptive optics, pulse compression,
narrowband spectroscopy, and polarization isolation:
  1. 4f Spatial Filter & 2x Relay Telescope (800 nm)
  2. 90-deg OAP Ultrafast Focusing Beamline (800 nm, 100 mJ, 30 fs, vacuum)
  3. Mach-Zehnder Interferometer (632.8 nm CW He-Ne)
  4. Adaptive Optics Closed-Loop Focusing Bench (635 nm CW)
  5. Treacy Grating Compressor & Dispersion Audit Bench (800 nm, 30 fs)
  6. Annular Hole-Mirror, Prism & Etalon Diagnostic Bench (800 nm)
  7. Polarization Isolator (PBS + QWP) & D-Cut Pickoff Bench (800 nm)

All mirror normals are derived analytically via `compute_auto_aim_angle` so
every optical axis intersects downstream apertures cleanly with zero back-side
collisions.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List

from physics_engine import compute_auto_aim_angle, material_dispersion_props


def _preset_4f_spatial_filter() -> Dict[str, Any]:
    """Preset 1: 4f Spatial Filter & 2x Keplerian Relay Telescope (800 nm)."""
    # Beam: SRC(100,150)->dir 0 -> M1(300,150) -> M2(300,400) -> L1(475,400,f=200)
    #       -> Pinhole(675,400) -> L2(1075,400,f=400) -> CAM(1275,400)
    ang_m1 = compute_auto_aim_angle(0.0, 300.0, 150.0, 300.0, 400.0)
    ang_m2 = compute_auto_aim_angle(90.0, 300.0, 400.0, 475.0, 400.0)

    return {
        "id": "relay_4f_spatial_filter_800nm",
        "name": "4f Spatial Filter & 2x Relay Telescope (800 nm)",
        "description": (
            "Standard 2x Keplerian beam expander and spatial filter (f1 = 200 mm, "
            "f2 = 400 mm) folded by two 45-deg high-reflectivity dielectric mirrors, "
            "with a pinhole stop at the intermediate Fourier plane and an exit CMOS profiler."
        ),
        "table": {"width_mm": 1400.0, "height_mm": 600.0, "grid_mm": 25.0},
        "elements": [
            {
                "id": "src_ti_saph",
                "type": "laser_source",
                "label": "Collimated 800-nm Source",
                "x": 100.0,
                "y": 150.0,
                "angle_deg": 0.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 25.0,
                "thickness_mm": 60.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 800.0,
                    "energy_mj": 0.005,
                    "pulse_fs": 50.0,
                    "w0_mm": 4.0,
                    "z0_mm": 0.0,
                    "m2": 1.1,
                    "rep_hz": 1000.0,
                    "part_hint": "Collimated 800-nm Ti:Sapphire Laser Output (2w = 8 mm)",
                },
            },
            {
                "id": "m1_fold",
                "type": "flat_mirror",
                "label": "M1 Turning Mirror",
                "x": 300.0,
                "y": 150.0,
                "angle_deg": round(ang_m1, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "50.8-mm Broadband Dielectric HR Flat Mirror (45 deg)",
                },
            },
            {
                "id": "m2_fold",
                "type": "flat_mirror",
                "label": "M2 Alignment Mirror",
                "x": 300.0,
                "y": 400.0,
                "angle_deg": round(ang_m2, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "50.8-mm Broadband Dielectric HR Flat Mirror (45 deg)",
                },
            },
            {
                "id": "l1_input",
                "type": "lens",
                "label": "L1 Input Lens (f=200 mm)",
                "x": 475.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 8.0,
                "focal_length_mm": 200.0,
                "lidt_j_cm2": 2.0,
                "params": {
                    "transmission_pct": 99.2,
                    "defocus_rad": 0.25,
                    "astig_rad": 0.35,
                    "coma_rad": -0.20,
                    "spherical_rad": 0.30,
                    "part_hint": "50.8-mm AR-Coated Achromatic Doublet (f = 200 mm)",
                },
            },
            {
                "id": "pinhole_sf",
                "type": "aperture",
                "label": "Spatial Filter Pinhole (150 um)",
                "x": 675.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 30.0,
                "clear_aperture_mm": 0.15,
                "thickness_mm": 3.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 10.0,
                "params": {
                    "part_hint": "150-um Precision Pinhole / Fourier-Plane Spatial Filter",
                },
            },
            {
                "id": "l2_collim",
                "type": "lens",
                "label": "L2 Collimating Lens (f=400 mm)",
                "x": 1075.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 10.0,
                "focal_length_mm": 400.0,
                "lidt_j_cm2": 2.0,
                "params": {
                    "transmission_pct": 99.2,
                    "defocus_rad": 0.10,
                    "astig_rad": 0.20,
                    "coma_rad": -0.10,
                    "spherical_rad": 0.15,
                    "part_hint": "76.2-mm AR-Coated Achromatic Doublet (f = 400 mm)",
                },
            },
            {
                "id": "cam_exit",
                "type": "camera",
                "label": "Exit Beam Profiler CMOS",
                "x": 1275.0,
                "y": 400.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "role": "beam_profiler",
                    "part_hint": "12-bit Monochrome CMOS Beam Profiler (with ND stack)",
                },
            },
        ],
    }


def _preset_oap_ultrafast_beamline() -> Dict[str, Any]:
    """Preset 2: 90-deg OAP Ultrafast Target Chamber Beamline (800 nm, 100 mJ, 30 fs)."""
    # SRC(100,200)->0 -> M1(375,200) -> M2(375,450) -> BS_leak(600,450, 2% R up to CAM_diag(600,225))
    # -> Chamber(950,350) -> OAP(1025,450, f=250, 90 deg up) -> Target(1025,200)
    ang_m1 = compute_auto_aim_angle(0.0, 375.0, 200.0, 375.0, 450.0)
    ang_m2 = compute_auto_aim_angle(90.0, 375.0, 450.0, 600.0, 450.0)
    ang_bs = compute_auto_aim_angle(0.0, 600.0, 450.0, 600.0, 225.0)
    ang_oap = compute_auto_aim_angle(0.0, 1025.0, 450.0, 1025.0, 200.0)

    return {
        "id": "oap_ultrafast_focusing_800nm",
        "name": "90-deg OAP Ultrafast Focusing Beamline (800 nm, 100 mJ, 30 fs)",
        "description": (
            "High-peak-power vacuum ultrafast beamline (800 nm, 100 mJ, 30 fs, 2w = 20 mm) "
            "with a 50-um pellicle 2% diagnostic leak sampler and a 90-deg off-axis parabolic "
            "mirror (f = 250 mm) inside a vacuum target chamber, auditing fluence, B-integral, and peak intensity."
        ),
        "table": {"width_mm": 1350.0, "height_mm": 650.0, "grid_mm": 25.0, "ambient": "vacuum"},
        "elements": [
            {
                "id": "src_ultrafast",
                "type": "laser_source",
                "label": "Ultrafast Beam (100 mJ, 30 fs)",
                "x": 100.0,
                "y": 200.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.0,
                "clear_aperture_mm": 40.0,
                "thickness_mm": 65.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 800.0,
                    "energy_mj": 100.0,
                    "pulse_fs": 30.0,
                    "w0_mm": 10.0,
                    "z0_mm": 0.0,
                    "m2": 1.15,
                    "rep_hz": 10.0,
                    "part_hint": "CPA Ultrafast Laser Beam (800 nm, 100 mJ, 30 fs)",
                },
            },
            {
                "id": "m1_steer",
                "type": "flat_mirror",
                "label": "M1 Steering Mirror",
                "x": 375.0,
                "y": 200.0,
                "angle_deg": round(ang_m1, 3),
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 12.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "76.2-mm Low-GDD Ultrafast HR Mirror (LIDT 0.5 J/cm^2)",
                },
            },
            {
                "id": "m2_steer",
                "type": "flat_mirror",
                "label": "M2 Chamber-Entry Mirror",
                "x": 375.0,
                "y": 450.0,
                "angle_deg": round(ang_m2, 3),
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 12.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "76.2-mm Low-GDD Ultrafast HR Mirror (LIDT 0.5 J/cm^2)",
                },
            },
            {
                "id": "bs_sampler",
                "type": "beamsplitter",
                "label": "2% Pellicle Sampler (50 um)",
                "x": 600.0,
                "y": 450.0,
                "angle_deg": round(ang_bs, 3),
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 0.05,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.6,
                "params": {
                    "R_pct": 2.0,
                    "T_pct": 98.0,
                    "material": "fused_silica",
                    "part_hint": "50-um Ultrathin Fused-Silica Pellicle Sampler (2% R / 98% T, Low B-Integral)",
                },
            },
            {
                "id": "cam_nearfield",
                "type": "camera",
                "label": "Near-Field Diagnostic CMOS",
                "x": 600.0,
                "y": 225.0,
                "angle_deg": 90.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "beam_profiler",
                    "part_hint": "Near-Field Alignment & Energy Monitor Camera",
                },
            },
            {
                "id": "vac_chamber",
                "type": "chamber",
                "label": "Vacuum Target Chamber",
                "x": 1000.0,
                "y": 325.0,
                "angle_deg": 0.0,
                "diameter_mm": 420.0,
                "clear_aperture_mm": 400.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "width_mm": 440.0,
                    "height_mm": 420.0,
                    "part_hint": "High-Vacuum Experimental Target Chamber (10^-5 mbar)",
                },
            },
            {
                "id": "oap_focus",
                "type": "oap",
                "label": "90-deg OAP (f=250 mm)",
                "x": 1025.0,
                "y": 450.0,
                "angle_deg": round(ang_oap, 3),
                "diameter_mm": 76.2,
                "clear_aperture_mm": 70.0,
                "thickness_mm": 18.0,
                "focal_length_mm": 250.0,
                "lidt_j_cm2": 0.5,
                "params": {
                    "efl_mm": 250.0,
                    "oaa_deg": 90.0,
                    "deflect_sign": -1,
                    "defocus_rad": 0.15,
                    "astig_rad": 0.55,
                    "coma_rad": -0.45,
                    "spherical_rad": 0.20,
                    "part_hint": "76.2-mm Protected-Gold 90-deg OAP Mirror (EFL 250 mm)",
                },
            },
            {
                "id": "target_focus",
                "type": "target",
                "label": "Interaction Focus Plane",
                "x": 1025.0,
                "y": 200.0,
                "angle_deg": 90.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 35.0,
                "thickness_mm": 14.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 999.0,
                "params": {
                    "role": "main_focus",
                    "intentional_focus_target": True,
                    "part_hint": "3-Axis Motorized Focal Target / Knife-Edge Stage",
                },
            },
        ],
    }


def _preset_mach_zehnder() -> Dict[str, Any]:
    """Preset 3: Balanced Mach-Zehnder Interferometer (632.8 nm He-Ne)."""
    # SRC(100,400)->0 -> BS1(300,400):
    #   Reflected arm (up): BS1(300,400) -> M_top(300,150) -> BS2(800,150) -> CAM_dark(1025,150)
    #   Transmitted arm (right): BS1(300,400) -> M_bot(800,400) -> BS2(800,150) -> CAM_bright(800,50)
    ang_bs1 = compute_auto_aim_angle(0.0, 300.0, 400.0, 300.0, 150.0)
    ang_mtop = compute_auto_aim_angle(-90.0, 300.0, 150.0, 800.0, 150.0)
    ang_mbot = compute_auto_aim_angle(0.0, 800.0, 400.0, 800.0, 150.0)
    ang_bs2 = compute_auto_aim_angle(0.0, 800.0, 150.0, 800.0, 50.0)

    return {
        "id": "mach_zehnder_interferometer_633nm",
        "name": "Mach-Zehnder Interferometer (632.8 nm He-Ne)",
        "description": (
            "Path-length-matched Mach-Zehnder interferometer with two 50:50 plate "
            "beamsplitters, two 45-deg folding mirrors, a phase-sample window in the "
            "upper arm, and complementary output cameras."
        ),
        "table": {"width_mm": 1200.0, "height_mm": 550.0, "grid_mm": 25.0},
        "elements": [
            {
                "id": "src_hene",
                "type": "laser_source",
                "label": "He-Ne 632.8-nm Laser",
                "x": 100.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 38.0,
                "clear_aperture_mm": 20.0,
                "thickness_mm": 55.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 632.8,
                    "cw": True,
                    "power_mw": 5.0,
                    "energy_mj": 0.0,
                    "pulse_fs": 1.0e9,
                    "w0_mm": 2.5,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 0.0,
                    "part_hint": "Stabilized 632.8-nm CW He-Ne Laser (5 mW, 5 mm beam)",
                },
            },
            {
                "id": "bs1_split",
                "type": "beamsplitter",
                "label": "BS1 (50:50 Input)",
                "x": 300.0,
                "y": 400.0,
                "angle_deg": round(ang_bs1, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "R_pct": 50.0,
                    "T_pct": 50.0,
                    "part_hint": "50.8-mm 50:50 Non-Polarizing Plate Beamsplitter",
                },
            },
            {
                "id": "m_upper",
                "type": "flat_mirror",
                "label": "M1 Upper Arm Mirror",
                "x": 300.0,
                "y": 150.0,
                "angle_deg": round(ang_mtop, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm lambda/10 Flat Turning Mirror",
                },
            },
            {
                "id": "flt_sample",
                "type": "filter",
                "label": "Phase Sample / Cell",
                "x": 550.0,
                "y": 150.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 42.0,
                "thickness_mm": 8.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 2.0,
                "params": {
                    "fwhm_nm": 10.0,
                    "transmission_pct": 98.0,
                    "part_hint": "Optical Test Sample / Phase Plate",
                },
            },
            {
                "id": "m_lower",
                "type": "flat_mirror",
                "label": "M2 Lower Reference Mirror",
                "x": 800.0,
                "y": 400.0,
                "angle_deg": round(ang_mbot, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm Piezo-Mounted Reference Flat Mirror",
                },
            },
            {
                "id": "bs2_combine",
                "type": "beamsplitter",
                "label": "BS2 (50:50 Combiner)",
                "x": 800.0,
                "y": 150.0,
                "angle_deg": round(ang_bs2, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "R_pct": 50.0,
                    "T_pct": 50.0,
                    "part_hint": "50.8-mm 50:50 Non-Polarizing Plate Beamsplitter",
                },
            },
            {
                "id": "cam_port_a",
                "type": "camera",
                "label": "Interferogram Camera A",
                "x": 1050.0,
                "y": 150.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "interferometer",
                    "part_hint": "12-bit Monochrome CMOS Camera (Port A)",
                },
            },
            {
                "id": "cam_port_b",
                "type": "camera",
                "label": "Complementary Port B",
                "x": 800.0,
                "y": 50.0,
                "angle_deg": 90.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "interferometer",
                    "part_hint": "12-bit Monochrome CMOS Camera (Port B)",
                },
            },
        ],
    }


def _preset_adaptive_optics_bench() -> Dict[str, Any]:
    """Preset 4: Textbook Near-Normal Closed-Loop Adaptive Optics Focusing Bench (635 nm)."""
    # 2-mirror input steering pair (M1+M2 for independent position & pointing beam walking)
    # -> near-normal DM (AOI = 7.76 deg <= 10 deg, 72.9% CA fill) -> 10:90 BS:
    #   Main (90% T): L_focus(800,375, f=300) -> CAM_focus(1100,375)
    #   WFS (10% R): 2:1 4f pupil relay L_wfs1(300,300, f=250, d1=250) -> M2_wfs(300,100)
    #                -> L_wfs2(475,100, f=125, sep=375) -> SHWFS(600,100, d2=125, 6.5 mm conj. pupil)
    ang_m1 = compute_auto_aim_angle(0.0, 575.0, 600.0, 575.0, 500.0)
    ang_m2 = compute_auto_aim_angle(-90.0, 575.0, 500.0, 125.0, 375.0)
    dir_m2_dm = math.degrees(math.atan2(375.0 - 500.0, 125.0 - 575.0))
    ang_dm = compute_auto_aim_angle(dir_m2_dm, 125.0, 375.0, 300.0, 375.0)
    ang_bs = compute_auto_aim_angle(0.0, 300.0, 375.0, 300.0, 300.0)
    ang_m2w = compute_auto_aim_angle(-90.0, 300.0, 100.0, 475.0, 100.0)

    return {
        "id": "adaptive_optics_focusing_635nm",
        "name": "Adaptive Optics Closed-Loop Focusing Bench (635 nm)",
        "description": (
            "Textbook closed-loop adaptive optics bench: a 13-mm collimated 635-nm diode beam "
            "enters via a 2-mirror steering pair (M1+M2 for independent position/angle beam "
            "walking) onto a near-normal deformable mirror (7.8-deg AOI, 73% CA fill), splits "
            "10% through a 2:1 4f pupil relay (f=250/125 mm) to a DM-conjugate Shack-Hartmann "
            "WFS, and focuses 90% (f=300 mm) onto a far-field Strehl camera."
        ),
        "table": {"width_mm": 1250.0, "height_mm": 675.0, "grid_mm": 25.0},
        "elements": [
            {
                "id": "src_diode",
                "type": "laser_source",
                "label": "635-nm Collimated Diode",
                "x": 100.0,
                "y": 600.0,
                "angle_deg": 0.0,
                "diameter_mm": 38.0,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 55.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 635.0,
                    "cw": True,
                    "power_mw": 1.2,
                    "energy_mj": 0.0,
                    "pulse_fs": 1.0e9,
                    "w0_mm": 6.5,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 0.0,
                    "part_hint": "635-nm Fiber-Collimated CW Diode Laser (1.2 mW, 2w = 13 mm)",
                },
            },
            {
                "id": "m1_ao",
                "type": "flat_mirror",
                "label": "M1 Input Steering Mirror",
                "x": 575.0,
                "y": 600.0,
                "angle_deg": round(ang_m1, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm Protected-Silver Kinematic Steering Mirror 1 (Near-Field)",
                },
            },
            {
                "id": "m2_ao",
                "type": "flat_mirror",
                "label": "M2 Input Steering Mirror",
                "x": 575.0,
                "y": 500.0,
                "angle_deg": round(ang_m2, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm Protected-Silver Kinematic Steering Mirror 2 (Far-Field)",
                },
            },
            {
                "id": "dm_main",
                "type": "deformable_mirror",
                "label": "Deformable Mirror (DM, 7.8°)",
                "x": 125.0,
                "y": 375.0,
                "angle_deg": round(ang_dm, 3),
                "diameter_mm": 25.4,
                "clear_aperture_mm": 18.0,
                "thickness_mm": 14.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.8,
                "params": {
                    "reflectivity_pct": 98.5,
                    "defocus_rad": 0.0,
                    "astig_rad": 0.0,
                    "astig45_rad": 0.0,
                    "coma_rad": 0.0,
                    "spherical_rad": 0.0,
                    "part_hint": "18-mm Clear-Aperture Continuous-Facesheet Piezo DM (Near-Normal AOI)",
                },
            },
            {
                "id": "bs_wfs",
                "type": "beamsplitter",
                "label": "10:90 WFS Sampler",
                "x": 300.0,
                "y": 375.0,
                "angle_deg": round(ang_bs, 3),
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "R_pct": 10.0,
                    "T_pct": 90.0,
                    "part_hint": "38.1-mm 10:90 Plate Beamsplitter (WFS Pupil Pickoff)",
                },
            },
            {
                "id": "lens_focus",
                "type": "lens",
                "label": "Focusing Lens (f=300 mm)",
                "x": 800.0,
                "y": 375.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 8.0,
                "focal_length_mm": 300.0,
                "lidt_j_cm2": 1.5,
                "params": {
                    "transmission_pct": 99.2,
                    "defocus_rad": 0.40,
                    "astig_rad": 0.60,
                    "coma_rad": -0.35,
                    "spherical_rad": 0.25,
                    "part_hint": "50.8-mm Achromatic Focusing Lens (f = 300 mm)",
                },
            },
            {
                "id": "cam_focal",
                "type": "camera",
                "label": "Far-Field Focus CMOS",
                "x": 1100.0,
                "y": 375.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "main_focus",
                    "part_hint": "12-bit Focal-Spot Strehl Diagnostic Camera",
                },
            },
            {
                "id": "l_wfs1",
                "type": "lens",
                "label": "WFS Relay L1 (f=250 mm)",
                "x": 300.0,
                "y": 300.0,
                "angle_deg": -90.0,
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 6.0,
                "focal_length_mm": 250.0,
                "lidt_j_cm2": 1.5,
                "params": {
                    "transmission_pct": 99.2,
                    "part_hint": "38.1-mm Achromatic Pupil-Relay Lens 1 (f = 250 mm, d1 = f1 from DM)",
                },
            },
            {
                "id": "m2_wfs",
                "type": "flat_mirror",
                "label": "M2 WFS Relay Fold",
                "x": 300.0,
                "y": 100.0,
                "angle_deg": round(ang_m2w, 3),
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "38.1-mm Protected-Silver WFS Relay Folding Mirror",
                },
            },
            {
                "id": "l_wfs2",
                "type": "lens",
                "label": "WFS Relay L2 (f=125 mm)",
                "x": 475.0,
                "y": 100.0,
                "angle_deg": 0.0,
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 6.0,
                "focal_length_mm": 125.0,
                "lidt_j_cm2": 1.5,
                "params": {
                    "transmission_pct": 99.2,
                    "part_hint": "38.1-mm Achromatic Pupil-Relay Lens 2 (f = 125 mm, 2:1 Demagnification)",
                },
            },
            {
                "id": "cam_shwfs",
                "type": "camera",
                "label": "Shack-Hartmann WFS (Conj.)",
                "x": 600.0,
                "y": 100.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "shwfs",
                    "part_hint": "DM-Conjugate Shack-Hartmann Wavefront Sensor (6.5 mm Pupil)",
                },
            },
        ],
    }


def _preset_grating_compressor() -> Dict[str, Any]:
    """Preset 5: Treacy Grating-Pair Ultrafast Compressor & Dispersion Audit Bench (800 nm)."""
    # 2-mirror input steering pair: SRC(75,425)->0 -> M1(175,425)->-90 -> M2(175,150)->0
    # -> Win_FS(325,150) -> G1(600,150, angle=135, 1200 l/mm, m=+1 -> 149.649 deg)
    # -> G2 at slant L=260 mm along 149.649 deg -> (375.6, 281.4), angle=-45, m=+1 -> exits at 0.000 deg!
    ang_m1c = compute_auto_aim_angle(0.0, 175.0, 425.0, 175.0, 150.0)
    ang_m2c = compute_auto_aim_angle(-90.0, 175.0, 150.0, 325.0, 150.0)
    # Exact grating equation at G1 (1200 l/mm, 800 nm, m=+1, angle=135 deg -> alpha=45 deg)
    sin_b_exact = (800.0 / (1.0e6 / 1200.0)) - math.sin(math.radians(45.0))
    dir_12_rad = math.radians(135.0) + math.asin(sin_b_exact)
    l_slant = 260.0
    g2_x = round(600.0 + l_slant * math.cos(dir_12_rad), 4)
    g2_y = round(150.0 + l_slant * math.sin(dir_12_rad), 4)

    return {
        "id": "grating_compressor_dispersion_800nm",
        "name": "Grating Compressor & Dispersion Audit Bench (800 nm, 30 fs)",
        "description": (
            "Ultrafast chirped-pulse compression bench in vacuum: positively chirped 800-nm pulse "
            "(+362,000 fs^2, 33.5 ps) is aligned via a 2-mirror steering pair (M1+M2) through a "
            "15-mm Fused Silica dispersion window into a parallel 1200 l/mm Treacy grating pair "
            "delivering negative GDD (-362,650 fs^2) to recompress near 30 fs before focusing."
        ),
        "table": {"width_mm": 1250.0, "height_mm": 500.0, "grid_mm": 25.0, "ambient": "vacuum"},
        "elements": [
            {
                "id": "src_cpa",
                "type": "laser_source",
                "label": "Chirped 800-nm Ultrafast Source",
                "x": 75.0,
                "y": 425.0,
                "angle_deg": 0.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 25.0,
                "thickness_mm": 60.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 800.0,
                    "energy_mj": 0.5,
                    "pulse_fs": 30.0,
                    "w0_mm": 4.0,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 1000.0,
                    "initial_gdd_fs2": 362000.0,
                    "part_hint": "Positively Chirped 800-nm CPA Output (30 fs TL, +362,000 fs^2)",
                },
            },
            {
                "id": "m1_comp",
                "type": "flat_mirror",
                "label": "M1 Input Steering Mirror",
                "x": 175.0,
                "y": 425.0,
                "angle_deg": round(ang_m1c, 3),
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "38.1-mm Low-GDD Broadband HR Steering Mirror 1 (Near-Field)",
                },
            },
            {
                "id": "m2_comp",
                "type": "flat_mirror",
                "label": "M2 Input Steering Mirror",
                "x": 175.0,
                "y": 150.0,
                "angle_deg": round(ang_m2c, 3),
                "diameter_mm": 38.1,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "38.1-mm Low-GDD Broadband HR Steering Mirror 2 (Far-Field)",
                },
            },
            {
                "id": "win_fs",
                "type": "filter",
                "label": "Fused Silica Window (15 mm)",
                "x": 325.0,
                "y": 150.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 15.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 2.0,
                "params": {
                    "material": "fused_silica",
                    "transmission_pct": 99.2,
                    "part_hint": "15-mm Thick UVFS Dispersion / Vacuum Window",
                },
            },
            {
                "id": "g1_comp",
                "type": "grating",
                "label": "G1 Compressor Grating (1200 l/mm)",
                "x": 600.0,
                "y": 150.0,
                "angle_deg": 135.0,
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 12.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.6,
                "params": {
                    "groove_density_lpmm": 1200.0,
                    "order": 1,
                    "reflectivity_pct": 92.0,
                    "part_hint": "1200 l/mm Gold/Dielectric Reflective Compressor Grating",
                },
            },
            {
                "id": "g2_comp",
                "type": "grating",
                "label": "G2 Parallel Grating (1200 l/mm)",
                "x": g2_x,
                "y": g2_y,
                "angle_deg": -45.0,
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 12.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.6,
                "params": {
                    "groove_density_lpmm": 1200.0,
                    "order": 1,
                    "reflectivity_pct": 92.0,
                    "part_hint": "1200 l/mm Parallel Matched Compressor Grating",
                },
            },
            {
                "id": "l_comp_foc",
                "type": "lens",
                "label": "Focusing Lens (f=300 mm)",
                "x": 750.0,
                "y": g2_y,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 6.0,
                "focal_length_mm": 300.0,
                "lidt_j_cm2": 2.0,
                "params": {
                    "material": "caf2",
                    "transmission_pct": 99.0,
                    "defocus_rad": 0.15,
                    "astig_rad": 0.20,
                    "coma_rad": -0.10,
                    "spherical_rad": 0.15,
                    "part_hint": "50.8-mm Low-Dispersion CaF2 Focusing Lens (f = 300 mm)",
                },
            },
            {
                "id": "cam_comp",
                "type": "target",
                "label": "Compressed Focus Target",
                "x": 1050.0,
                "y": g2_y,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 5.0,
                "params": {
                    "role": "main_focus",
                    "intentional_focus_target": True,
                    "part_hint": "Compressed Ultrafast Interaction Focus / Autocorrelator Target",
                },
            },
        ],
    }


def _preset_hole_mirror_etalon_prism() -> Dict[str, Any]:
    """Preset 6: Annular Hole-Mirror, Narrowband Etalon & Dispersive Prism Bench (800 nm)."""
    ang_hm = compute_auto_aim_angle(0.0, 325.0, 175.0, 325.0, 375.0)
    ang_m2 = compute_auto_aim_angle(90.0, 325.0, 375.0, 525.0, 375.0)
    n_fs = material_dispersion_props("fused_silica", 800.0)["n"]
    delta_rad = 2.0 * math.asin(n_fs * math.sin(math.radians(30.0))) - math.radians(60.0)
    out_dir_rad = -delta_rad  # deflect_sign = -1 deflects upward (-y)
    cam_dist = 275.0
    cam_spec_x = round(750.0 + cam_dist * math.cos(out_dir_rad), 2)
    cam_spec_y = round(375.0 + cam_dist * math.sin(out_dir_rad), 2)
    cam_spec_ang = round(math.degrees(out_dir_rad) + 180.0, 2)

    return {
        "id": "annular_hole_mirror_etalon_800nm",
        "name": "Annular Hole-Mirror, Prism & Etalon Diagnostic Bench (800 nm)",
        "description": (
            "Demonstrates an annular central-hole beam splitter mirror sending the central core "
            "to an on-axis monitor while steering the outer annulus through a 75-um Fabry-Perot "
            "solid etalon and 60-deg Fused Silica dispersing prism onto a spectral camera."
        ),
        "table": {"width_mm": 1200.0, "height_mm": 525.0, "grid_mm": 25.0},
        "elements": [
            {
                "id": "src_ann",
                "type": "laser_source",
                "label": "800-nm Broadband Source (Ø16 mm)",
                "x": 100.0,
                "y": 175.0,
                "angle_deg": 0.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 25.0,
                "thickness_mm": 60.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 800.0,
                    "energy_mj": 0.2,
                    "pulse_fs": 100.0,
                    "w0_mm": 8.0,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 1000.0,
                    "part_hint": "Collimated 800-nm Broadband Laser (2w = 16 mm)",
                },
            },
            {
                "id": "hm_split",
                "type": "hole_mirror",
                "label": "Annular Hole Mirror (Ø10 mm hole)",
                "x": 325.0,
                "y": 175.0,
                "angle_deg": round(ang_hm, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "hole_dia_mm": 10.0,
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm HR Mirror with Central 10-mm Through-Hole",
                },
            },
            {
                "id": "cam_core",
                "type": "camera",
                "label": "Central Core Monitor CMOS",
                "x": 625.0,
                "y": 175.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "role": "beam_profiler",
                    "part_hint": "On-Axis Core Transmission Diagnostic Camera",
                },
            },
            {
                "id": "m2_ann",
                "type": "flat_mirror",
                "label": "M2 Fold Mirror",
                "x": 325.0,
                "y": 375.0,
                "angle_deg": round(ang_m2, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "50.8-mm Broadband HR Turning Mirror",
                },
            },
            {
                "id": "et_fp",
                "type": "etalon",
                "label": "Solid Fabry-Perot Etalon (75 um)",
                "x": 525.0,
                "y": 375.0,
                "angle_deg": 0.0,
                "diameter_mm": 38.1,
                "clear_aperture_mm": 32.0,
                "thickness_mm": 4.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "thickness_um": 75.0,
                    "n_eff": 1.46,
                    "reflectivity_pct": 92.0,
                    "transmission_pct": 85.0,
                    "material": "fused_silica",
                    "part_hint": "75-um Solid Fused-Silica Fabry-Perot Etalon (F ~ 38)",
                },
            },
            {
                "id": "pr_disp",
                "type": "prism",
                "label": "60-deg UVFS Dispersing Prism",
                "x": 750.0,
                "y": 375.0,
                "angle_deg": 0.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 34.0,
                "thickness_mm": 20.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 2.0,
                "params": {
                    "apex_deg": 60.0,
                    "material": "fused_silica",
                    "deflect_sign": -1,
                    "transmission_pct": 98.0,
                    "part_hint": "Equilateral 60-deg Fused-Silica Dispersing Prism",
                },
            },
            {
                "id": "cam_spec",
                "type": "camera",
                "label": "Dispersed Spectrum CMOS",
                "x": cam_spec_x,
                "y": cam_spec_y,
                "angle_deg": cam_spec_ang,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "role": "beam_profiler",
                    "part_hint": "Spectral / Angular Dispersion Diagnostic Camera",
                },
            },
        ],
    }


def _preset_pbs_qwp_isolator_dcut_bench() -> Dict[str, Any]:
    """Preset 7: Polarization Isolator (PBS + QWP) & D-Cut Pickoff Diagnostic Bench (800 nm)."""
    # 2-mirror input steering pair: SRC(75,400)->0 -> M1(175,400)->-90 -> M2(175,175)->0
    # -> PBS(350,175) transmits P -> QWP@45(525,175) -> Retro Mirror(775,175)
    # -> returns through QWP@45 as pure S -> PBS reflects S down to D-Mirror(350,350)
    # -> Lens(600,350, f=200) -> Camera(800,350, 5.5 um pixel Nyquist check)
    ang_m1i = compute_auto_aim_angle(0.0, 175.0, 400.0, 175.0, 175.0)
    ang_m2i = compute_auto_aim_angle(-90.0, 175.0, 175.0, 350.0, 175.0)
    ang_dmir = compute_auto_aim_angle(90.0, 350.0, 350.0, 600.0, 350.0)
    return {
        "id": "pbs_qwp_isolator_dcut_800nm",
        "name": "Polarization Isolator (PBS + QWP) & D-Cut Pickoff (800 nm)",
        "description": (
            "Double-pass polarization optical isolator aligned via a 2-mirror input steering pair "
            "(P-pol -> M1/M2 -> PBS -> QWP at 45 deg -> normal retro-mirror -> QWP -> S-pol "
            "reflected 99.5% into diagnostic port), followed by a sharp-edge D-cut pickoff mirror, "
            "f=200 mm lens, and Nyquist-audited CMOS camera."
        ),
        "table": {
            "width_mm": 1050.0,
            "height_mm": 500.0,
            "grid_mm": 25.0,
            "hotspot_factor": 1.0,
            "lidt_mode": "1-on-1",
        },
        "elements": [
            {
                "id": "src_pol",
                "type": "laser_source",
                "label": "P-Polarized 800-nm Source",
                "x": 75.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 40.0,
                "clear_aperture_mm": 25.0,
                "thickness_mm": 60.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 800.0,
                    "energy_mj": 0.001,
                    "pulse_fs": 100.0,
                    "w0_mm": 2.5,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 1000.0,
                    "polarization": "P",
                    "part_hint": "P-Polarized Ultrafast Seed Source (1 uJ, 100 fs, 2w = 5 mm)",
                },
            },
            {
                "id": "m1_iso",
                "type": "flat_mirror",
                "label": "M1 Input Steering Mirror",
                "x": 175.0,
                "y": 400.0,
                "angle_deg": round(ang_m1i, 3),
                "diameter_mm": 25.4,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "25.4-mm Broadband HR Kinematic Steering Mirror 1 (Near-Field)",
                },
            },
            {
                "id": "m2_iso",
                "type": "flat_mirror",
                "label": "M2 Input Steering Mirror",
                "x": 175.0,
                "y": 175.0,
                "angle_deg": round(ang_m2i, 3),
                "diameter_mm": 25.4,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "25.4-mm Broadband HR Kinematic Steering Mirror 2 (Far-Field)",
                },
            },
            {
                "id": "pbs_iso",
                "type": "pbs",
                "label": "PBS Cube (1000:1)",
                "x": 350.0,
                "y": 175.0,
                "angle_deg": -135.0,
                "diameter_mm": 25.4,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 25.4,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "T_p_pct": 98.0,
                    "R_s_pct": 99.5,
                    "extinction_ratio": 1000.0,
                    "material": "bk7",
                    "part_hint": "25.4-mm Broadband Polarizing Beamsplitter Cube (Tp=98%, Rs=99.5%)",
                },
            },
            {
                "id": "qwp_45",
                "type": "waveplate",
                "label": "Zero-Order QWP (45 deg)",
                "x": 525.0,
                "y": 175.0,
                "angle_deg": 0.0,
                "diameter_mm": 25.4,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 2.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 2.0,
                "params": {
                    "retarder": "qwp",
                    "fast_axis_deg": 45.0,
                    "transmission_pct": 99.5,
                    "material": "fused_silica",
                    "part_hint": "Zero-Order Quarter-Wave Plate (Fast Axis 45 deg)",
                },
            },
            {
                "id": "m_retro",
                "type": "flat_mirror",
                "label": "Retro-Reflection Mirror",
                "x": 775.0,
                "y": 175.0,
                "angle_deg": 180.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.8,
                    "part_hint": "50.8-mm Normal-Incidence Retro-Reflection HR Mirror",
                },
            },
            {
                "id": "dmir_pick",
                "type": "d_mirror",
                "label": "D-Cut Pickoff Mirror",
                "x": 350.0,
                "y": 350.0,
                "angle_deg": round(ang_dmir, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 25.4,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "cut_fraction": 0.5,
                    "cut_side": 1,
                    "part_hint": "50.8-mm Sharp-Edge D-Shaped Pickoff Mirror",
                },
            },
            {
                "id": "l_diag",
                "type": "lens",
                "label": "Diagnostic Lens (f=200 mm)",
                "x": 600.0,
                "y": 350.0,
                "angle_deg": 0.0,
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 6.0,
                "focal_length_mm": 200.0,
                "lidt_j_cm2": 2.0,
                "params": {
                    "transmission_pct": 99.2,
                    "material": "fused_silica",
                    "ar_reflectivity_pct": 0.5,
                    "defocus_rad": 0.0,
                    "astig_rad": 0.15,
                    "coma_rad": -0.10,
                    "spherical_rad": 0.10,
                    "part_hint": "50.8-mm AR-Coated Focusing Lens (f = 200 mm)",
                },
            },
            {
                "id": "cam_iso",
                "type": "camera",
                "label": "Isolated Port CMOS (5.5 um)",
                "x": 800.0,
                "y": 350.0,
                "angle_deg": 180.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.5,
                "params": {
                    "pixel_um": 5.5,
                    "role": "beam_profiler",
                    "part_hint": "Scientific CMOS Focal-Spot Profiler (5.5-um Pixel Pitch)",
                },
            },
        ],
    }


def list_presets() -> List[Dict[str, Any]]:
    """Return all standard textbook optical bench presets."""
    return [
        copy.deepcopy(_preset_4f_spatial_filter()),
        copy.deepcopy(_preset_oap_ultrafast_beamline()),
        copy.deepcopy(_preset_mach_zehnder()),
        copy.deepcopy(_preset_adaptive_optics_bench()),
        copy.deepcopy(_preset_grating_compressor()),
        copy.deepcopy(_preset_hole_mirror_etalon_prism()),
        copy.deepcopy(_preset_pbs_qwp_isolator_dcut_bench()),
    ]


def get_presets() -> List[Dict[str, Any]]:
    """Alias for `list_presets()`."""
    return list_presets()
