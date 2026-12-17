#!/usr/bin/env python3
"""
OptiBench CAD v1.0 — Standard Optical Bench Presets (presets.py)

Four universal, textbook optical-table layouts designed for laser optics,
ultrafast photonics, interferometry, and adaptive optics:
  1. 4f Spatial Filter & 2x Relay Telescope (800 nm)
  2. 90-deg OAP Ultrafast Focusing Beamline (800 nm, 100 mJ, 30 fs)
  3. Mach-Zehnder Interferometer (632.8 nm He-Ne)
  4. Adaptive Optics Closed-Loop Focusing Bench (635 nm)

All mirror normals are derived analytically via `compute_auto_aim_angle` so
every optical axis intersects downstream apertures cleanly with zero back-side
collisions.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

from physics_engine import compute_auto_aim_angle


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
                "label": "Spatial Filter Pinhole",
                "x": 675.0,
                "y": 400.0,
                "angle_deg": 0.0,
                "diameter_mm": 30.0,
                "clear_aperture_mm": 2.0,
                "thickness_mm": 3.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 10.0,
                "params": {
                    "part_hint": "Precision Pinhole / Fourier-Plane Spatial Filter",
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
            "High-peak-power ultrafast beamline (800 nm, 100 mJ, 30 fs, 2w = 24 mm) "
            "with a 2% diagnostic leak sampler and a 90-deg off-axis parabolic mirror "
            "(f = 250 mm) inside a vacuum target chamber, auditing mirror fluence and peak intensity."
        ),
        "table": {"width_mm": 1350.0, "height_mm": 650.0, "grid_mm": 25.0},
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
                "label": "2% Diagnostic Sampler",
                "x": 600.0,
                "y": 450.0,
                "angle_deg": round(ang_bs, 3),
                "diameter_mm": 76.2,
                "clear_aperture_mm": 68.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.6,
                "params": {
                    "R_pct": 2.0,
                    "T_pct": 98.0,
                    "part_hint": "Wedged Fused-Silica Beam Sampler (2% R / 98% T)",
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
                    "energy_mj": 0.01,
                    "pulse_fs": 1.0e9,
                    "w0_mm": 2.5,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 1000.0,
                    "part_hint": "Stabilized 632.8-nm CW He-Ne Laser (5 mm beam)",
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
    """Preset 4: Generic Closed-Loop Adaptive Optics Focusing Bench (635 nm)."""
    # SRC(100,150)->0 -> M1(300,150) -> DM(300,425) -> BS(600,425):
    #   10% R up -> SHWFS(600,175)
    #   90% T right -> CM_focus(950,425, f=350, angled to CAM_focus(950,150) or L_focus(800,425,f=300)->CAM_focus(1100,425))
    ang_m1 = compute_auto_aim_angle(0.0, 300.0, 150.0, 300.0, 425.0)
    ang_dm = compute_auto_aim_angle(90.0, 300.0, 425.0, 600.0, 425.0)
    ang_bs = compute_auto_aim_angle(0.0, 600.0, 425.0, 600.0, 175.0)

    return {
        "id": "adaptive_optics_focusing_635nm",
        "name": "Adaptive Optics Closed-Loop Focusing Bench (635 nm)",
        "description": (
            "Textbook closed-loop adaptive optics setup: collimated 635-nm diode laser "
            "corrected by a deformable mirror, sampled (10%) to a Shack-Hartmann wavefront "
            "sensor, and focused (f = 300 mm) onto a far-field Strehl diagnostic camera."
        ),
        "table": {"width_mm": 1250.0, "height_mm": 600.0, "grid_mm": 25.0},
        "elements": [
            {
                "id": "src_diode",
                "type": "laser_source",
                "label": "635-nm Collimated Diode",
                "x": 100.0,
                "y": 150.0,
                "angle_deg": 0.0,
                "diameter_mm": 38.0,
                "clear_aperture_mm": 22.0,
                "thickness_mm": 55.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 99.0,
                "params": {
                    "wavelength_nm": 635.0,
                    "energy_mj": 1.0e-5,
                    "pulse_fs": 1.0e9,
                    "w0_mm": 5.0,
                    "z0_mm": 0.0,
                    "m2": 1.05,
                    "rep_hz": 1000.0,
                    "part_hint": "635-nm Fiber-Collimated Diode Laser (2w = 10 mm)",
                },
            },
            {
                "id": "m1_ao",
                "type": "flat_mirror",
                "label": "M1 Input Mirror",
                "x": 300.0,
                "y": 150.0,
                "angle_deg": round(ang_m1, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 9.5,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "reflectivity_pct": 99.5,
                    "part_hint": "50.8-mm Protected-Silver Flat Mirror",
                },
            },
            {
                "id": "dm_main",
                "type": "deformable_mirror",
                "label": "Deformable Mirror (DM)",
                "x": 300.0,
                "y": 425.0,
                "angle_deg": round(ang_dm, 3),
                "diameter_mm": 50.0,
                "clear_aperture_mm": 44.0,
                "thickness_mm": 14.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.8,
                "params": {
                    "reflectivity_pct": 98.5,
                    "part_hint": "Continuous-Facesheet Piezo/Voice-Coil Deformable Mirror",
                },
            },
            {
                "id": "bs_wfs",
                "type": "beamsplitter",
                "label": "10:90 WFS Sampler",
                "x": 600.0,
                "y": 425.0,
                "angle_deg": round(ang_bs, 3),
                "diameter_mm": 50.8,
                "clear_aperture_mm": 45.0,
                "thickness_mm": 6.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 1.0,
                "params": {
                    "R_pct": 10.0,
                    "T_pct": 90.0,
                    "part_hint": "10:90 Plate Beamsplitter (Wavefront Sensor Pickoff)",
                },
            },
            {
                "id": "cam_shwfs",
                "type": "camera",
                "label": "Shack-Hartmann WFS",
                "x": 600.0,
                "y": 175.0,
                "angle_deg": 90.0,
                "diameter_mm": 36.0,
                "clear_aperture_mm": 24.0,
                "thickness_mm": 22.0,
                "focal_length_mm": None,
                "lidt_j_cm2": 0.1,
                "params": {
                    "role": "shwfs",
                    "part_hint": "Microlens-Array Shack-Hartmann Wavefront Sensor",
                },
            },
            {
                "id": "lens_focus",
                "type": "lens",
                "label": "Focusing Lens (f=300 mm)",
                "x": 825.0,
                "y": 425.0,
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
                "x": 1125.0,
                "y": 425.0,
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
        ],
    }


def list_presets() -> List[Dict[str, Any]]:
    """Return all standard textbook optical bench presets."""
    return [
        copy.deepcopy(_preset_4f_spatial_filter()),
        copy.deepcopy(_preset_oap_ultrafast_beamline()),
        copy.deepcopy(_preset_mach_zehnder()),
        copy.deepcopy(_preset_adaptive_optics_bench()),
    ]


def get_presets() -> List[Dict[str, Any]]:
    """Alias for `list_presets()`."""
    return list_presets()
