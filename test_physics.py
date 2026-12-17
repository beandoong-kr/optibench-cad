#!/usr/bin/env python3
"""Unit tests for OptiBench CAD optical physics engine and standard presets."""

from __future__ import annotations

import base64
import math
import unittest

import numpy as np

import physics_engine as pe
import presets


class TestOptiBenchPhysics(unittest.TestCase):
    def test_exact_reflection_law_and_auto_aim(self) -> None:
        # Incoming +x ray hits mirror at (300, 150), aimed to (300, 400) (+90 deg)
        ang = pe.compute_auto_aim_angle(0.0, 300.0, 150.0, 300.0, 400.0)
        scene = {
            "name": "Reflection Law Test",
            "table": {"width_mm": 600.0, "height_mm": 600.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Source",
                    "x": 100.0,
                    "y": 150.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 1.0, "pulse_fs": 50.0, "w0_mm": 3.0, "m2": 1.0},
                },
                {
                    "id": "m1",
                    "type": "flat_mirror",
                    "label": "M1",
                    "x": 300.0,
                    "y": 150.0,
                    "angle_deg": ang,
                    "diameter_mm": 50.8,
                    "clear_aperture_mm": 45.0,
                    "thickness_mm": 9.5,
                    "lidt_j_cm2": 1.0,
                    "params": {"reflectivity_pct": 99.8},
                },
                {
                    "id": "cam",
                    "type": "camera",
                    "label": "Cam",
                    "x": 300.0,
                    "y": 400.0,
                    "angle_deg": -90.0,
                    "diameter_mm": 36.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 20.0,
                    "lidt_j_cm2": 1.0,
                    "params": {"role": "beam_profiler"},
                },
            ],
        }
        res = pe.trace_scene(scene)
        m1_hit = next(h for h in res["hits"] if h["element_id"] == "m1")
        cam_hit = next(h for h in res["hits"] if h["element_id"] == "cam")
        self.assertAlmostEqual(m1_hit["inc_angle_deg"], 45.0, places=6)
        self.assertEqual(m1_hit["status"], "OK")
        self.assertAlmostEqual(cam_hit["x"], 300.0, places=3)
        self.assertAlmostEqual(cam_hit["y"], 400.0, places=3)

    def test_opaque_rear_mirror_blocking(self) -> None:
        # Mirror normal points +x (0 deg), same direction as incoming +x ray -> back-side hit!
        scene = {
            "name": "Opaque Rear Blocking Test",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Source",
                    "x": 100.0,
                    "y": 200.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 1.0, "pulse_fs": 50.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "m_back",
                    "type": "flat_mirror",
                    "label": "Reversed Mirror",
                    "x": 300.0,
                    "y": 200.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 50.8,
                    "clear_aperture_mm": 45.0,
                    "thickness_mm": 9.5,
                    "lidt_j_cm2": 1.0,
                    "params": {},
                },
                {
                    "id": "cam_behind",
                    "type": "camera",
                    "label": "Behind Camera",
                    "x": 500.0,
                    "y": 200.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 36.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 20.0,
                    "lidt_j_cm2": 1.0,
                    "params": {},
                },
            ],
        }
        res = pe.trace_scene(scene)
        self.assertEqual(res["summary"]["blocked_count"], 1)
        hit_ids = [h["element_id"] for h in res["hits"]]
        self.assertIn("m_back", hit_ids)
        self.assertNotIn("cam_behind", hit_ids)

    def test_gaussian_abcd_focusing_waist(self) -> None:
        # Thin lens f = 200 mm focusing collimated Gaussian w0 = 4 mm, lambda = 800 nm, M^2 = 1.0
        # Expected focal waist w_f ~= lambda * f / (pi * w0) = 0.0008 * 200 / (pi * 4) = 0.012732 mm = 12.73 um
        wl_nm = 800.0
        w0_mm = 4.0
        f_mm = 200.0
        scene = {
            "name": "Gaussian Focus Test",
            "table": {"width_mm": 700.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Src",
                    "x": 100.0,
                    "y": 200.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": wl_nm, "energy_mj": 1.0, "pulse_fs": 50.0, "w0_mm": w0_mm, "m2": 1.0},
                },
                {
                    "id": "l1",
                    "type": "lens",
                    "label": "L1",
                    "x": 250.0,
                    "y": 200.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 50.8,
                    "clear_aperture_mm": 45.0,
                    "thickness_mm": 8.0,
                    "focal_length_mm": f_mm,
                    "lidt_j_cm2": 2.0,
                    "params": {"transmission_pct": 100.0},
                },
                {
                    "id": "tgt",
                    "type": "target",
                    "label": "Focus",
                    "x": 450.0,
                    "y": 200.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 25.0,
                    "thickness_mm": 10.0,
                    "lidt_j_cm2": 999.0,
                    "params": {},
                },
            ],
        }
        res = pe.trace_scene(scene)
        expected_um = (wl_nm * 1e-3) * f_mm / (math.pi * w0_mm)
        self.assertAlmostEqual(res["summary"]["min_waist_um"], expected_um, delta=0.3)

    def test_all_four_presets_clean_trace(self) -> None:
        all_p = presets.list_presets()
        self.assertEqual(len(all_p), 4)
        for p in all_p:
            res = pe.trace_scene(p)
            self.assertGreater(len(res["segments"]), 2, msg=f"Preset {p['id']} had too few segments")
            self.assertEqual(res["summary"]["blocked_count"], 0, msg=f"Preset {p['id']} had blocked rays")
            non_target_dangers = [h for h in res["hits"] if h["status"] == "DANGER" and h["type"] != "target"]
            self.assertEqual(len(non_target_dangers), 0, msg=f"Preset {p['id']} had optical DANGER alerts: {non_target_dangers}")
            self.assertGreater(res["summary"]["total_opl_mm"], 200.0)

    def test_2d_fft_focal_psf_strehl_physics(self) -> None:
        # Zero aberration -> Strehl must equal 1.000
        ideal = pe.render_focal_psf_preview(
            {"wavelength_nm": 800.0, "beam_dia_mm": 20.0},
            {"focal_length_mm": 200.0, "params": {"defocus_rad": 0.0, "astig_rad": 0.0, "coma_rad": 0.0, "spherical_rad": 0.0}},
        )
        self.assertAlmostEqual(ideal["metrics"]["strehl"], 1.0, places=4)
        self.assertAlmostEqual(ideal["metrics"]["wfe_rms_waves"], 0.0, places=4)
        raw_png = base64.b64decode(ideal["png_base64"])
        self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

        # Significant aberration -> Strehl strictly < 0.85 and WFE > 0
        aberr = pe.render_focal_psf_preview(
            {"wavelength_nm": 800.0, "beam_dia_mm": 20.0},
            {"focal_length_mm": 200.0, "params": {"defocus_rad": 1.2, "astig_rad": 0.9, "coma_rad": -0.7, "spherical_rad": 0.5}},
        )
        self.assertLess(aberr["metrics"]["strehl"], 0.85)
        self.assertGreater(aberr["metrics"]["wfe_rms_waves"], 0.05)
        self.assertGreater(aberr["metrics"]["ee80_radius_um"], aberr["metrics"]["ee50_radius_um"])


if __name__ == "__main__":
    unittest.main()
