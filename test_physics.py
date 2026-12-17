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
        self.assertEqual(len(all_p), 6)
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

    def test_standard_efl_catalog_snap(self) -> None:
        s_pos = pe.snap_standard_efl(172.414)
        self.assertFalse(s_pos["is_standard"])
        self.assertAlmostEqual(s_pos["nearest_mm"], 175.0, places=3)
        self.assertAlmostEqual(s_pos["delta_pct"], 1.5, delta=0.05)

        s_neg = pe.snap_standard_efl(-172.414)
        self.assertFalse(s_neg["is_standard"])
        self.assertAlmostEqual(s_neg["nearest_mm"], -175.0, places=3)

        s_std = pe.snap_standard_efl(200.0)
        self.assertTrue(s_std["is_standard"])

    def test_mechanical_mount_collision_and_beam_edge_clearance(self) -> None:
        # 1. All 4 textbook presets must have zero collisions and zero beam-edge grazes
        for p in presets.list_presets():
            res = pe.trace_scene(p)
            ma = res["mechanical_audit"]
            self.assertEqual(res["summary"]["mount_collision_count"], 0, msg=f"Preset {p['id']} had mount collisions: {ma['mount_collisions']}")
            self.assertEqual(res["summary"]["beam_clearance_count"], 0, msg=f"Preset {p['id']} had tight beam clearances: {ma['beam_clearances']}")

        # 2. Construct a scene with (a) overlapping lens pair and (b) passing beam grazing an adjacent mirror edge
        scene = {
            "table": {"width_mm": 600.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Laser",
                    "x": 60.0,
                    "y": 150.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 20.0,
                    "clear_aperture_mm": 15.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "energy_mj": 0.001, "pulse_fs": 1e9, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "l_a",
                    "type": "lens",
                    "label": "Lens A",
                    "x": 200.0,
                    "y": 150.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.4,
                    "clear_aperture_mm": 22.0,
                    "thickness_mm": 10.0,
                    "focal_length_mm": 172.414,
                    "lidt_j_cm2": 2.0,
                    "params": {"transmission_pct": 99.0},
                },
                {
                    "id": "l_b",
                    "type": "lens",
                    "label": "Lens B (Overlapping)",
                    "x": 205.0,
                    "y": 150.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.4,
                    "clear_aperture_mm": 22.0,
                    "thickness_mm": 10.0,
                    "focal_length_mm": 100.0,
                    "lidt_j_cm2": 2.0,
                    "params": {"transmission_pct": 99.0},
                },
                {
                    "id": "m_bystander",
                    "type": "flat_mirror",
                    "label": "Adjacent Mirror",
                    "x": 130.0,
                    "y": 166.5,  # half-dia=12.7 -> upper edge at y=153.8, beam at y=150 with w=2.0 -> clearance ~1.8 mm!
                    "angle_deg": 180.0,
                    "diameter_mm": 25.4,
                    "clear_aperture_mm": 22.0,
                    "thickness_mm": 6.0,
                    "lidt_j_cm2": 1.0,
                    "params": {},
                },
                {
                    "id": "cam",
                    "type": "camera",
                    "label": "Exit Camera",
                    "x": 450.0,
                    "y": 150.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 18.0,
                    "lidt_j_cm2": 1.0,
                    "params": {},
                },
            ],
        }
        res = pe.trace_scene(scene)
        ma = res["mechanical_audit"]
        self.assertGreaterEqual(res["summary"]["mount_collision_count"], 1)
        self.assertTrue(any(c["severity"] == "COLLISION" and {c["a_id"], c["b_id"]} == {"l_a", "l_b"} for c in ma["mount_collisions"]))
        self.assertGreaterEqual(res["summary"]["beam_clearance_count"], 1)
        b_hit = next((b for b in ma["beam_clearances"] if b["element_id"] == "m_bystander"), None)
        self.assertIsNotNone(b_hit)
        self.assertEqual(b_hit["severity"], "TIGHT")
        self.assertAlmostEqual(b_hit["clearance_mm"], 1.8, delta=0.25)
        self.assertEqual(res["summary"]["nonstandard_efl_count"], 1)
        self.assertEqual(ma["nonstandard_efl"][0]["nearest_mm"], 175.0)

    def test_sellmeier_gdd_treacy_grating_prism_etalon_hole_mirror(self) -> None:
        # 1. Textbook Sellmeier validation at 800 nm (UVFS Malitson 1965: n=1.45332, GVD=+36.16 fs^2/mm)
        fs = pe.material_dispersion_props("fused_silica", 800.0)
        self.assertAlmostEqual(fs["n"], 1.45332, delta=0.0005)
        self.assertAlmostEqual(fs["gvd_fs2_mm"], 36.16, delta=0.5)
        self.assertGreater(fs["tod_fs3_mm"], 20.0)

        # 2. Preset 5: Grating Compressor delivers negative Treacy GDD and reaches exit camera cleanly
        p_grt = presets.list_presets()[4]
        tr_grt = pe.trace_scene(p_grt)
        self.assertEqual(tr_grt["summary"]["blocked_count"], 0)
        self.assertTrue(any(h["element_id"] == "cam_comp" for h in tr_grt["hits"]))
        g2_hit = next(h for h in tr_grt["hits"] if h["element_id"] == "g2_comp")
        self.assertLess(abs(g2_hit["gdd_fs2"]), 5000.0)  # Treacy pair compresses +678k fs^2 chirp near zero!

        # 3. Preset 6: Annular Hole Mirror splits core + annulus, Etalon computes FSR/finesse, Prism hits cam_spec
        p_hm = presets.list_presets()[5]
        tr_hm = pe.trace_scene(p_hm)
        hit_ids = {h["element_id"] for h in tr_hm["hits"]}
        self.assertIn("cam_core", hit_ids)
        self.assertIn("cam_spec", hit_ids)
        et_hit = next(h for h in tr_hm["hits"] if h["element_id"] == "et_fp")
        self.assertIsNotNone(et_hit["filter_audit"])
        self.assertGreater(et_hit["filter_audit"]["finesse"], 30.0)
        self.assertAlmostEqual(et_hit["filter_audit"]["fsr_nm"], (800.0 ** 2) / (2 * 1.46 * 75000.0), delta=0.05)

        # 4. Tilted narrowband etalon (10 deg) triggers tilt blueshift WARN
        p_tilt = presets.list_presets()[5]
        for el in p_tilt["elements"]:
            if el["id"] == "et_fp":
                el["angle_deg"] = 10.0
        tr_tilt = pe.trace_scene(p_tilt)
        et_t = next(h for h in tr_tilt["hits"] if h["element_id"] == "et_fp")
        self.assertTrue(et_t["filter_audit"]["warn_tilt"])
        self.assertLess(et_t["filter_audit"]["blueshift_nm"], -1.0)
        self.assertEqual(et_t["status"], "WARN")


if __name__ == "__main__":
    unittest.main()
