#!/usr/bin/env python3
"""Unit tests for OptiBench CAD optical physics engine and standard presets."""

from __future__ import annotations

import base64
import copy
import io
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

    def test_all_six_presets_clean_trace(self) -> None:
        all_p = presets.list_presets()
        self.assertEqual(len(all_p), 7)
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

    def test_treacy_exact_gdd_and_initial_chirp_propagation(self) -> None:
        # Exact Treacy (1969) single-pass GDD at 800 nm, 1200 l/mm, alpha_1 = 45 deg, slant L = 260 mm:
        # sin(theta_d) = 800/833.3333 - sin(45 deg) = 0.252893 -> cos(theta_d) = 0.967494 -> GDD = -362,647 fs^2
        p_grt = presets.list_presets()[4]
        tr = pe.trace_scene(p_grt)
        g1_hit = next(h for h in tr["hits"] if h["element_id"] == "g1_comp")
        g2_hit = next(h for h in tr["hits"] if h["element_id"] == "g2_comp")
        gdd_delta = g2_hit["gdd_fs2"] - g1_hit["gdd_fs2"]
        self.assertAlmostEqual(gdd_delta, -362647.0, delta=400.0)
        self.assertGreater(tr["summary"]["total_tod_fs3"], 400000.0)

        # Segment 1 (chirped +362,000 fs^2 CPA pulse before compressor) must be stretched (~33.5 ps), NOT 30 fs!
        seg0 = tr["segments"][0]
        self.assertGreater(seg0["pulse_fs"], 30000.0)
        self.assertLess(seg0["peak_intensity_w_cm2"], 1.0e10)
        win_hit = next(h for h in tr["hits"] if h["element_id"] == "win_fs")
        self.assertLess(win_hit["b_integral_rad"], 0.02)

    def test_cw_irradiance_and_psf_wavelength_propagation(self) -> None:
        # 1.2 mW CW 635 nm diode focused by f=50 mm from w0=1.45 mm (M^2=1.1) -> w_f ~= 7.67 um
        # Exact CW peak irradiance I = 2P/(pi*w_f^2) ~= 1.30e3 W/cm^2 (never 1e6 W/cm^2 from fake 1 us pulse)
        scene = {
            "table": {"width_mm": 400.0, "height_mm": 200.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "635 nm CW",
                    "x": 50.0,
                    "y": 100.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.2, "w0_mm": 1.45, "m2": 1.1},
                },
                {
                    "id": "l1",
                    "type": "lens",
                    "label": "L1 (f=50)",
                    "x": 150.0,
                    "y": 100.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.4,
                    "clear_aperture_mm": 22.0,
                    "thickness_mm": 4.0,
                    "focal_length_mm": 50.0,
                    "params": {"transmission_pct": 100.0},
                },
                {
                    "id": "cam",
                    "type": "camera",
                    "label": "Focus Cam",
                    "x": 200.0,
                    "y": 100.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 18.0,
                    "params": {},
                },
            ],
        }
        res = pe.trace_scene(scene)
        self.assertTrue(res["summary"]["cw"])
        self.assertAlmostEqual(res["summary"]["min_waist_um"], 7.67, delta=0.25)
        self.assertAlmostEqual(res["summary"]["max_intensity_w_cm2"], 1300.0, delta=60.0)
        l1_hit = next(h for h in res["hits"] if h["element_id"] == "l1")
        self.assertEqual(l1_hit["wavelength_nm"], 635.0)
        self.assertTrue(l1_hit["cw"])
        self.assertEqual(l1_hit["peak_fluence_j_cm2"], 0.0)
        # PSF must inherit traced hit wavelength (635 nm), not default 800 nm
        psf = pe.render_focal_psf_preview(l1_hit, scene["elements"][1])
        self.assertAlmostEqual(psf["metrics"]["wavelength_nm"], 635.0, places=1)
        expected_airy = 1.22 * 0.635 * (50.0 / l1_hit["beam_dia_mm"])
        self.assertAlmostEqual(psf["metrics"]["airy_radius_um"], expected_airy, delta=0.2)

    def test_bom_severity_precedence_hole_mirror_rear_pass_and_b_integral_danger(self) -> None:
        # 1. Hole mirror rear pass-through inside central hole vs blocked rear annulus
        hm_scene = {
            "table": {"width_mm": 500.0, "height_mm": 250.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Src",
                    "x": 50.0,
                    "y": 125.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 20.0,
                    "clear_aperture_mm": 15.0,
                    "thickness_mm": 30.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 0.01, "pulse_fs": 100.0, "w0_mm": 1.0, "m2": 1.0},
                },
                {
                    "id": "hm_rear",
                    "type": "hole_mirror",
                    "label": "Hole Mirror Rear",
                    "x": 200.0,
                    "y": 125.0,
                    "angle_deg": 0.0,  # facing +x, so +x ray arrives from rear!
                    "diameter_mm": 50.8,
                    "clear_aperture_mm": 45.0,
                    "thickness_mm": 9.5,
                    "params": {"hole_dia_mm": 12.0},
                },
                {
                    "id": "cam",
                    "type": "camera",
                    "label": "Cam",
                    "x": 380.0,
                    "y": 125.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 15.0,
                    "params": {},
                },
            ],
        }
        tr_pass = pe.trace_scene(hm_scene)
        self.assertEqual(tr_pass["summary"]["blocked_count"], 0)
        self.assertTrue(any(h["element_id"] == "cam" for h in tr_pass["hits"]))

        # Shift ray by 15 mm into rear solid annulus -> must be BLOCKED!
        hm_scene["elements"][0]["y"] = 140.0
        tr_blk = pe.trace_scene(hm_scene)
        self.assertEqual(tr_blk["summary"]["blocked_count"], 1)
        self.assertFalse(any(h["element_id"] == "cam" for h in tr_blk["hits"]))

        # 2. High B-integral (>= 3 rad) must escalate to DANGER both in solid optic and in air
        p_oap = presets.list_presets()[1]
        p_oap["table"]["ambient"] = "air"  # remove vacuum -> 3 TW beam in air -> B >> 3 rad!
        for el in p_oap["elements"]:
            if el["id"] == "bs_sampler":
                el["thickness_mm"] = 6.0  # 6 mm solid UVFS at 3 TW -> B > 20 rad
        tr_hi_b = pe.trace_scene(p_oap)
        bs_hit = next(h for h in tr_hi_b["hits"] if h["element_id"] == "bs_sampler")
        self.assertEqual(bs_hit["status"], "DANGER")
        self.assertGreater(bs_hit["b_integral_rad"], 10.0)
        self.assertTrue(any("High nonlinear B-integral" in n for n in bs_hit["notes"]))

        # 3. BOM worst-status precedence: safe 'main' branch hit must never overwrite 'BLOCKED' split hit
        prec_scene = {
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "Src",
                    "x": 50.0,
                    "y": 200.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 20.0,
                    "clear_aperture_mm": 15.0,
                    "thickness_mm": 30.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 0.001, "pulse_fs": 50.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "bs",
                    "type": "beamsplitter",
                    "label": "BS",
                    "x": 150.0,
                    "y": 200.0,
                    "angle_deg": 135.0,  # reflects +y downward to m_low; transmits +x to m_dual
                    "diameter_mm": 40.0,
                    "clear_aperture_mm": 35.0,
                    "thickness_mm": 4.0,
                    "params": {"R_pct": 50.0, "T_pct": 50.0, "primary_port": "T"},
                },
                {
                    "id": "m_low",
                    "type": "flat_mirror",
                    "label": "M_low",
                    "x": 150.0,
                    "y": 300.0,
                    "angle_deg": -45.0,  # sends split beam right (+x) toward m_ret
                    "diameter_mm": 40.0,
                    "clear_aperture_mm": 35.0,
                    "thickness_mm": 6.0,
                    "params": {},
                },
                {
                    "id": "m_ret",
                    "type": "flat_mirror",
                    "label": "M_ret",
                    "x": 450.0,
                    "y": 300.0,
                    "angle_deg": -135.0,  # sends split beam up (-y) toward m_back
                    "diameter_mm": 40.0,
                    "clear_aperture_mm": 35.0,
                    "thickness_mm": 6.0,
                    "params": {},
                },
                {
                    "id": "m_top",
                    "type": "flat_mirror",
                    "label": "M_top",
                    "x": 450.0,
                    "y": 200.0,
                    "angle_deg": 135.0,  # sends split beam left (-x) into the BACK of m_dual!
                    "diameter_mm": 40.0,
                    "clear_aperture_mm": 35.0,
                    "thickness_mm": 6.0,
                    "params": {},
                },
                {
                    "id": "m_dual",
                    "type": "flat_mirror",
                    "label": "Dual Hit Mirror",
                    "x": 300.0,
                    "y": 200.0,
                    "angle_deg": -135.0,  # front faces (-x, -y): main +x hits FRONT OK, return -x hits BACK BLOCKED!
                    "diameter_mm": 40.0,
                    "clear_aperture_mm": 35.0,
                    "thickness_mm": 6.0,
                    "params": {},
                },
            ],
        }
        tr_prec = pe.trace_scene(prec_scene)
        m_hits = [h for h in tr_prec["hits"] if h["element_id"] == "m_dual"]
        self.assertTrue(any(h["status"] == "OK" and h["branch"] == "main" for h in m_hits))
        self.assertTrue(any(h["status"] == "BLOCKED" and h["branch"] == "split" for h in m_hits))
        bom_dual = next(b for b in tr_prec["bom"] if b["id"] == "m_dual")
        self.assertEqual(bom_dual["status"], "BLOCKED")

    def test_nanosecond_qswitched_pulse_lidt_not_misclassified_as_cw(self) -> None:
        # 500 mJ, 8 ns (8e6 fs), 1064 nm Q-switched Nd:YAG, w0=2 mm -> normal fluence = 2*0.5/(pi*0.2^2) = 7.958 J/cm^2
        # At normal incidence on a 5 J/cm^2 optic -> 159.2% of LIDT -> MUST trigger DANGER (never misclassified as CW!)
        ns_scene = {
            "table": {"width_mm": 400.0, "height_mm": 200.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src_yag",
                    "type": "laser_source",
                    "label": "1064 nm 8 ns Nd:YAG",
                    "x": 50.0,
                    "y": 100.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 1064.0, "energy_mj": 500.0, "pulse_fs": 8.0e6, "w0_mm": 2.0, "rep_hz": 10.0, "m2": 1.0},
                },
                {
                    "id": "m_yag",
                    "type": "flat_mirror",
                    "label": "Nd:YAG Mirror",
                    "x": 200.0,
                    "y": 100.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 50.8,
                    "clear_aperture_mm": 45.0,
                    "thickness_mm": 9.5,
                    "lidt_j_cm2": 5.0,
                    "params": {"reflectivity_pct": 99.5},
                },
            ],
        }
        tr = pe.trace_scene(ns_scene)
        self.assertFalse(tr["summary"]["cw"])
        m_hit = next(h for h in tr["hits"] if h["element_id"] == "m_yag")
        self.assertFalse(m_hit["cw"])
        self.assertAlmostEqual(m_hit["peak_fluence_j_cm2"], 7.958, delta=0.15)
        self.assertEqual(m_hit["status"], "DANGER")
        self.assertGreater(m_hit["lidt_pct"], 150.0)
        bom_m = next(b for b in tr["bom"] if b["id"] == "m_yag")
        self.assertFalse(bom_m["cw"])
        self.assertEqual(bom_m["status"], "DANGER")

        # Also verify power_mw-only source (no explicit 'cw' key, no 'pulse_fs') is consistently CW across trace, BOM, and summary
        cw_only_scene = {
            "table": {"width_mm": 400.0, "height_mm": 200.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src_cw",
                    "type": "laser_source",
                    "label": "CW Only",
                    "x": 50.0,
                    "y": 100.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 25.0,
                    "clear_aperture_mm": 20.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "power_mw": 5.0, "w0_mm": 2.0},
                },
                {
                    "id": "cam",
                    "type": "camera",
                    "label": "Cam",
                    "x": 200.0,
                    "y": 100.0,
                    "angle_deg": 180.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 24.0,
                    "thickness_mm": 15.0,
                    "params": {},
                },
            ],
        }
        tr_cw = pe.trace_scene(cw_only_scene)
        self.assertTrue(tr_cw["summary"]["cw"])
        self.assertTrue(tr_cw["hits"][0]["cw"])
        self.assertTrue(tr_cw["bom"][0]["cw"])

    def test_alignment_sensitivity_tornado_and_monte_carlo(self) -> None:
        p1 = presets.list_presets()[1]  # 90-deg OAP Ultrafast Beamline
        r1 = pe.run_tolerance_analysis(p1, sigma_angle_deg=0.02, sigma_pos_mm=0.25, n_trials=40, seed=42)
        r2 = pe.run_tolerance_analysis(p1, sigma_angle_deg=0.02, sigma_pos_mm=0.25, n_trials=40, seed=42)
        self.assertEqual(r1["detector"]["id"], "target_focus")
        self.assertGreaterEqual(len(r1["tornado"]), 4)
        self.assertEqual(r1["monte_carlo"]["wander_rms_mm"], r2["monte_carlo"]["wander_rms_mm"])
        self.assertGreaterEqual(r1["monte_carlo"]["hit_rate_pct"], 80.0)
        self.assertLessEqual(r1["monte_carlo"]["safe_rate_pct"], r1["monte_carlo"]["hit_rate_pct"])
        self.assertGreater(r1["tornado"][0]["mm_per_mrad"], 0.5)

        # Fast f/2 OAP tilt must report non-zero fixed-pupil k-space Strehl drop
        p_fast = presets.list_presets()[1]
        for el in p_fast["elements"]:
            if el["id"] == "oap_focus":
                el["focal_length_mm"] = 40.0
                el["params"]["efl_mm"] = 40.0
        r_fast = pe.run_tolerance_analysis(p_fast, delta_angle_deg=0.1, n_trials=15, seed=7)
        oap_row = next(row for row in r_fast["tornado"] if row["element_id"] == "oap_focus")
        self.assertIsNotNone(oap_row["strehl_nominal"])
        self.assertGreater(oap_row["strehl_drop"], 0.01)

    def test_raw_measured_beam_profile_comparison(self) -> None:
        # 1. Exact 2D Gaussian bitmap (8.0 mm x 6.0 mm, 200 um/px, 128x128) + single-pixel raw spike preservation
        n_px = 128
        px_um = 200.0
        px_mm = px_um * 1e-3
        coords = (np.arange(n_px, dtype=np.float64) - 0.5 * (n_px - 1)) * px_mm
        XX, YY = np.meshgrid(coords, coords)
        wx, wy = 4.0, 3.0  # diameters 8.0 mm and 6.0 mm
        gauss = np.exp(-2.0 * ((XX / wx) ** 2 + (YY / wy) ** 2))
        rgb = np.repeat(np.clip(np.round(gauss * 255.0), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
        png_b64 = base64.b64encode(pe._encode_rgb_png_bytes(rgb)).decode("ascii")

        res = pe.analyze_measured_beam_profile(image_base64=png_b64, pixel_um=px_um, sim_dia_x_mm=8.0, sim_dia_y_mm=6.0)
        self.assertTrue(res["raw_unsmoothed"])
        self.assertAlmostEqual(res["metrics"]["d4sigma_x_mm"], 8.0, delta=0.2)
        self.assertAlmostEqual(res["metrics"]["d4sigma_y_mm"], 6.0, delta=0.2)
        self.assertAlmostEqual(res["metrics"]["fit_2w_x_mm"], 8.0, delta=0.2)
        self.assertGreater(res["metrics"]["r2_x"], 0.998)
        self.assertAlmostEqual(res["metrics"]["ellipticity"], 0.75, delta=0.03)
        self.assertTrue(base64.b64decode(res["preview_png_base64"]).startswith(b"\x89PNG\r\n\x1a\n"))

        # 2. Verify ZERO smoothing on 1D CSV with a sharp single-pixel impulse
        xs = np.linspace(-5.0, 5.0, 41)
        ys = 100.0 * np.exp(-2.0 * (xs / 2.0) ** 2)
        ys[15] = 250.0  # deliberate sharp spike that any moving-average filter would smear
        csv_1d = "\n".join(f"{x:.4f},{y:.4f}" for x, y in zip(xs, ys))
        res_1d = pe.analyze_measured_beam_profile(csv_text=csv_1d, sim_dia_x_mm=4.0)
        self.assertEqual(res_1d["slices"]["raw_x"][15], 250.0)
        self.assertAlmostEqual(res_1d["slices"]["raw_x"][14], float(ys[14]), places=3)

        # 3. Invalid base64, NaN CSV, oversized 1D CSV, and rotated 45-deg 2:1 ellipse (principal-axis ISO 11146!)
        with self.assertRaises(ValueError):
            pe.analyze_measured_beam_profile(image_base64="not-valid-base64!!!")
        with self.assertRaises(ValueError):
            pe.analyze_measured_beam_profile(csv_text="0.0,1.0\n1.0,NaN\n2.0,1.0\n3.0,0.5\n4.0,0.2\n5.0,0.1\n")
        with self.assertRaises(ValueError):
            pe.analyze_measured_beam_profile(csv_text="\n".join(f"{i},1.0" for i in range(9000)))

        # 45-deg rotated 2:1 ellipse (major 8.0 mm, minor 4.0 mm) must yield ellipticity ~0.50, NOT 1.0!
        u_rot = (XX + YY) / math.sqrt(2.0)
        v_rot = (-XX + YY) / math.sqrt(2.0)
        g_rot = np.exp(-2.0 * ((u_rot / 4.0) ** 2 + (v_rot / 2.0) ** 2))
        from PIL import Image as _PilImage
        buf_jpg = io.BytesIO()
        _PilImage.fromarray(np.clip(np.round(g_rot * 255.0), 0, 255).astype(np.uint8), mode="L").save(buf_jpg, format="JPEG", quality=98)
        res_rot = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_jpg.getvalue()).decode("ascii"),
            pixel_um=px_um,
            sim_dia_x_mm=8.0,
            sim_dia_y_mm=4.0,
        )
        self.assertAlmostEqual(res_rot["metrics"]["d4sigma_major_mm"], 8.0, delta=0.35)
        self.assertAlmostEqual(res_rot["metrics"]["d4sigma_minor_mm"], 4.0, delta=0.35)
        self.assertAlmostEqual(res_rot["metrics"]["ellipticity"], 0.50, delta=0.05)
        self.assertAlmostEqual(abs(res_rot["metrics"]["orientation_deg"]), 45.0, delta=4.0)

    def test_v17_pbs_qwp_isolator_jones_and_fresnel_brewster(self) -> None:
        all_p = presets.list_presets()
        self.assertGreaterEqual(len(all_p), 7)
        iso_scene = next(p for p in all_p if p["id"] == "pbs_qwp_isolator_dcut_800nm")
        res = pe.trace_scene(iso_scene)
        s = res["summary"]
        self.assertEqual(s["blocked_count"], 0)
        self.assertEqual(s["dangers_count"], 0)
        self.assertEqual(s["warnings_count"], 0)
        self.assertEqual(s["mount_collision_count"], 0)
        self.assertEqual(s["beam_clearance_count"], 0)

        pbs_hits = [h for h in res["hits"] if h["element_id"] == "pbs_iso"]
        self.assertEqual(len(pbs_hits), 2)
        # Forward pass: P-pol transmitted ~98%, return pass after QWP+Mirror+QWP: S-pol reflected ~99.5%
        self.assertEqual(pbs_hits[0]["pol_label"], "P")
        self.assertAlmostEqual(pbs_hits[0]["pbs_t_pct"], 98.0, places=1)
        self.assertEqual(pbs_hits[1]["pol_label"], "S")
        self.assertAlmostEqual(pbs_hits[1]["pbs_r_pct"], 99.5, places=1)
        self.assertGreater(pbs_hits[1]["pbs_isolation_db"], 25.0)

        cam_hit = next(h for h in res["hits"] if h["element_id"] == "cam_iso")
        self.assertEqual(cam_hit["pol_label"], "S")
        self.assertIsNotNone(cam_hit["sampling_audit"])
        self.assertFalse(cam_hit["sampling_audit"]["undersampled"])
        self.assertGreaterEqual(cam_hit["sampling_audit"]["nyquist_ratio"], 2.0)

        # HWP double-pass reciprocity check: P -> HWP(22.5) -> Mirror -> HWP(22.5 rev) -> P
        jp, js = pe.parse_initial_jones("P")
        jp, js = pe.apply_waveplate_jones(jp, js, "hwp", 22.5, reverse_pass=False)
        lbl_mid, _, _ = pe.jones_summary(jp, js)
        self.assertEqual(lbl_mid, "+45°")
        jp, js = pe.jones_normalize(jp, -js)  # mirror reflection
        jp, js = pe.apply_waveplate_jones(jp, js, "hwp", 22.5, reverse_pass=True)
        lbl_end, p_end, _ = pe.jones_summary(jp, js)
        self.assertEqual(lbl_end, "P")
        self.assertAlmostEqual(p_end, 1.0, places=6)

        # Exact Brewster's angle Fresnel zero P-reflection on fused silica
        n_fs = pe.material_dispersion_props("fused_silica", 800.0)["n"]
        theta_b = math.degrees(math.atan(n_fs))
        rs_b, rp_b = pe.fresnel_rs_rp(theta_b, n_fs)
        self.assertLess(rp_b, 1e-8)
        self.assertGreater(rs_b, 0.10)

    def test_v17_dcut_clearance_ghost_focus_nyquist_and_son1_hotspot(self) -> None:
        # 1. D-cut mirror clears a passing beam that a full 50.8-mm flat mirror would clip
        base_elems = [
            {
                "id": "src", "type": "laser_source", "label": "Src", "x": 50.0, "y": 200.0, "angle_deg": 0.0,
                "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                "params": {"wavelength_nm": 800.0, "energy_mj": 5.0, "pulse_fs": 50.0, "w0_mm": 2.0, "m2": 1.0},
            },
            {
                "id": "pick", "type": "d_mirror", "label": "Pick", "x": 250.0, "y": 218.0, "angle_deg": 0.0,
                "diameter_mm": 50.8, "clear_aperture_mm": 25.4, "thickness_mm": 6.0,
                "params": {"cut_fraction": 0.5},
            },
            {
                "id": "cam", "type": "camera", "label": "Cam", "x": 500.0, "y": 200.0, "angle_deg": 180.0,
                "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 20.0,
                "params": {"pixel_um": 5.5},
            },
        ]
        sc_dcut = {"name": "D-Cut Clearance", "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0}, "elements": base_elems}
        tr_dcut = pe.trace_scene(sc_dcut)
        self.assertEqual(tr_dcut["summary"]["beam_clearance_count"], 1)  # tight (~3.3 mm) but NOT clipped!
        self.assertGreater(tr_dcut["mechanical_audit"]["beam_clearances"][0]["clearance_mm"], 0.0)

        sc_full = {"name": "Full Mirror Clip", "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0}, "elements": [dict(e) for e in base_elems]}
        sc_full["elements"][1]["type"] = "flat_mirror"
        tr_full = pe.trace_scene(sc_full)
        # Full mirror extends 25.4 mm > 18 mm offset, so it intercepts/blocks the beam directly!
        self.assertTrue(any(h["element_id"] == "pick" for h in tr_full["hits"]))

        # 2. Hotspot 2.0x + S-on-1 (0.70) scales LIDT ratio by exact 2.0 / 0.70
        p0 = presets.list_presets()[0]
        p0["elements"][0]["params"]["energy_mj"] = 50.0
        r_nom = pe.trace_scene(p0)
        m1_nom = next(h for h in r_nom["hits"] if h["element_id"] == "m1_fold")
        self.assertGreater(m1_nom["lidt_pct"], 5.0)
        p0_s1 = dict(p0)
        p0_s1["table"] = {**p0["table"], "hotspot_factor": 2.0, "lidt_mode": "S-on-1", "s_on_1_factor": 0.70}
        r_s1 = pe.trace_scene(p0_s1)
        m1_s1 = next(h for h in r_s1["hits"] if h["element_id"] == "m1_fold")
        self.assertAlmostEqual(m1_s1["lidt_pct"] / m1_nom["lidt_pct"], 2.0 / 0.70, delta=0.05)

        # 3. 1st-order AR ghost focus landing right on an upstream mirror triggers GHOST_FOCUS hazard
        n_fs = pe.material_dispersion_props("fused_silica", 800.0)["n"]
        f_ghost_200 = ((n_fs - 1.0) / (2.0 * n_fs - 1.0)) * 200.0  # ~47.5 mm
        sc_ghost = {
            "name": "Ghost Focus Test",
            "table": {"width_mm": 800.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 20.0, "pulse_fs": 50.0, "w0_mm": 5.0, "m2": 1.0},
                },
                {
                    "id": "m1", "type": "flat_mirror", "label": "M1", "x": 250.0, "y": 150.0,
                    "angle_deg": pe.compute_auto_aim_angle(0.0, 250.0, 150.0, 250.0, 350.0),
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "lidt_j_cm2": 0.5,
                    "params": {"reflectivity_pct": 99.8},
                },
                {
                    "id": "m2", "type": "flat_mirror", "label": "M2", "x": 250.0, "y": 350.0,
                    "angle_deg": pe.compute_auto_aim_angle(90.0, 250.0, 350.0, 500.0, 350.0),
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "lidt_j_cm2": 0.5,
                    "params": {"reflectivity_pct": 99.8},
                },
                {
                    "id": "l1", "type": "lens", "label": "L1", "x": 250.0 + f_ghost_200, "y": 350.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 6.0, "focal_length_mm": 200.0,
                    "lidt_j_cm2": 2.0, "params": {"material": "fused_silica", "ar_reflectivity_pct": 0.5},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 250.0 + f_ghost_200 + 200.0, "y": 350.0, "angle_deg": 180.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 20.0, "lidt_j_cm2": 999.0,
                    "params": {"pixel_um": 20.0},
                },
            ],
        }
        tr_ghost = pe.trace_scene(sc_ghost)
        ghosts = tr_ghost["mechanical_audit"]["ghost_hazards"]
        self.assertGreaterEqual(len(ghosts), 1)
        self.assertEqual(ghosts[0]["source_id"], "l1")
        self.assertEqual(ghosts[0]["target_id"], "m2")
        self.assertEqual(ghosts[0]["kind"], "GHOST_FOCUS")

        # Coarse 20-um pixel at tight focus (f/20, airy ~19.5 um, nyquist ~0.8x) flags undersampling!
        cam_h = next(h for h in tr_ghost["hits"] if h["element_id"] == "cam")
        self.assertTrue(cam_h["sampling_audit"]["undersampled"])
        self.assertLess(cam_h["sampling_audit"]["nyquist_ratio"], 2.0)

        # 4. Near-normal flat window facing laser flags RETRO_TO_SOURCE; tilting 3 deg clears it
        sc_ret = {
            "name": "Retro Window Test",
            "table": {"width_mm": 600.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 5.0, "pulse_fs": 50.0, "w0_mm": 3.0, "m2": 1.0},
                },
                {
                    "id": "win", "type": "filter", "label": "Window", "x": 350.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 5.0, "lidt_j_cm2": 2.0,
                    "params": {"material": "fused_silica", "ar_reflectivity_pct": 0.5},
                },
            ],
        }
        tr_ret = pe.trace_scene(sc_ret)
        self.assertTrue(any(g["kind"] == "RETRO_TO_SOURCE" for g in tr_ret["mechanical_audit"]["ghost_hazards"]))
        sc_ret["elements"][1]["angle_deg"] = 4.0
        tr_ret_tilt = pe.trace_scene(sc_ret)
        self.assertFalse(any(g["kind"] == "RETRO_TO_SOURCE" for g in tr_ret_tilt["mechanical_audit"]["ghost_hazards"]))

    def test_v17_p1_regressions_fresnel_phase_pbs_obb_leak_ghost_aperture_nyquist(self) -> None:
        # P1 #1: Fresnel r_p sign reversal above Brewster's angle (n=1.5 -> Brewster=56.31 deg)
        rs_lo, rp_lo, _, _ = pe.fresnel_amplitudes(45.0, 1.5)
        rs_hi, rp_hi, _, _ = pe.fresnel_amplitudes(70.0, 1.5)
        self.assertLess(rs_lo, 0.0)
        self.assertGreater(rp_lo, 0.0)  # below Brewster: r_p > 0, r_s < 0 (opposite signs)
        self.assertLess(rp_hi, 0.0)     # above Brewster: r_p < 0, r_s < 0 (same sign!)
        self.assertLess(rs_hi, 0.0)

        # P1 #2: PBS 0.1% default leakage must NOT be dropped (10 mJ in -> 10 uJ leaked branch present!)
        sc_leak = {
            "name": "PBS Leak Test",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 10.0, "pulse_fs": 500.0, "w0_mm": 3.0, "polarization": "P"},
                },
                {
                    "id": "pbs", "type": "pbs", "label": "PBS", "x": 300.0, "y": 200.0, "angle_deg": -135.0,
                    "diameter_mm": 25.4, "clear_aperture_mm": 22.0, "thickness_mm": 25.4,
                    "params": {"T_p_pct": 98.0, "R_s_pct": 99.5, "extinction_ratio": 1000.0},
                },
                {
                    "id": "cam_leak", "type": "camera", "label": "LeakCam", "x": 300.0, "y": 80.0, "angle_deg": 90.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 20.0,
                },
            ],
        }
        tr_leak = pe.trace_scene(sc_leak)
        leak_hit = next((h for h in tr_leak["hits"] if h["element_id"] == "cam_leak"), None)
        self.assertIsNotNone(leak_hit)
        leak_seg = next(s for s in tr_leak["segments"] if s["to_id"] == "cam_leak")
        self.assertAlmostEqual(leak_seg["energy_mj"], 0.01, delta=0.002)

        # P1 #3: Two axis-aligned 25.4-mm PBS cubes 22 mm apart MUST report physical COLLISION (overlap ~3.4 mm)
        sc_pbs_coll = {
            "name": "PBS OBB Collision",
            "table": {"width_mm": 500.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {"id": "pbs1", "type": "pbs", "label": "PBS1", "x": 200.0, "y": 200.0, "angle_deg": -135.0, "diameter_mm": 25.4, "thickness_mm": 25.4},
                {"id": "pbs2", "type": "pbs", "label": "PBS2", "x": 222.0, "y": 200.0, "angle_deg": -135.0, "diameter_mm": 25.4, "thickness_mm": 25.4},
            ],
        }
        audit_pbs = pe.audit_mechanical_and_efl(sc_pbs_coll, [])
        self.assertEqual(len(audit_pbs["mount_collisions"]), 1)
        self.assertEqual(audit_pbs["mount_collisions"][0]["severity"], "COLLISION")
        self.assertAlmostEqual(audit_pbs["mount_collisions"][0]["gap_mm"], -3.4, delta=0.2)

        # P1 #4: 6 consecutive open apertures between laser and flat window must NOT hide RETRO_TO_SOURCE ghost hazard
        sc_ap_ret = {
            "name": "Aperture Ghost Pass-Through",
            "table": {"width_mm": 700.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 5.0, "pulse_fs": 50.0, "w0_mm": 3.0},
                },
                *[
                    {
                        "id": f"iris_{k}", "type": "aperture", "label": f"Iris{k}", "x": 160.0 + 40.0 * k, "y": 150.0, "angle_deg": 0.0,
                        "diameter_mm": 40.0, "clear_aperture_mm": 20.0, "thickness_mm": 4.0,
                    }
                    for k in range(6)
                ],
                {
                    "id": "win", "type": "filter", "label": "Win", "x": 500.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 5.0, "lidt_j_cm2": 2.0,
                    "params": {"material": "fused_silica", "ar_reflectivity_pct": 0.5},
                },
            ],
        }
        tr_ap_ret = pe.trace_scene(sc_ap_ret)
        self.assertTrue(any(g["kind"] == "RETRO_TO_SOURCE" for g in tr_ap_ret["mechanical_audit"]["ghost_hazards"]))

        # P1 #9: CW return feedback uses canonical fallback power (explicit cw=True without power_mw -> DANGER on 99.5% retro)
        sc_cw_fb = {
            "name": "CW Fallback Feedback",
            "table": {"width_mm": 500.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "CW", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "energy_mj": 0.01, "rep_hz": 10.0, "w0_mm": 2.0},
                },
                {
                    "id": "m_ret", "type": "flat_mirror", "label": "Mret", "x": 300.0, "y": 150.0, "angle_deg": 180.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5,
                    "params": {"reflectivity_pct": 99.5},
                },
            ],
        }
        tr_cw_fb = pe.trace_scene(sc_cw_fb)
        src_hit = next(h for h in tr_cw_fb["hits"] if h["element_id"] == "src")
        self.assertEqual(src_hit["status"], "DANGER")

        # P1 #7: Nyquist sampling checks f/100 at 400 nm on 25-um pixel -> 40/25 = 1.60x < 2.0 -> undersampled=True!
        lam_nm = 400.0
        w0_mm = 0.08 / math.pi  # f/100 waist: theta_div = lam/(pi*w0) = 0.005 rad -> f/# = 1/(2*0.005) = 100
        z_r = math.pi * (w0_mm ** 2) / (lam_nm * 1e-6)
        q_f100 = complex(0.0, z_r)
        sa = pe.analyze_camera_sampling({"pixel_um": 25.0}, lam_nm, q_f100, w0_mm, w0_mm, 1.0, 24.0, q_s=q_f100)
        self.assertAlmostEqual(sa["f_number_loc"], 100.0, delta=0.5)
        self.assertAlmostEqual(sa["nyquist_ratio"], 1.60, delta=0.05)
        self.assertTrue(sa["undersampled"])

    def test_v18_polychromatic_coddington_astigmatism_and_filter_indwfe(self) -> None:
        # 1. Exact Coddington oblique spherical astigmatism: f=4000 mm @ 2.05 deg -> delta_z = f*sin(th)*tan(th) = +5.125 mm
        inc_deg = 2.05
        f_nom = 4000.0
        expected_dz = f_nom * math.sin(math.radians(inc_deg)) * math.tan(math.radians(inc_deg))
        sc_astig = {
            "name": "Coddington Spherical Mirror Test",
            "table": {"width_mm": 5000.0, "height_mm": 1000.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 500.0, "angle_deg": 0.0,
                    "diameter_mm": 80.0, "clear_aperture_mm": 70.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 1.0, "pulse_fs": 50.0, "w0_mm": 25.0, "m2": 1.0},
                },
                {
                    "id": "cm1", "type": "focusing_mirror", "label": "Spherical 4m", "x": 4500.0, "y": 500.0,
                    "angle_deg": 180.0 - inc_deg,
                    "diameter_mm": 100.0, "clear_aperture_mm": 90.0, "thickness_mm": 15.0,
                    "focal_length_mm": f_nom, "lidt_j_cm2": 1.0,
                },
            ],
        }
        tr_ast = pe.trace_scene(sc_astig, include_profile=False, include_mech=False)
        cm_hit = next(h for h in tr_ast["hits"] if h["element_id"] == "cm1")
        aa = cm_hit["astig_audit"]
        self.assertAlmostEqual(aa["delta_z_astig_mm"], expected_dz, delta=0.06)
        self.assertAlmostEqual(aa["astig_over_zr"], 0.79, delta=0.08)
        # Increase oblique angle to 5.0 deg -> severe astigmatism (> 2x z_R)
        sc_astig["elements"][1]["angle_deg"] = 180.0 - 5.0
        tr_ast5 = pe.trace_scene(sc_astig, include_profile=False, include_mech=False)
        aa5 = next(h for h in tr_ast5["hits"] if h["element_id"] == "cm1")["astig_audit"]
        self.assertGreater(aa5["astig_over_zr"], 2.0)
        self.assertTrue(aa5["severe"])

        # 2. Converging-cone multi-cavity filter & etalon induced wavefront error (IndWFE)
        w0_f20 = (800e-6) / (math.pi * 0.025)
        zr_f20 = math.pi * (w0_f20 ** 2) / 800e-6
        q_f20 = complex(-100.0, zr_f20)
        w_f20 = pe.gaussian_radius_mm(q_f20, 800.0, 1.0)
        fa_1c = pe.analyze_spectral_filter_hit("filter", {"fwhm_nm": 0.1, "n_eff": 1.8, "cavities": 1}, 800.0, 0.0, q_f20, w_f20, 1.0)
        fa_2c = pe.analyze_spectral_filter_hit("filter", {"fwhm_nm": 0.1, "n_eff": 1.8, "cavities": 2}, 800.0, 0.0, q_f20, w_f20, 1.0)
        self.assertGreater(fa_1c["ind_wfe_rms_nm"], 20.0)
        self.assertAlmostEqual(fa_2c["ind_wfe_rms_nm"] / fa_1c["ind_wfe_rms_nm"], 2.0, delta=0.05)
        self.assertLess(fa_2c["est_strehl"], fa_1c["est_strehl"])
        q_coll = complex(0.0, 1.0e5)
        fa_coll = pe.analyze_spectral_filter_hit("filter", {"fwhm_nm": 0.1, "n_eff": 1.8, "cavities": 2}, 800.0, 0.0, q_coll, 5.0, 1.0)
        self.assertLess(fa_coll["ind_wfe_rms_nm"], 1.0)

        # 3. Polychromatic singlet chromatic focal shift vs achromatic doublet
        sc_singlet = {
            "name": "Singlet Chromatic Shift",
            "table": {"width_mm": 800.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "BB", "x": 50.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 550.0, "bandwidth_nm": 200.0, "cw": True, "power_mw": 5.0, "w0_mm": 4.0, "m2": 1.0},
                },
                {
                    "id": "l_sing", "type": "lens", "label": "Singlet", "x": 200.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 6.0, "focal_length_mm": 200.0,
                    "params": {"material": "fused_silica", "achromatic": False},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 500.0, "y": 150.0, "angle_deg": 180.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 20.0,
                },
            ],
        }
        poly_s = pe.trace_polychromatic_fan(sc_singlet, bandwidth_nm=200.0, n_waves=5)
        n550 = pe.material_dispersion_props("fused_silica", 550.0)["n"]
        n450 = pe.material_dispersion_props("fused_silica", 450.0)["n"]
        n650 = pe.material_dispersion_props("fused_silica", 650.0)["n"]
        expected_df = 200.0 * (n550 - 1.0) * (1.0 / (n650 - 1.0) - 1.0 / (n450 - 1.0))
        self.assertAlmostEqual(poly_s["metrics"]["longitudinal_shift_mm"], expected_df, delta=0.10)

        sc_singlet["elements"][1]["params"]["achromatic"] = True
        poly_ach = pe.trace_polychromatic_fan(sc_singlet, bandwidth_nm=200.0, n_waves=5)
        self.assertAlmostEqual(poly_ach["metrics"]["longitudinal_shift_mm"], 0.0, delta=0.02)

        # Even with a converging source (z0_mm=100), singlet lens chromatic shift is measured at the lens (not source z0!)
        sc_sing_z0 = copy.deepcopy(sc_singlet)
        sc_sing_z0["elements"][0]["params"]["z0_mm"] = 100.0
        sc_sing_z0["elements"][1]["params"]["achromatic"] = False
        poly_z0 = pe.trace_polychromatic_fan(sc_sing_z0, bandwidth_nm=200.0, n_waves=5)
        self.assertGreater(poly_z0["metrics"]["longitudinal_shift_mm"], 0.2)

        # 4. Dispersing prism angular dispersion & exact Bor/Martinez PFT + parallel Treacy grating-pair cancellation
        p_prism = presets.list_presets()[5]
        poly_pr = pe.trace_polychromatic_fan(p_prism, bandwidth_nm=100.0, n_waves=5)
        self.assertGreater(abs(poly_pr["metrics"]["angular_disp_mrad_per_nm"]), 0.01)
        expected_pft = -(poly_pr["center_wavelength_nm"] * (poly_pr["metrics"]["angular_disp_mrad_per_nm"] * 1e-3)) / 0.000299792458
        self.assertAlmostEqual(poly_pr["metrics"]["pft_fs_per_mm"], expected_pft, delta=2.0)

        p_grat = presets.list_presets()[4]
        # Before the focusing lens (at l_comp_foc), parallel Treacy pair cancels angular dispersion while keeping spatial chirp!
        poly_gr_pre = pe.trace_polychromatic_fan(p_grat, bandwidth_nm=40.0, n_waves=5, detector_id="l_comp_foc")
        self.assertLess(abs(poly_gr_pre["metrics"]["angular_disp_mrad_per_nm"]), 0.01)
        self.assertGreater(poly_gr_pre["metrics"]["spatial_chirp_mm"], 5.0)
        # After the focusing lens at the focal-plane target (exact thin-lens chief-ray refraction -y/f!),
        # the parallel spatially-chirped wavelengths converge onto the focal spot (tiny spatial chirp, nonzero angular dispersion = y/f)!
        poly_gr_foc = pe.trace_polychromatic_fan(p_grat, bandwidth_nm=40.0, n_waves=5)
        self.assertLess(poly_gr_foc["metrics"]["spatial_chirp_mm"], 0.35)
        expected_ang_mrad_nm = (poly_gr_pre["metrics"]["spatial_chirp_mm"] / 300.0) * 1000.0 / 40.0
        self.assertAlmostEqual(abs(poly_gr_foc["metrics"]["angular_disp_mrad_per_nm"]), expected_ang_mrad_nm, delta=0.05)

        # P1 #2: Achromatic lens inside compressor must show ~0 longitudinal focal shift (not upstream grating OPL!)
        p_grat_ach = copy.deepcopy(p_grat)
        for el in p_grat_ach["elements"]:
            if el["id"] == "l_comp_foc":
                el.setdefault("params", {})["achromatic"] = True
        poly_gr_ach = pe.trace_polychromatic_fan(p_grat_ach, bandwidth_nm=40.0, n_waves=5)
        self.assertAlmostEqual(poly_gr_ach["metrics"]["longitudinal_shift_mm"], 0.0, delta=0.02)

        # P1 #3: Extreme 400-nm bandwidth rejects rays missing G2 so path-consistent PFT stays physical
        poly_gr_400 = pe.trace_polychromatic_fan(p_grat, bandwidth_nm=400.0, n_waves=5, detector_id="l_comp_foc")
        self.assertLess(abs(poly_gr_400["metrics"]["pft_fs_per_mm"]), 50.0)

        # P1 #4: Exact Circle of Least Confusion for 200-mm mirror at 45 deg (w0=4 mm) -> z_clc ~ 188.56 mm, w_clc ~ 1333 um
        sc_clc = {
            "name": "CLC 45-deg Spherical Mirror",
            "table": {"width_mm": 1000.0, "height_mm": 600.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 25.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 5.0, "w0_mm": 4.0, "m2": 1.0},
                },
                {
                    "id": "cm45", "type": "focusing_mirror", "label": "CM45", "x": 400.0, "y": 200.0, "angle_deg": 135.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 10.0, "focal_length_mm": 200.0,
                },
            ],
        }
        tr_clc = pe.trace_scene(sc_clc, include_profile=False, include_mech=False)
        aa_clc = next(h for h in tr_clc["hits"] if h["element_id"] == "cm45")["astig_audit"]
        self.assertAlmostEqual(aa_clc["z_clc_mm"], 188.56, delta=0.5)
        self.assertAlmostEqual(aa_clc["w_clc_um"], 1333.3, delta=25.0)

        # P1 #5: Multi-FSR periodic Airy Fabry-Perot etalon (1 mm, n=1.6, f/5, 800 nm -> ~7.8 FSRs -> collapsed Strehl & warn_wfe!)
        w0_f5 = (800e-6) / (math.pi * 0.10)
        zr_f5 = math.pi * (w0_f5 ** 2) / 800e-6
        q_f5 = complex(-20.0, zr_f5)
        w_f5 = pe.gaussian_radius_mm(q_f5, 800.0, 1.0)
        fa_mfsr = pe.analyze_spectral_filter_hit("etalon", {"thickness_um": 1000.0, "n_eff": 1.6, "reflectivity_pct": 92.0}, 800.0, 0.0, q_f5, w_f5, 1.0)
        self.assertGreater(fa_mfsr["fsr_span"], 5.0)
        self.assertLess(fa_mfsr["est_strehl"], 0.35)
        self.assertTrue(fa_mfsr["warn_wfe"])

    def test_v19_dm_zernike_parity_fixed_pupil_and_optimizers(self) -> None:
        all_p = presets.list_presets()
        p_relay = all_p[0]
        p_ao = all_p[3]
        p_grat = all_p[4]

        # 1. Closed-loop DM Strehl recovery on Preset 4 (strictly fixed pupil amplitude |A_pupil|!)
        r_dm = pe.optimize_scene(p_ao, "dm_strehl")
        self.assertTrue(r_dm["ok"])
        self.assertTrue(r_dm["converged"])
        self.assertLess(r_dm["before"]["strehl"], 0.95)
        self.assertAlmostEqual(r_dm["after"]["strehl"], 1.0, places=4)
        self.assertAlmostEqual(r_dm["after"]["wfe_rms_nm"], 0.0, delta=0.1)
        self.assertAlmostEqual(r_dm["after"]["pupil_energy_ratio"], 1.0, places=5)
        self.assertFalse(r_dm["stroke_clamped"])
        # Idempotency check on second pass
        r_dm2 = pe.optimize_scene(r_dm["scene"], "dm_strehl")
        self.assertTrue(r_dm2["ok"])
        self.assertAlmostEqual(r_dm2["after"]["strehl"], 1.0, places=4)
        self.assertEqual(r_dm2["dm_zernike_rad"], r_dm["dm_zernike_rad"])

        # 2. Reflection parity flip: DM -> reflective OAP (odd modes coma & astig45 invert sign!)
        ang_dm = pe.compute_auto_aim_angle(0.0, 250.0, 200.0, 550.0, 200.0)
        sc_dm_oap = {
            "name": "DM to OAP Parity Test",
            "table": {"width_mm": 900.0, "height_mm": 600.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 400.0, "angle_deg": -90.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 5.0, "w0_mm": 5.0, "m2": 1.0},
                },
                {
                    "id": "dm1", "type": "deformable_mirror", "label": "DM1", "x": 100.0, "y": 200.0, "angle_deg": 45.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 12.0,
                    "params": {"reflectivity_pct": 99.0},
                },
                {
                    "id": "oap1", "type": "oap", "label": "OAP1", "x": 500.0, "y": 200.0, "angle_deg": 135.0,
                    "diameter_mm": 76.2, "clear_aperture_mm": 70.0, "thickness_mm": 16.0, "focal_length_mm": 250.0,
                    "params": {
                        "efl_mm": 250.0, "oaa_deg": 90.0,
                        "defocus_rad": 0.50, "astig_rad": -0.40, "astig45_rad": 0.65, "coma_rad": -0.75, "spherical_rad": 0.30,
                    },
                },
                {
                    "id": "cam1", "type": "camera", "label": "Cam", "x": 500.0, "y": 450.0, "angle_deg": -90.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        r_par = pe.optimize_scene(sc_dm_oap, "dm_strehl", detector_id="cam1")
        self.assertTrue(r_par["ok"])
        self.assertTrue(r_par["converged"])
        self.assertAlmostEqual(r_par["parity_jacobian"]["defocus_rad"], 1.0, places=3)
        self.assertAlmostEqual(r_par["parity_jacobian"]["astig45_rad"], -1.0, places=3)
        self.assertAlmostEqual(r_par["parity_jacobian"]["coma_rad"], -1.0, places=3)
        self.assertAlmostEqual(r_par["after"]["strehl"], 1.0, places=4)
        self.assertAlmostEqual(r_par["dm_zernike_rad"]["coma_rad"], -0.75, places=4)
        self.assertAlmostEqual(r_par["dm_zernike_rad"]["astig45_rad"], 0.65, places=4)

        # 3. Actuator stroke saturation (+/-10 rad)
        sc_sat = copy.deepcopy(p_ao)
        for el in sc_sat["elements"]:
            if el["id"] == "lens_focus":
                el["params"]["defocus_rad"] = 14.0
        r_sat = pe.optimize_scene(sc_sat, "dm_strehl")
        self.assertTrue(r_sat["ok"])
        self.assertTrue(r_sat["stroke_clamped"])
        self.assertAlmostEqual(r_sat["dm_zernike_rad"]["defocus_rad"], -10.0, places=4)
        self.assertLessEqual(r_sat["after"]["strehl"], 1.0001)
        self.assertGreater(r_sat["after"]["strehl"], r_sat["before"]["strehl"])

        # 4. Treacy grating-pair zero-GDD auto-tuner (perturbed +48,000 fs^2 off optimum!)
        sc_gdd = copy.deepcopy(p_grat)
        sc_gdd["elements"][0]["params"]["initial_gdd_fs2"] = 410000.0
        r_gdd = pe.optimize_scene(sc_gdd, "compress_gdd")
        self.assertTrue(r_gdd["ok"])
        self.assertTrue(r_gdd["converged"])
        self.assertGreater(abs(r_gdd["before"]["total_gdd_fs2"]), 40000.0)
        self.assertLess(abs(r_gdd["after"]["total_gdd_fs2"]), 1.0)
        self.assertAlmostEqual(r_gdd["after"]["output_pulse_fs"], 30.0, delta=0.2)
        self.assertEqual(r_gdd["trace"]["summary"]["blocked_count"], 0)
        self.assertEqual(r_gdd["trace"]["summary"]["mount_collision_count"], 0)
        # G1 must remain stationary while G2 + downstream optics translate rigidly
        g1_before = next(e for e in sc_gdd["elements"] if e["id"] == "g1_comp")
        g1_after = next(e for e in r_gdd["scene"]["elements"] if e["id"] == "g1_comp")
        self.assertAlmostEqual(g1_before["x"], g1_after["x"], places=4)
        self.assertAlmostEqual(g1_before["y"], g1_after["y"], places=4)

        # 5. 2-Lens relay target beam diameter (16 mm -> 12 mm exact + catalog snap + fail-closed DANGER guard)
        r_dia = pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=12.0)
        self.assertTrue(r_dia["ok"])
        self.assertTrue(r_dia["converged"])
        self.assertAlmostEqual(r_dia["after"]["beam_dia_mm"], 12.0, delta=0.15)
        self.assertAlmostEqual(r_dia["f2_after_mm"], 300.0, delta=1.0)

        r_snap = pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=11.6, snap_efl=True)
        self.assertTrue(r_snap["ok"])
        self.assertEqual(r_snap["f2_after_mm"], 300.0)

        # Fail closed when requested diameter clips the camera aperture into DANGER or overflows table
        r_overflow = pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=60.0)
        self.assertFalse(r_overflow["ok"])

        # Invalid parameters raise ValueError
        with self.assertRaises(ValueError):
            pe.optimize_scene(p_relay, "unknown_goal")
        with self.assertRaises(ValueError):
            pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=-5.0)
        with self.assertRaises(ValueError):
            pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=float("nan"))

    def test_v19_codex_p0_p1_p2_regressions(self) -> None:
        all_p = presets.list_presets()
        p_relay, p_ao, p_grat = all_p[0], all_p[3], all_p[4]

        # P0 #1: Non-finite NaN lens defocus & NaN CW LIDT rejected cleanly
        sc_nan = copy.deepcopy(p_ao)
        for el in sc_nan["elements"]:
            if el["id"] == "lens_focus":
                el["params"]["defocus_rad"] = "NaN"
        with self.assertRaises(ValueError):
            pe.optimize_scene(sc_nan, "dm_strehl")

        # Non-finite cw_lidt_w_cm2 must never mask a 40,000% CW DANGER as OK
        sc_cw_nan = {
            "name": "CW NaN Guard",
            "table": {"width_mm": 600.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 50000.0, "w0_mm": 0.1, "m2": 1.0},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 200.0, "y": 150.0, "angle_deg": 180.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 18.0,
                    "params": {"cw_lidt_w_cm2": "NaN"},
                },
            ],
        }
        tr_cw_nan = pe.trace_scene(sc_cw_nan)
        cam_hit = next(h for h in tr_cw_nan["hits"] if h["element_id"] == "cam")
        self.assertEqual(cam_hit["status"], "DANGER")
        self.assertTrue(math.isfinite(cam_hit["lidt_pct"]))

        # P0 #2: Per-element safety check blocks relay trade-off that creates a new camera LIDT DANGER
        sc_trade = copy.deepcopy(p_relay)
        sc_trade["elements"][0]["params"]["energy_mj"] = 350.0
        for el in sc_trade["elements"]:
            if el["id"] == "cam_exit":
                el["lidt_j_cm2"] = 0.8
        # Tightening beam to 6 mm pushes camera fluence over 0.8 J/cm^2 -> must fail closed!
        r_trade = pe.optimize_scene(sc_trade, "target_beam_diameter", target_dia_mm=6.0)
        self.assertFalse(r_trade["ok"])

        # P1 #1: 1:1 4f Keplerian relay inverts pupil (x,y)->(-x,-y), flipping coma sign!
        sc_4f_dm = {
            "name": "4f Pupil Inversion DM Test",
            "table": {"width_mm": 1400.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 400.0, "angle_deg": -90.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 5.0, "w0_mm": 4.0, "m2": 1.0},
                },
                {
                    "id": "dm", "type": "deformable_mirror", "label": "DM", "x": 100.0, "y": 200.0, "angle_deg": 45.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 12.0, "params": {},
                },
                {
                    "id": "l1", "type": "lens", "label": "L1", "x": 300.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 8.0, "focal_length_mm": 150.0, "params": {},
                },
                {
                    "id": "l2", "type": "lens", "label": "L2", "x": 600.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 8.0, "focal_length_mm": 150.0, "params": {},
                },
                {
                    "id": "l3", "type": "lens", "label": "L3 Focus", "x": 850.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 8.0, "focal_length_mm": 200.0,
                    "params": {"coma_rad": 0.50, "defocus_rad": 0.30},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 1050.0, "y": 200.0, "angle_deg": 180.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        r_4f = pe.optimize_scene(sc_4f_dm, "dm_strehl", detector_id="cam")
        self.assertTrue(r_4f["ok"])
        self.assertAlmostEqual(r_4f["parity_jacobian"]["coma_rad"], -1.0, places=3)
        self.assertAlmostEqual(r_4f["parity_jacobian"]["defocus_rad"], 1.0, places=3)
        self.assertAlmostEqual(r_4f["dm_zernike_rad"]["coma_rad"], 0.50, places=4)
        self.assertAlmostEqual(r_4f["dm_zernike_rad"]["defocus_rad"], -0.30, places=4)
        self.assertAlmostEqual(r_4f["after"]["strehl"], 1.0, places=4)

        # P1 #2: Ideal lens with empty params={} must NOT invent fake aberrations
        sc_ideal = copy.deepcopy(p_ao)
        for el in sc_ideal["elements"]:
            if el["id"] == "lens_focus":
                el["params"] = {"transmission_pct": 99.2}
        r_ideal = pe.optimize_scene(sc_ideal, "dm_strehl")
        self.assertTrue(r_ideal["ok"])
        self.assertAlmostEqual(r_ideal["before"]["strehl"], 1.0, places=4)
        self.assertTrue(all(abs(v) < 1e-6 for v in r_ideal["dm_zernike_rad"].values()))

        # P1 #3: Unknown detector_id or optic/detector with no focusing optic on its path (e.g. bs_wfs) must fail closed
        self.assertFalse(pe.optimize_scene(p_ao, "dm_strehl", detector_id="nonexistent_cam")["ok"])
        self.assertFalse(pe.optimize_scene(p_ao, "dm_strehl", detector_id="bs_wfs")["ok"])

        # P1 #4: Non-parallel grating pair must NOT be accepted as a Treacy compressor
        sc_nonpar = copy.deepcopy(p_grat)
        for el in sc_nonpar["elements"]:
            if el["id"] == "g2_comp":
                el["angle_deg"] = float(el["angle_deg"]) + 10.0
        self.assertFalse(pe.optimize_scene(sc_nonpar, "compress_gdd")["ok"])

        # P1 #5 & P2 #5: Relay already at target diameter stays unchanged, and snap updates BOM part_hint
        tr_rel = pe.trace_scene(p_relay)
        cur_dia = next(h for h in tr_rel["hits"] if h["element_id"] == "cam_exit")["beam_dia_mm"]
        r_same = pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=cur_dia)
        self.assertTrue(r_same["ok"])
        self.assertTrue(r_same["converged"])
        self.assertEqual(r_same["moved_ids"], [])

        r_snap_bom = pe.optimize_scene(p_relay, "target_beam_diameter", target_dia_mm=12.0, snap_efl=True)
        self.assertTrue(r_snap_bom["ok"])
        l2_bom = next(e for e in r_snap_bom["scene"]["elements"] if e["id"] == "l2_collim")
        self.assertIn("300 mm", l2_bom["params"]["part_hint"])

        # P2 #3: Strict boolean flag parser rejects string 'false' as False
        self.assertFalse(pe.parse_bool_flag("false"))
        self.assertFalse(pe.parse_bool_flag("0"))
        self.assertTrue(pe.parse_bool_flag("true"))

        # Sign-off regressions:
        # 1. Overflowing string '1e309' caught by finiteness validator
        sc_ovf = copy.deepcopy(p_ao)
        sc_ovf["elements"][0]["params"]["power_mw"] = "1e309"
        with self.assertRaises(ValueError):
            pe.optimize_scene(sc_ovf, "dm_strehl")

        # 2. Symmetric 4f relay with L2->L3 = 250 mm (> f2=150 mm) must NOT double-flip coma at L2's collimated waist!
        sc_sym_4f = copy.deepcopy(sc_4f_dm)
        sc_sym_4f["elements"][4]["x"] = 900.0  # 300 mm after L2(x=600) > f2(150 mm)!
        sc_sym_4f["elements"][5]["x"] = 1100.0
        r_sym = pe.optimize_scene(sc_sym_4f, "dm_strehl", detector_id="cam")
        self.assertTrue(r_sym["ok"])
        self.assertAlmostEqual(r_sym["parity_jacobian"]["coma_rad"], -1.0, places=3)
        self.assertAlmostEqual(r_sym["dm_zernike_rad"]["coma_rad"], 0.50, places=4)
        self.assertAlmostEqual(r_sym["after"]["strehl"], 1.0, places=4)

        # 3. Shared detector in compress_gdd with a second zero-GDD laser must still report true compressor GDD
        sc_shared = copy.deepcopy(p_grat)
        sc_shared["elements"][0]["params"]["initial_gdd_fs2"] = 390000.0  # +28,000 fs^2 off-zero
        for el in sc_shared["elements"]:
            if el.get("type") in ("camera", "target"):
                el["diameter_mm"] = 120.0
                el["clear_aperture_mm"] = 110.0
        sc_shared["elements"].append({
            "id": "src_probe", "type": "laser_source", "label": "Zero-GDD Probe", "x": 1150.0, "y": 291.0, "angle_deg": 180.0,
            "diameter_mm": 20.0, "clear_aperture_mm": 15.0, "thickness_mm": 30.0,
            "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 0.5, "w0_mm": 1.0, "m2": 1.0, "initial_gdd_fs2": 0.0},
        })
        r_sh = pe.optimize_scene(sc_shared, "compress_gdd")
        self.assertTrue(r_sh["ok"], msg=f"Shared detector compress_gdd failed: {r_sh.get('error')}")
        self.assertGreater(abs(r_sh["before"]["total_gdd_fs2"]), 20000.0)
        self.assertLess(abs(r_sh["after"]["total_gdd_fs2"]), 1.0)

    def test_v20_16bit_tiff_and_annular_beam_profiler(self) -> None:
        import io
        from PIL import Image

        # 1. Construct a genuine raw unsigned 16-bit (uint16) annular TIFF with known outer 2w=12.0 mm,
        #    inner hole D=4.8 mm, and deliberate hole offset (+0.30, -0.20) mm — ZERO smoothing!
        n_px = 160
        px_um = 150.0  # 0.15 mm/px -> 24 mm FOV
        px_mm = px_um * 1e-3
        coords = (np.arange(n_px, dtype=np.float64) - 0.5 * (n_px - 1)) * px_mm
        XX, YY = np.meshgrid(coords, coords)
        w_outer = 6.0  # outer 2w = 12.0 mm
        r_hole = 2.4   # inner hole D = 4.8 mm
        hx_true, hy_true = 0.30, -0.20
        arr_f = 58000.0 * np.exp(-2.0 * ((XX ** 2 + YY ** 2) / (w_outer ** 2)))
        arr_f = np.where(np.hypot(XX - hx_true, YY - hy_true) >= r_hole, arr_f, 0.0)
        arr_u16 = np.clip(np.round(arr_f), 0, 65535).astype(np.uint16)

        buf = io.BytesIO()
        Image.fromarray(arr_u16).save(buf, format="TIFF")
        tiff_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        res = pe.analyze_measured_beam_profile(
            image_base64=tiff_b64,
            pixel_um=px_um,
            sim_dia_x_mm=12.0,
            sim_dia_y_mm=12.0,
            profile_mode="annular",
            sim_hole_dia_mm=4.8,
        )
        self.assertTrue(res["raw_unsmoothed"])
        self.assertEqual(res["bit_depth"], 16)
        self.assertEqual(res["source_kind"], "uploaded_tiff_16bit")
        self.assertGreater(res["metrics"]["raw_peak_adu"], 40000.0)
        ann = res["metrics"]["annular"]
        self.assertTrue(ann["has_central_hole"])
        self.assertAlmostEqual(ann["outer_dia_mm"], 12.0, delta=0.5)
        self.assertAlmostEqual(ann["inner_hole_dia_mm"], 4.8, delta=0.4)
        self.assertAlmostEqual(ann["obscuration_ratio"], 0.40, delta=0.05)
        self.assertAlmostEqual(ann["hole_dx_mm"], hx_true, delta=0.15)
        self.assertAlmostEqual(ann["hole_dy_mm"], hy_true, delta=0.15)
        self.assertAlmostEqual(ann["concentricity_offset_mm"], math.hypot(hx_true, hy_true), delta=0.15)
        self.assertGreater(ann["center_extinction_pct"], 95.0)
        self.assertGreater(res["metrics"]["r2_x"], 0.65)

        # 1b. Concentric 16-bit annular TIFF achieves R^2 > 0.95 and concentricity < 0.10 mm
        arr_c = 58000.0 * np.exp(-2.0 * ((XX ** 2 + YY ** 2) / (w_outer ** 2)))
        arr_c = np.where(np.hypot(XX, YY) >= r_hole, arr_c, 0.0)
        buf_c = io.BytesIO()
        Image.fromarray(np.clip(np.round(arr_c), 0, 65535).astype(np.uint16)).save(buf_c, format="TIFF")
        res_c = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_c.getvalue()).decode("ascii"),
            pixel_um=px_um, sim_dia_x_mm=12.0, sim_dia_y_mm=12.0, profile_mode="annular", sim_hole_dia_mm=4.8,
        )
        self.assertLess(res_c["metrics"]["annular"]["concentricity_offset_mm"], 0.10)
        self.assertGreater(res_c["metrics"]["r2_x"], 0.95)

        # 2. Synthetic 16-bit raw annular sample mode (includes intentional realistic concentricity offset)
        res_s = pe.analyze_measured_beam_profile(
            sample_mode=True,
            sim_dia_x_mm=16.0,
            sim_dia_y_mm=16.0,
            profile_mode="annular",
            sim_hole_dia_mm=7.07,
        )
        self.assertEqual(res_s["bit_depth"], 16)
        self.assertTrue(res_s["metrics"]["annular"]["has_central_hole"])
        self.assertGreater(res_s["metrics"]["annular"]["concentricity_offset_mm"], 0.15)
        self.assertGreater(res_s["metrics"]["r2_x"], 0.65)

        # 3. Solid Gaussian beam analyzed in annular mode must report has_central_hole=False
        res_g = pe.analyze_measured_beam_profile(sample_mode=True, sim_dia_x_mm=8.0, profile_mode="gaussian")
        self.assertNotIn("annular", res_g["metrics"])
        res_g_in_ann = pe.analyze_measured_beam_profile(
            csv_text="\n".join(",".join(f"{v:.1f}" for v in row) for row in (3000.0 * np.exp(-2.0 * ((XX ** 2 + YY ** 2) / (4.0 ** 2))))[::4, ::4]),
            pixel_um=px_um * 4.0,
            sim_dia_x_mm=8.0,
            profile_mode="annular",
        )
        self.assertFalse(res_g_in_ann["metrics"]["annular"]["has_central_hole"])
        self.assertEqual(res_g_in_ann["metrics"]["annular"]["inner_hole_dia_mm"], 0.0)

        # 4. Invalid profile_mode raises ValueError
        with self.assertRaises(ValueError):
            pe.analyze_measured_beam_profile(sample_mode=True, profile_mode="bogus_mode")

        # 5. Codex v2.0.0 Part A P1/P2 regressions:
        # 5a. Displaced Gaussian ring (r0=40 px, w_ring=10 px at 10 um/px): outer_dia >= inner_dia, area_obsc <= 100%
        n_ring = 160
        px_r = 10.0
        px_r_mm = px_r * 1e-3
        cr = (np.arange(n_ring, dtype=np.float64) - 0.5 * (n_ring - 1))
        RX, RY = np.meshgrid(cr, cr)
        RR = np.hypot(RX, RY)
        ring_img = np.clip(np.round(60000.0 * np.exp(-2.0 * (((RR - 40.0) / 10.0) ** 2))), 0, 65535).astype(np.uint16)
        buf_r = io.BytesIO()
        Image.fromarray(ring_img).save(buf_r, format="TIFF")
        res_ring = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_r.getvalue()).decode("ascii"),
            pixel_um=px_r, sim_dia_x_mm=1.0, profile_mode="annular", sim_hole_dia_mm=0.68,
        )
        ann_r = res_ring["metrics"]["annular"]
        self.assertTrue(ann_r["has_central_hole"])
        self.assertGreater(ann_r["outer_dia_mm"], ann_r["inner_hole_dia_mm"])
        self.assertLessEqual(ann_r["area_obscuration_pct"], 100.0)
        self.assertAlmostEqual(ann_r["outer_dia_mm"], 1.00, delta=0.06)
        self.assertAlmostEqual(ann_r["inner_hole_dia_mm"], 0.68, delta=0.06)

        # 5b. Sparse ring in large 513x513 image (99.5th percentile == 0) must still be detected cleanly
        n_sp = 513
        cs = np.arange(n_sp, dtype=np.float64) - 256.0
        SX, SY = np.meshgrid(cs, cs)
        SR = np.hypot(SX, SY)
        sp_img = np.where((SR >= 10.0) & (SR <= 15.0), 65535, 0).astype(np.uint16)
        buf_sp = io.BytesIO()
        Image.fromarray(sp_img).save(buf_sp, format="TIFF")
        res_sp = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_sp.getvalue()).decode("ascii"),
            pixel_um=10.0, sim_dia_x_mm=0.30, profile_mode="annular", sim_hole_dia_mm=0.20,
        )
        self.assertTrue(res_sp["metrics"]["annular"]["has_central_hole"])
        self.assertAlmostEqual(res_sp["metrics"]["annular"]["inner_hole_dia_mm"], 0.20, delta=0.03)
        self.assertAlmostEqual(res_sp["metrics"]["annular"]["outer_dia_mm"], 0.30, delta=0.03)

        # 5c. Centered even 128x128 beam with 60% core transmission must NOT falsely report 100% extinction or a hole
        n_ev = 128
        ce_c = np.arange(n_ev, dtype=np.float64) - 63.5
        EX, EY = np.meshgrid(ce_c, ce_c)
        ER = np.hypot(EX, EY)
        ev_f = 50000.0 * np.exp(-2.0 * ((ER / 35.0) ** 2))
        ev_f = np.where(ER < 10.0, 0.60 * 50000.0, ev_f)
        buf_ev = io.BytesIO()
        Image.fromarray(np.clip(np.round(ev_f), 0, 65535).astype(np.uint16)).save(buf_ev, format="TIFF")
        res_ev = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_ev.getvalue()).decode("ascii"),
            pixel_um=10.0, sim_dia_x_mm=0.70, profile_mode="annular", sim_hole_dia_mm=0.20,
        )
        self.assertFalse(res_ev["metrics"]["annular"]["has_central_hole"])
        self.assertLess(res_ev["metrics"]["annular"]["center_extinction_pct"], 50.0)

        # 5d. Heavily eccentric hole (Gaussian w=40 px, hole r=20 px, offset=15 px at 10 um/px)
        ec_f = 55000.0 * np.exp(-2.0 * ((RR / 40.0) ** 2))
        ec_f = np.where(np.hypot(RX - 15.0, RY) >= 20.0, ec_f, 0.0)
        buf_ec = io.BytesIO()
        Image.fromarray(np.clip(np.round(ec_f), 0, 65535).astype(np.uint16)).save(buf_ec, format="TIFF")
        res_ec = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_ec.getvalue()).decode("ascii"),
            pixel_um=10.0, sim_dia_x_mm=0.80, profile_mode="annular", sim_hole_dia_mm=0.40,
        )
        ann_ec = res_ec["metrics"]["annular"]
        self.assertTrue(ann_ec["has_central_hole"])
        self.assertAlmostEqual(ann_ec["outer_dia_mm"], 0.80, delta=0.04)
        self.assertAlmostEqual(ann_ec["inner_hole_dia_mm"], 0.40, delta=0.04)
        self.assertAlmostEqual(ann_ec["concentricity_offset_mm"], 0.15, delta=0.03)

        # 5d2. Broad displaced Gaussian ring (r0=40 px, w_ring=32 px at 10 um/px -> outer 1.44 mm)
        n_br = 200
        cbr = np.arange(n_br, dtype=np.float64) - 0.5 * (n_br - 1)
        BX, BY = np.meshgrid(cbr, cbr)
        BR = np.hypot(BX, BY)
        br_img = np.clip(np.round(60000.0 * np.exp(-2.0 * (((BR - 40.0) / 32.0) ** 2))), 0, 65535).astype(np.uint16)
        buf_br = io.BytesIO()
        Image.fromarray(br_img).save(buf_br, format="TIFF")
        res_br = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_br.getvalue()).decode("ascii"),
            pixel_um=10.0, sim_dia_x_mm=1.44, profile_mode="annular", sim_hole_dia_mm=0.40,
        )
        self.assertAlmostEqual(res_br["metrics"]["annular"]["outer_dia_mm"], 1.44, delta=0.08)

        # 5d3. Off-center sparse 513x513 ring with 1 ADU uniform background
        SR_off = np.hypot(SX - 50.0, SY)
        sp_bg = np.where((SR_off >= 10.0) & (SR_off <= 15.0), 65535, 1).astype(np.uint16)
        buf_spbg = io.BytesIO()
        Image.fromarray(sp_bg).save(buf_spbg, format="TIFF")
        res_spbg = pe.analyze_measured_beam_profile(
            image_base64=base64.b64encode(buf_spbg.getvalue()).decode("ascii"),
            pixel_um=10.0, sim_dia_x_mm=0.30, profile_mode="annular", sim_hole_dia_mm=0.20,
        )
        self.assertTrue(res_spbg["metrics"]["annular"]["has_central_hole"])
        self.assertAlmostEqual(res_spbg["metrics"]["annular"]["outer_dia_mm"], 0.30, delta=0.04)
        self.assertLess(res_spbg["metrics"]["annular"]["concentricity_offset_mm"], 0.03)

        # 5e. 1D CSV in annular mode preserves annular simulated hole cutout and hole-invariant outer diameter
        csv_1d_ann = "\n".join(f"{x},{v}" for x, v in [(-3, 0), (-2, 1), (-1, 0), (0, 0), (1, 0), (2, 1), (3, 0)])
        res_1d_ann = pe.analyze_measured_beam_profile(
            csv_text=csv_1d_ann, sim_dia_x_mm=6.0, profile_mode="annular", sim_hole_dia_mm=2.0,
        )
        self.assertIn("annular", res_1d_ann["metrics"])
        self.assertTrue(res_1d_ann["metrics"]["annular"]["has_central_hole"])
        self.assertEqual(res_1d_ann["slices"]["sim_x"][3], 0.0)

        xs_g1d = np.linspace(-8.0, 8.0, 161)
        vals_g1d = np.where(np.abs(xs_g1d) >= 2.0, np.exp(-2.0 * ((xs_g1d / 3.0) ** 2)), 0.0)
        csv_g1d = "\n".join(f"{x:.3f},{v:.6f}" for x, v in zip(xs_g1d, vals_g1d))
        res_g1d = pe.analyze_measured_beam_profile(
            csv_text=csv_g1d, sim_dia_x_mm=6.0, profile_mode="annular", sim_hole_dia_mm=4.0,
        )
        self.assertAlmostEqual(res_g1d["metrics"]["annular"]["outer_dia_mm"], 6.0, delta=0.15)

        # 5f. Explicit sim_hole_dia_mm >= 95% of sim_dia_x_mm raises ValueError instead of silent rewrite
        with self.assertRaises(ValueError):
            pe.analyze_measured_beam_profile(sample_mode=True, sim_dia_x_mm=4.0, profile_mode="annular", sim_hole_dia_mm=3.9)

        # 5g. Waveplate angle modulo 180 deg prevents huge-angle range-reduction drift; snap_standard_efl finite on 1e308
        jp0, js0 = pe.apply_waveplate_jones(1.0 + 0.0j, 0.0j, "qwp", 0.0)
        jp_big, js_big = pe.apply_waveplate_jones(1.0 + 0.0j, 0.0j, "qwp", 1589629930973429760.0)
        self.assertAlmostEqual(abs(jp0), abs(jp_big), places=6)
        self.assertAlmostEqual(abs(js0), abs(js_big), places=6)
        efl_big = pe.snap_standard_efl(1e308)
        self.assertTrue(math.isfinite(efl_big["delta_pct"]))

    def test_v201_dm_oblique_incidence_and_underfill_audit_and_preset4_geometry(self) -> None:
        # 1. Preset 4 must use textbook near-normal DM incidence (<= 10 deg), proper pupil fill (60-75%),
        #    and an exact 2:1 demagnifying 4f pupil relay to cam_shwfs with zero warnings/collisions.
        p_ao = next(p for p in presets.list_presets() if p["id"] == "adaptive_optics_focusing_635nm")
        tr_ao = pe.trace_scene(p_ao)
        self.assertEqual(tr_ao["summary"]["blocked_count"], 0)
        self.assertEqual(tr_ao["summary"]["dangers_count"], 0)
        self.assertEqual(tr_ao["summary"]["warnings_count"], 0)
        self.assertEqual(tr_ao["summary"]["mount_collision_count"], 0)
        self.assertEqual(tr_ao["summary"]["beam_clearance_count"], 0)

        dm_hit = next(h for h in tr_ao["hits"] if h["element_id"] == "dm_main")
        self.assertLess(dm_hit["inc_angle_deg"], 10.0)
        self.assertGreaterEqual(dm_hit["ca_fill_pct"], 60.0)
        self.assertLessEqual(dm_hit["ca_fill_pct"], 75.0)
        self.assertFalse(dm_hit["dm_audit"]["warn_oblique"])
        self.assertFalse(dm_hit["dm_audit"]["warn_underfill"])
        self.assertGreater(dm_hit["dm_audit"]["opd_efficiency_pct"], 98.0)

        wfs_hit = next(h for h in tr_ao["hits"] if h["element_id"] == "cam_shwfs")
        self.assertAlmostEqual(wfs_hit["beam_dia_mm"], 6.5, delta=0.25)

        # 2. 45-deg oblique DM triggers explicit oblique-incidence WARN (cos 45 deg = 70.7% OPD, 1.414x elongation)
        sc_45 = {
            "name": "Oblique 45-deg DM Audit",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 6.0, "m2": 1.0},
                },
                {
                    "id": "dm_oblique", "type": "deformable_mirror", "label": "DM 45", "x": 300.0, "y": 200.0, "angle_deg": 135.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 14.0, "params": {},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 300.0, "y": 350.0, "angle_deg": -90.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        tr_45 = pe.trace_scene(sc_45)
        h45 = next(h for h in tr_45["hits"] if h["element_id"] == "dm_oblique")
        self.assertEqual(h45["status"], "WARN")
        self.assertTrue(h45["dm_audit"]["warn_oblique"])
        self.assertTrue(h45["dm_audit"]["warn_underfill"])
        self.assertAlmostEqual(h45["dm_audit"]["opd_efficiency_pct"], 70.7, delta=0.3)
        self.assertAlmostEqual(h45["dm_audit"]["footprint_elongation"], 1.414, delta=0.01)

    def test_v210_alignment_dof_audit_and_2mirror_beam_walk_solver(self) -> None:
        all_p = presets.list_presets()
        p_relay, p_oap, p_ao, p_grat, p_pbs = all_p[0], all_p[1], all_p[3], all_p[4], all_p[6]

        # 1. All 5 kinematic-steering presets report OK alignment_dof (>= 2 mirrors, >= 50 mm lever)
        for pname, sc_p, crit_id in [
            ("Preset 1", p_relay, "pinhole_sf"),
            ("Preset 2", p_oap, "oap_focus"),
            ("Preset 4", p_ao, "dm_main"),
            ("Preset 5", p_grat, "g1_comp"),
            ("Preset 7", p_pbs, "pbs_iso"),
        ]:
            tr = pe.trace_scene(sc_p)
            dof_rows = tr["mechanical_audit"]["alignment_dof"]
            row = next((r for r in dof_rows if r["element_id"] == crit_id), None)
            self.assertIsNotNone(row, msg=f"{pname} missing alignment_dof entry for '{crit_id}'")
            assert row is not None
            self.assertEqual(row["status"], "OK", msg=f"{pname} '{crit_id}' DOF={row}")
            self.assertGreaterEqual(row["steering_count"], 2)
            self.assertGreaterEqual(row["lever_arm_mm"], 50.0)

        # 2. UNDERDETERMINED (< 2 steering mirrors) and SHORT_LEVER (< 50 mm lever) detection
        sc_under = {
            "name": "No-Steering DM",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 3.0, "m2": 1.0},
                },
                {
                    "id": "dm0", "type": "deformable_mirror", "label": "DM", "x": 350.0, "y": 200.0, "angle_deg": 175.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 14.0, "params": {},
                },
            ],
        }
        tr_u = pe.trace_scene(sc_under)
        self.assertEqual(tr_u["summary"]["alignment_dof_issue_count"], 1)
        self.assertEqual(tr_u["mechanical_audit"]["alignment_dof"][0]["status"], "UNDERDETERMINED")

        sc_short = copy.deepcopy(p_relay)
        # Move m1_fold close to m2_fold (35 mm lever < 50 mm)
        for el in sc_short["elements"]:
            if el["id"] == "src_ti_saph":
                el["y"] = 365.0
            elif el["id"] == "m1_fold":
                el["y"] = 365.0
        tr_s = pe.trace_scene(sc_short)
        ph_row = next(r for r in tr_s["mechanical_audit"]["alignment_dof"] if r["element_id"] == "pinhole_sf")
        self.assertEqual(ph_row["status"], "SHORT_LEVER")
        self.assertLess(ph_row["lever_arm_mm"], 50.0)

        # 3. Analytical 2-mirror beam_walk converges to < 0.01 mm & < 0.005 deg across collinear AND reflective DM presets
        for pname, sc_base, dy, da in [
            ("Preset 1 Relay", p_relay, 2.5, 1.2),
            ("Preset 2 OAP", p_oap, 2.5, 1.2),
            ("Preset 4 AO DM", p_ao, 1.5, 0.5),
            ("Preset 5 Grating", p_grat, 2.5, 1.2),
            ("Preset 7 PBS", p_pbs, 2.5, 1.2),
        ]:
            sc_pert = copy.deepcopy(sc_base)
            src = next(e for e in sc_pert["elements"] if e["type"] == "laser_source")
            src["y"] = float(src["y"]) + dy
            src["angle_deg"] = float(src["angle_deg"]) + da
            res = pe.optimize_scene(sc_pert, "beam_walk")
            self.assertTrue(res["ok"] and res["converged"], msg=f"{pname} beam_walk failed: {res.get('error')}")
            self.assertLess(res["after"]["near_offset_mm"], 0.01)
            self.assertLess(res["after"]["far_offset_mm"], 0.01)
            self.assertLess(res["after"]["pointing_err_deg"], 0.005)
            # Only the 2 steering mirror angles changed!
            m_set = set(res["mirror_ids"])
            for e0, e1 in zip(sc_pert["elements"], res["scene"]["elements"]):
                if e0["id"] in m_set:
                    self.assertEqual(e0["x"], e1["x"])
                    self.assertEqual(e0["y"], e1["y"])
                else:
                    self.assertEqual(e0, e1)

        # 4. Fail-closed checks: beam completely missing M1 aperture, < 2 mirrors, and invalid mirror_ids/target_ids
        sc_miss = copy.deepcopy(p_relay)
        sc_miss["elements"][0]["y"] = float(sc_miss["elements"][0]["y"]) + 40.0  # exceeds M1 radius (25.4 mm)
        r_miss = pe.optimize_scene(sc_miss, "beam_walk")
        self.assertFalse(r_miss["ok"])
        self.assertFalse(pe.optimize_scene(sc_under, "beam_walk")["ok"])
        with self.assertRaises(ValueError):
            pe.optimize_scene(p_relay, "beam_walk", mirror_ids=["only_one"])
        with self.assertRaises(ValueError):
            pe.optimize_scene(p_relay, "beam_walk", target_ids=[123, 456])  # type: ignore[list-item]

    def test_v210_codex_p0_p1_regressions(self) -> None:
        all_p = presets.list_presets()
        p_relay, p_ao, p_grat, p_pbs = all_p[0], all_p[3], all_p[4], all_p[6]

        # P0-1a & P0-1b: Beam-walk must fail closed when M1 or target clear aperture fill > 95%
        sc_m1_clip = copy.deepcopy(p_relay)
        sc_m1_clip["elements"][0]["y"] = float(sc_m1_clip["elements"][0]["y"]) + 17.0
        r_m1_clip = pe.optimize_scene(sc_m1_clip, "beam_walk")
        self.assertFalse(r_m1_clip["ok"], msg="Should fail closed when M1 CA fill > 95%")

        sc_l1_clip = copy.deepcopy(p_relay)
        for el in sc_l1_clip["elements"]:
            if el["id"] == "l1_input":
                el["clear_aperture_mm"] = 4.0
        r_l1_clip = pe.optimize_scene(sc_l1_clip, "beam_walk")
        self.assertFalse(r_l1_clip["ok"], msg="Should fail closed when L1 CA fill > 95%")

        # P0-2: Physical 0.15 mm pinhole blocks ray offset 0.16 mm (> 0.075 mm radius)
        sc_ph = copy.deepcopy(p_relay)
        sc_ph["elements"][0]["y"] = float(sc_ph["elements"][0]["y"]) + 2.5
        sc_ph["elements"][0]["angle_deg"] = 1.1
        for el in sc_ph["elements"]:
            if el["id"] == "m1_fold":
                el["angle_deg"] = 136.29253
            elif el["id"] == "m2_fold":
                el["angle_deg"] = -44.23456
        tr_ph = pe.trace_scene(sc_ph)
        ph_hit = next(h for h in tr_ph["hits"] if h["element_id"] == "pinhole_sf")
        self.assertEqual(ph_hit["status"], "BLOCKED")
        self.assertFalse(any(h["element_id"] == "cam_exit" for h in tr_ph["hits"]))

        # P0-3: Multi-source bench cannot cross-pollinate near/far hits across different sources
        sc_multi = copy.deepcopy(p_relay)
        sc_multi["elements"][0]["y"] = float(sc_multi["elements"][0]["y"]) + 2.5
        sc_multi["elements"][0]["angle_deg"] = 1.1
        # Add a second laser directly hitting l1_input dead center
        sc_multi["elements"].insert(0, {
            "id": "src_decoy", "type": "laser_source", "label": "Decoy", "x": 380.0, "y": 400.0, "angle_deg": 0.0,
            "diameter_mm": 20.0, "clear_aperture_mm": 15.0, "thickness_mm": 30.0,
            "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
        })
        r_ms = pe.optimize_scene(
            sc_multi, "beam_walk",
            mirror_ids=["m1_fold", "m2_fold"],
            target_ids=["l1_input", "pinhole_sf"],
        )
        # Either converges cleanly for the m1_fold source OR fails closed — never reports bogus 0 mm from decoy!
        if r_ms["ok"]:
            self.assertLess(r_ms["after"]["near_offset_mm"], 0.01)
            self.assertLess(r_ms["after"]["far_offset_mm"], 0.01)
            self.assertLess(r_ms["after"]["pointing_err_deg"], 0.01)

        # P0-5: Non-intentional CW beam dump hitting >100% CW limit must NOT be exempted by _audit_optimizer_safety
        sc_cw_dump = {
            "name": "CW Beam Dump Safety",
            "table": {"width_mm": 800.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "High CW", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 1.0e8, "w0_mm": 1.0, "m2": 1.0},
                },
                {
                    "id": "m1", "type": "flat_mirror", "label": "M1", "x": 250.0, "y": 150.0, "angle_deg": 135.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5,
                    "params": {"cw_lidt_w_cm2": 1.0e12},
                },
                {
                    "id": "m2", "type": "flat_mirror", "label": "M2", "x": 250.0, "y": 300.0, "angle_deg": -20.0,  # initially misses dump
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5,
                    "params": {"cw_lidt_w_cm2": 1.0e12},
                },
                {
                    "id": "f_win", "type": "filter", "label": "Win", "x": 450.0, "y": 300.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 3.0,
                    "params": {"cw_lidt_w_cm2": 1.0e12},
                },
                {
                    "id": "dump", "type": "target", "label": "CW Dump", "x": 650.0, "y": 300.0, "angle_deg": 180.0,
                    "diameter_mm": 40.0, "clear_aperture_mm": 35.0, "thickness_mm": 16.0,
                    "params": {"cw_lidt_w_cm2": 1.0e5},  # NO intentional_focus_target -> must fail closed!
                },
            ],
        }
        r_dump = pe.optimize_scene(sc_cw_dump, "beam_walk", mirror_ids=["m1", "m2"], target_ids=["f_win", "dump"])
        self.assertFalse(r_dump["ok"], msg="CW beam dump overload must fail closed without intentional_focus_target")

        # P1-1: Unsteered 2nd source hitting Preset 7 PBS must surface UNDERDETERMINED (worst branch)
        sc_pbs2 = copy.deepcopy(p_pbs)
        sc_pbs2["elements"].append({
            "id": "src_unsteered", "type": "laser_source", "label": "Unsteered", "x": 350.0, "y": 50.0, "angle_deg": 90.0,
            "diameter_mm": 25.0, "clear_aperture_mm": 15.0, "thickness_mm": 30.0,
            "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
        })
        tr_pbs2 = pe.trace_scene(sc_pbs2)
        pbs_dof = next(r for r in tr_pbs2["mechanical_audit"]["alignment_dof"] if r["element_id"] == "pbs_iso")
        self.assertEqual(pbs_dof["status"], "UNDERDETERMINED")

        # P1-2: 1:1 imaging lens midway between M1 and M2 (f=62.5 mm at 125/125 mm -> B12=0) flags UNDERDETERMINED
        sc_conj = {
            "name": "Conjugate Steering Mirrors",
            "table": {"width_mm": 900.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 100.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "m1", "type": "flat_mirror", "label": "M1", "x": 250.0, "y": 100.0, "angle_deg": 135.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "params": {},
                },
                {
                    "id": "l_img", "type": "lens", "label": "Imaging L (f=62.5)", "x": 250.0, "y": 225.0, "angle_deg": 90.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 6.0, "focal_length_mm": 62.5, "params": {},
                },
                {
                    "id": "m2", "type": "flat_mirror", "label": "M2", "x": 250.0, "y": 350.0, "angle_deg": -45.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "params": {},
                },
                {
                    "id": "dm0", "type": "deformable_mirror", "label": "DM", "x": 500.0, "y": 350.0, "angle_deg": 175.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 14.0, "params": {},
                },
            ],
        }
        tr_conj = pe.trace_scene(sc_conj)
        dm_conj_dof = next(r for r in tr_conj["mechanical_audit"]["alignment_dof"] if r["element_id"] == "dm0")
        self.assertEqual(dm_conj_dof["status"], "UNDERDETERMINED")
        self.assertLess(dm_conj_dof["lever_arm_mm"], 1.0)
        self.assertAlmostEqual(dm_conj_dof["geometric_lever_mm"], 250.0, delta=0.5)

        # P1-3: Exact grating first-target inversion on Preset 5 with target_ids=['g1_comp', 'g2_comp']
        sc_g_pert = copy.deepcopy(p_grat)
        sc_g_pert["elements"][0]["y"] = float(sc_g_pert["elements"][0]["y"]) + 2.0
        sc_g_pert["elements"][0]["angle_deg"] = 0.8
        r_g12 = pe.optimize_scene(sc_g_pert, "beam_walk", target_ids=["g1_comp", "g2_comp"])
        self.assertTrue(r_g12["ok"] and r_g12["converged"], msg=f"Grating beam_walk failed: {r_g12.get('error')}")
        self.assertLess(r_g12["after"]["near_offset_mm"], 0.01)
        self.assertLess(r_g12["after"]["far_offset_mm"], 0.01)

        # P1-6: Missing/duplicate element IDs and malformed target_ids raise ValueError (HTTP 400, never 500)
        sc_noid = copy.deepcopy(p_relay)
        sc_noid["elements"][1]["id"] = ""
        with self.assertRaises(ValueError):
            pe.optimize_scene(sc_noid, "beam_walk")
        sc_nomir = {"table": {"width_mm": 600, "height_mm": 400}, "elements": [copy.deepcopy(p_relay["elements"][0])]}
        with self.assertRaises(ValueError):
            pe.optimize_scene(sc_nomir, "beam_walk", target_ids=["only_one"])

        # P1-7: Reversed elements[] array order on Presets 4, 5, and 7 still solves automatically
        for pname, sc_base, dy, da in [
            ("Preset 4 reversed", p_ao, 1.5, 0.5),
            ("Preset 5 reversed", p_grat, 2.0, 0.9),
            ("Preset 7 reversed", p_pbs, 2.0, 0.9),
        ]:
            sc_rev = copy.deepcopy(sc_base)
            src_r = next(e for e in sc_rev["elements"] if e["type"] == "laser_source")
            src_r["y"] = float(src_r["y"]) + dy
            src_r["angle_deg"] = float(src_r["angle_deg"]) + da
            sc_rev["elements"].reverse()
            r_rev = pe.optimize_scene(sc_rev, "beam_walk")
            self.assertTrue(r_rev["ok"] and r_rev["converged"], msg=f"{pname} failed: {r_rev.get('error')}")
            self.assertLess(r_rev["after"]["near_offset_mm"], 0.01)
            self.assertLess(r_rev["after"]["far_offset_mm"], 0.01)

        # P2: Preset 5 exact slant separation == 260.000 mm
        g1_e = next(e for e in p_grat["elements"] if e["id"] == "g1_comp")
        g2_e = next(e for e in p_grat["elements"] if e["id"] == "g2_comp")
        self.assertAlmostEqual(math.hypot(g2_e["x"] - g1_e["x"], g2_e["y"] - g1_e["y"]), 260.0, delta=0.001)

        # --- Pass 2 Codex regressions ---
        # P0-A: High B-integral (>= 3 rad) must NEVER overwrite opaque aperture BLOCKED status, and exact +/-0.075 mm boundary blocks
        for off_mm in (0.160, 0.075):
            sc_b_ap = {
                "name": "High-B Pinhole Block",
                "table": {"width_mm": 700.0, "height_mm": 400.0, "grid_mm": 25.0, "ambient": "air"},
                "elements": [
                    {
                        "id": "src", "type": "laser_source", "label": "HiB", "x": 100.0, "y": 200.0 + off_mm, "angle_deg": 0.0,
                        "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                        "params": {"wavelength_nm": 800.0, "energy_mj": 1.0, "pulse_fs": 30.0, "w0_mm": 0.5, "m2": 1.0},
                    },
                    {
                        "id": "ap", "type": "aperture", "label": "150um Pinhole", "x": 350.0, "y": 200.0, "angle_deg": 0.0,
                        "diameter_mm": 30.0, "clear_aperture_mm": 0.15, "thickness_mm": 2.0, "params": {},
                    },
                    {
                        "id": "cam", "type": "camera", "label": "Cam", "x": 550.0, "y": 200.0, "angle_deg": 180.0,
                        "diameter_mm": 30.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                    },
                ],
            }
            tr_b_ap = pe.trace_scene(sc_b_ap)
            ap_h = next(h for h in tr_b_ap["hits"] if h["element_id"] == "ap")
            self.assertEqual(ap_h["status"], "BLOCKED", msg=f"Offset {off_mm} mm must stay BLOCKED even under high B-integral")
            self.assertFalse(any(h["element_id"] == "cam" for h in tr_b_ap["hits"]))

        # P0-C: String 'false' for intentional_focus_target must NEVER grant target exemption
        self.assertFalse(
            pe.is_intentional_focus_target_hit(
                {"type": "target", "status": "DANGER", "cw": False, "ca_fill_pct_raw": 10.0, "b_integral_rad": 0.1},
                {"id": "t", "type": "target", "params": {"intentional_focus_target": "false"}},
            )
        )

        # P1-A: Implicit lens focal length (default 100 mm) at 2f+2f (200+200 mm) between M1 & M2 flags UNDERDETERMINED
        sc_imp_lens = copy.deepcopy(sc_conj)
        sc_imp_lens["elements"][1]["y"] = 50.0
        sc_imp_lens["elements"][2]["y"] = 250.0
        sc_imp_lens["elements"][2]["focal_length_mm"] = None  # implicit default f=100 mm!
        sc_imp_lens["elements"][3]["y"] = 450.0
        sc_imp_lens["elements"][4]["y"] = 450.0
        sc_imp_lens["elements"][0]["y"] = 50.0
        sc_imp_lens["table"]["height_mm"] = 600.0
        tr_imp = pe.trace_scene(sc_imp_lens)
        dm_imp_dof = next(r for r in tr_imp["mechanical_audit"]["alignment_dof"] if r["element_id"] == "dm0")
        self.assertEqual(dm_imp_dof["status"], "UNDERDETERMINED")
        self.assertLess(dm_imp_dof["lever_arm_mm"], 1.0)

        # P1-B: Shallow 20-deg reflected beamsplitter target pair must select reflection (not transmission)
        # M2(250,300)->+x -> BS(450,300, angle=-100 deg -> inc=80 deg -> reflects +20 deg) -> Cam at (450+200*cos20, 300+200*sin20)
        ang_bs_sh = pe.compute_auto_aim_angle(0.0, 450.0, 300.0, 450.0 + 200.0 * math.cos(math.radians(20.0)), 300.0 + 200.0 * math.sin(math.radians(20.0)))
        sc_sh_bs = {
            "name": "Shallow Reflected BS",
            "table": {"width_mm": 900.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 152.0, "angle_deg": 0.6,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 1.0, "m2": 1.0},
                },
                {
                    "id": "m1", "type": "flat_mirror", "label": "M1", "x": 250.0, "y": 150.0, "angle_deg": 135.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "params": {},
                },
                {
                    "id": "m2", "type": "flat_mirror", "label": "M2", "x": 250.0, "y": 300.0, "angle_deg": -45.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "params": {},
                },
                {
                    "id": "bs1", "type": "beamsplitter", "label": "Shallow BS", "x": 450.0, "y": 300.0, "angle_deg": round(ang_bs_sh, 4),
                    "diameter_mm": 76.2, "clear_aperture_mm": 68.0, "thickness_mm": 4.0, "params": {"R_pct": 80.0, "T_pct": 20.0, "primary_port": "R"},
                },
                {
                    "id": "cam", "type": "camera", "label": "Refl Cam",
                    "x": round(450.0 + 200.0 * math.cos(math.radians(20.0)), 3),
                    "y": round(300.0 + 200.0 * math.sin(math.radians(20.0)), 3),
                    "angle_deg": -160.0, "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        r_sh_bs = pe.optimize_scene(sc_sh_bs, "beam_walk", mirror_ids=["m1", "m2"], target_ids=["bs1", "cam"])
        self.assertTrue(r_sh_bs["ok"] and r_sh_bs["converged"], msg=f"Shallow BS failed: {r_sh_bs.get('error')}")
        self.assertLess(r_sh_bs["after"]["near_offset_mm"], 0.01)
        self.assertLess(r_sh_bs["after"]["far_offset_mm"], 0.01)

        # P1-D: Whitespace-padded element ID raises ValueError (HTTP 400, never KeyError 500)
        sc_pad = copy.deepcopy(p_relay)
        sc_pad["elements"][1]["id"] = " m1_fold "
        with self.assertRaises(ValueError):
            pe.optimize_scene(sc_pad, "beam_walk")

        # P1-E: Multi-source scene with 2nd source directly hitting M2 still solves automatically when elements[] is reversed
        sc_ms2 = copy.deepcopy(p_relay)
        sc_ms2["elements"][0]["y"] = float(sc_ms2["elements"][0]["y"]) + 2.0
        sc_ms2["elements"][0]["angle_deg"] = 0.8
        sc_ms2["elements"].append({
            "id": "src_m2_direct", "type": "laser_source", "label": "M2 Direct", "x": 150.0, "y": 400.0, "angle_deg": 0.0,
            "diameter_mm": 25.0, "clear_aperture_mm": 15.0, "thickness_mm": 30.0,
            "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 0.5, "w0_mm": 1.0, "m2": 1.0},
        })
        sc_ms2["elements"].reverse()
        r_ms2 = pe.optimize_scene(sc_ms2, "beam_walk")
        self.assertTrue(r_ms2["ok"] and r_ms2["converged"], msg=f"Multi-source reversed failed: {r_ms2.get('error')}")
        self.assertEqual(r_ms2["mirror_ids"], ["m1_fold", "m2_fold"])

        # P2: Unrounded CA fill > 95.0% (e.g. 95.0029% rounding to 95.00%) must still fail closed!
        sc_rnd95 = copy.deepcopy(p_relay)
        for el in sc_rnd95["elements"]:
            if el["id"] == "l1_input":
                el["clear_aperture_mm"] = 8.4213
        r_rnd95 = pe.optimize_scene(sc_rnd95, "beam_walk")
        self.assertFalse(r_rnd95["ok"], msg="95.0029% CA fill must not pass due to rounding to 95.00%")

        # Pass 3 P1-B: Very shallow 5-deg reflected BS target pair must choose reflection and converge cleanly
        # Place Cam 400 mm downstream (400*sin(5 deg)=34.9 mm > 18 mm half-dia) so the 20% transmitted split clears Cam cleanly
        ang_bs_5 = pe.compute_auto_aim_angle(0.0, 450.0, 300.0, 450.0 + 400.0 * math.cos(math.radians(5.0)), 300.0 + 400.0 * math.sin(math.radians(5.0)))
        sc_bs_5 = copy.deepcopy(sc_sh_bs)
        sc_bs_5["table"]["width_mm"] = 1100.0
        sc_bs_5["elements"][3]["angle_deg"] = round(ang_bs_5, 5)
        sc_bs_5["elements"][4]["x"] = round(450.0 + 400.0 * math.cos(math.radians(5.0)), 4)
        sc_bs_5["elements"][4]["y"] = round(300.0 + 400.0 * math.sin(math.radians(5.0)), 4)
        sc_bs_5["elements"][4]["angle_deg"] = -175.0
        r_bs_5 = pe.optimize_scene(sc_bs_5, "beam_walk", mirror_ids=["m1", "m2"], target_ids=["bs1", "cam"])
        self.assertTrue(r_bs_5["ok"] and r_bs_5["converged"], msg=f"5-deg BS failed: {r_bs_5.get('error')}")
        self.assertLess(r_bs_5["after"]["near_offset_mm"], 0.01)
        self.assertLess(r_bs_5["after"]["far_offset_mm"], 0.01)

        # Pass 3 P2-C: 0.005 mm aperture preserves exact 0.005 mm in BOM and tolerance serialization (not rounded to 0.01)
        sc_ap5 = copy.deepcopy(p_relay)
        for el in sc_ap5["elements"]:
            if el["id"] == "pinhole_sf":
                el["clear_aperture_mm"] = 0.005
        tr_ap5 = pe.trace_scene(sc_ap5)
        bom_ap5 = next(r for r in tr_ap5["bom"] if r["id"] == "pinhole_sf")
        self.assertAlmostEqual(bom_ap5["ca_mm"], 0.005, places=4)
        tol_ap5 = pe.run_tolerance_analysis(sc_ap5, detector_id="pinhole_sf", n_trials=10, seed=1)
        self.assertAlmostEqual(tol_ap5["detector"]["clear_aperture_mm"], 0.005, places=4)


if __name__ == "__main__":
    unittest.main()
