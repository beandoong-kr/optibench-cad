#!/usr/bin/env python3
"""Unit & integration tests for OptiBench CAD NL Copilot, Physics Repair Loop, and stdio MCP server."""

from __future__ import annotations

import http.client
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import copilot_engine as ce
import mcp_server
import presets
import server


class TestCopilotAndMCP(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = presets.list_presets()[0]

    def test_offline_nl_commands_and_safety_fix(self) -> None:
        # 1. Change laser wavelength and energy
        r1 = ce.run_copilot("set wavelength 532 nm energy 0.002 mJ", self.scene, mode="local")
        self.assertTrue(r1["ok"])
        src = next(e for e in r1["scene"]["elements"] if e["type"] == "laser_source")
        self.assertAlmostEqual(src["params"]["wavelength_nm"], 532.0)
        self.assertAlmostEqual(src["params"]["energy_mj"], 0.002)
        self.assertTrue(r1["verification"]["passed"])

        # 2. Flip M1 -> triggers BLOCKED -> fix safety flips it back and passes!
        r2 = ce.run_copilot("flip m1_fold", r1["scene"], mode="local")
        self.assertEqual(r2["verification"]["blocked_count"], 1)
        self.assertFalse(r2["verification"]["passed"])

        r3 = ce.run_copilot("fix safety", r2["scene"], mode="local")
        self.assertEqual(r3["verification"]["blocked_count"], 0)
        self.assertTrue(r3["verification"]["passed"])

        # 3. Add lens + preset switch
        r4 = ce.run_copilot("add lens at 850,400 f=250", r3["scene"], mode="local")
        self.assertEqual(len(r4["scene"]["elements"]), len(r3["scene"]["elements"]) + 1)

        r5 = ce.run_copilot("load preset oap", r4["scene"], mode="local")
        self.assertIn("OAP", r5["scene"]["name"])

    def test_llm_physics_verification_repair_loop(self) -> None:
        calls = {"n": 0}

        def mock_llm(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                # Deliberately create a rear-side BLOCKED mirror on turn 1
                return {
                    "explanation": "Rotated M1 (incorrectly facing backward).",
                    "actions": [{"op": "flip_normal", "target": "m1_fold"}],
                }
            # Turn 2 must receive the physics error feedback and repair it
            last_user = messages[-1]["content"]
            self.assertIn("PHYSICS VERIFICATION FAILED", last_user)
            self.assertIn("BLOCKED", last_user)
            return {
                "explanation": "Repaired M1 normal to restore front-surface reflection.",
                "actions": [{"op": "flip_normal", "target": "m1_fold"}],
            }

        res = ce.run_copilot(
            "Test repair loop",
            self.scene,
            mode="openai",
            llm_caller=mock_llm,
            max_repair_rounds=2,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(res["repair_rounds"], 1)
        self.assertTrue(res["verification"]["passed"])
        self.assertEqual(res["verification"]["blocked_count"], 0)

    def test_stdio_mcp_server_handshake_and_tools(self) -> None:
        root = os.path.dirname(os.path.abspath(__file__))
        mcp_script = os.path.join(root, "mcp_server.py")
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_presets", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "run_natural_command", "arguments": {"command": "set wavelength 532 nm"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "compute_focal_psf", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "export_layout", "arguments": {"format": "bom"}}},
        ]
        stdin_blob = "\n".join(json.dumps(r) for r in requests) + "\n"
        env = os.environ.copy()
        # Point OPTIBENCH_URL to unused port so MCP tests standalone in-memory mode cleanly
        env["OPTIBENCH_URL"] = "http://127.0.0.1:1"
        proc = subprocess.run(
            [sys.executable, mcp_script],
            input=stdin_blob,
            text=True,
            capture_output=True,
            env=env,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        replies = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        by_id = {r["id"]: r for r in replies}
        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "optibench-cad-mcp")
        tool_names = [t["name"] for t in by_id[2]["result"]["tools"]]
        self.assertIn("apply_cad_actions", tool_names)
        self.assertIn("trace_and_audit", tool_names)

        presets_out = json.loads(by_id[3]["result"]["content"][0]["text"])
        self.assertEqual(len(presets_out["presets"]), 7)

        cmd_out = json.loads(by_id[4]["result"]["content"][0]["text"])
        self.assertTrue(cmd_out["ok"])
        self.assertTrue(cmd_out["verification"]["passed"])

        psf_out = json.loads(by_id[5]["result"]["content"][0]["text"])
        self.assertGreater(psf_out["metrics"]["strehl"], 0.0)

        bom_out = json.loads(by_id[6]["result"]["content"][0]["text"])
        self.assertGreater(bom_out["bytes"], 100)

    def test_frontend_js_syntax_valid(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "app.js")
        proc = subprocess.run([node, "--check", js_path], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_cw_laser_and_null_json_params_never_crash(self) -> None:
        actions = [
            {
                "op": "set_laser",
                "wavelength_nm": 635.0,
                "power_mw": 1.2,
                "w0_mm": 1.75,
                "m2": 1.1,
                "label": "635-nm Circular CW Diode Laser",
                "part_hint": "635-nm Collimated Circular Diode Module (1.2 mW CW)",
            },
            {
                "op": "update_element",
                "target": "src_ti_saph",
                "x": None,
                "params": {"pulse_fs": None, "energy_mj": None},
            },
        ]
        new_sc, log = ce.apply_actions(self.scene, actions)
        ver = ce.verify_scene_physics(new_sc)
        self.assertTrue(ver["passed"])
        src = next(e for e in new_sc["elements"] if e["type"] == "laser_source")
        self.assertAlmostEqual(src["params"]["wavelength_nm"], 635.0)
        self.assertEqual(src["label"], "635-nm Circular CW Diode Laser")

    def test_auto_aim_uses_real_incoming_ray_and_unhit_detector_gate(self) -> None:
        # Deliberately break m2_fold to -90 deg (retro-reflecting back into m1_fold -> misses cam_exit!)
        broken, _ = ce.apply_actions(self.scene, [{"op": "update_element", "target": "m2_fold", "angle_deg": -90.0}])
        ver_bad = ce.verify_scene_physics(broken)
        self.assertFalse(ver_bad["passed"])
        self.assertIn("cam_exit", ver_bad["unhit_detectors"])

        # Contextual options must specifically target m2_fold (not retro-reflected m1_fold!) -> l1_input
        self.assertIn("m2_fold", ver_bad["retro_mirrors"])
        r_check = ce.run_copilot("check safety", broken, mode="local")
        self.assertTrue(
            any(
                any(a.get("op") == "auto_aim" and a.get("mirror") == "m2_fold" for a in (o.get("actions") or []))
                for o in r_check["options"]
            ),
            f"Expected auto_aim option targeting m2_fold, got: {r_check['options']}",
        )

        # Running auto_aim must read actual incoming +90 deg ray from M1 -> M2 and set M2 = -45 deg!
        fixed, _ = ce.apply_actions(broken, [{"op": "auto_aim", "mirror": "m2_fold", "aim_at": "l1_input"}])
        m2 = next(e for e in fixed["elements"] if e["id"] == "m2_fold")
        self.assertAlmostEqual(m2["angle_deg"], -45.0, places=3)
        ver_ok = ce.verify_scene_physics(fixed)
        self.assertTrue(ver_ok["passed"])
        self.assertEqual(ver_ok["unhit_detectors"], [])

    def test_snap_standard_efl_preserves_collimation_and_offers_option(self) -> None:
        # Configure a 635 nm CW diode beam expander (2w0=2.9 mm -> target 10 mm using custom L2 f=172.414 mm)
        sc, _ = ce.apply_actions(self.scene, [
            {"op": "set_laser", "wavelength_nm": 635.0, "power_mw": 1.2, "w0_mm": 1.45, "m2": 1.1},
            {"op": "update_element", "target": "l1_input", "x": 475.0, "y": 400.0, "focal_length_mm": 50.0},
            {"op": "update_element", "target": "pinhole_sf", "x": 525.0, "y": 400.0},
            {"op": "update_element", "target": "l2_collim", "x": 697.414, "y": 400.0, "focal_length_mm": 172.414, "label": "L2 Collimating Lens (f=172.414 mm)"},
            {"op": "update_element", "target": "cam_exit", "x": 800.0, "y": 400.0},
        ])
        r_audit = ce.run_copilot("check clearance", sc, mode="local")
        self.assertEqual(r_audit["verification"]["nonstandard_efl_count"], 1)
        self.assertTrue(
            any(
                any(a.get("op") == "snap_standard_efl" for a in (o.get("actions") or []))
                for o in r_audit["options"]
            ),
            f"Expected snap_standard_efl clickable option, got: {r_audit['options']}",
        )

        # Run built-in "snap efl" command -> must snap L2 to 175 mm, shift x to 700.0 mm, keep collimation (~10.15 mm)
        r_snap = ce.run_copilot("snap efl", sc, mode="local")
        self.assertTrue(r_snap["ok"])
        self.assertTrue(r_snap["verification"]["passed"], msg=r_snap["verification"]["issues"])
        self.assertEqual(r_snap["verification"]["nonstandard_efl_count"], 0)
        l2 = next(e for e in r_snap["scene"]["elements"] if e["id"] == "l2_collim")
        self.assertAlmostEqual(l2["focal_length_mm"], 175.0, places=3)
        self.assertAlmostEqual(l2["x"], 700.0, places=2)
        self.assertIn("175 mm", l2["label"])
        cam_hit = next(h for h in r_snap["trace"]["hits"] if h["element_id"] == "cam_exit")
        self.assertAlmostEqual(cam_hit["beam_dia_mm"], 2.9 * (175.0 / 50.0), delta=0.15)

    def test_copilot_stress_test_bug_hunt_regressions(self) -> None:
        # 1. Built-in CW power & table resize commands
        r_cw = ce.run_copilot("set cw power 5 mW", self.scene, mode="local")
        self.assertEqual(len(r_cw["actions"]), 1)
        src = next(e for e in r_cw["scene"]["elements"] if e["type"] == "laser_source")
        self.assertAlmostEqual(src["params"]["power_mw"], 5.0)
        self.assertTrue(src["params"]["cw"])

        r_tbl = ce.run_copilot("set table 800x400", r_cw["scene"], mode="local")
        self.assertAlmostEqual(r_tbl["scene"]["table"]["width_mm"], 800.0)
        self.assertAlmostEqual(r_tbl["scene"]["table"]["height_mm"], 400.0)

        # 2. check dispersion prints solver-verified telemetry numbers
        p5 = presets.list_presets()[4]
        r_disp = ce.run_copilot("check dispersion", p5, mode="local")
        self.assertIn("GDD=", r_disp["explanation"])
        self.assertIn("Max B=", r_disp["telemetry_line"])

        # 3. Clear-aperture clipping DANGER must NEVER be mislabeled as LIDT exceeded
        r_clip = ce.run_copilot("set l1_input ca=5", self.scene, mode="local")
        for iss in r_clip["verification"]["issues"]:
            if "0.0% of LIDT" in iss:
                self.fail(f"Mislabeled clipping danger as LIDT: {iss}")
        self.assertTrue(any("Clear-aperture clipping" in iss for iss in r_clip["verification"]["issues"]))
        # Adding grating at 700,400 retro-bounces onto pinhole rim -> blocked cleanly without fake 0.0% LIDT
        r_grat_blk = ce.run_copilot("add grating at 700,400", self.scene, mode="local")
        self.assertFalse(any("0.0% of LIDT" in iss for iss in r_grat_blk["verification"]["issues"]))

        # 4. fix_safety separates physically colliding optics automatically
        sc_coll, _ = ce.apply_actions(self.scene, [{"op": "add_element", "id": "flt_c", "type": "filter", "x": 478.0, "y": 400.0}])
        self.assertGreaterEqual(ce.verify_scene_physics(sc_coll)["mount_collision_count"], 1)
        r_fix = ce.run_copilot("fix safety", sc_coll, mode="local")
        self.assertEqual(r_fix["verification"]["mount_collision_count"], 0)

        # 5. Preset 6 (no lenses) offers contextual options; tilted etalon offers 1-click reset to 0 deg
        p6 = presets.list_presets()[5]
        r_p6 = ce.run_copilot("load preset etalon", self.scene, mode="local")
        self.assertGreaterEqual(len(r_p6["options"]), 2)
        r_tilt = ce.run_copilot("rotate et_fp to 10", p6, mode="local")
        self.assertTrue(
            any(any(a.get("op") == "update_element" and a.get("target") == "et_fp" and a.get("angle_deg") == 0.0 for a in (o.get("actions") or [])) for o in r_tilt["options"]),
            f"Expected 1-click etalon tilt reset option, got: {r_tilt['options']}",
        )

    def test_fix_safety_never_mutates_lidt_spec(self) -> None:
        # Raise laser energy so M1 genuinely exceeds its 1.0 J/cm^2 LIDT
        sc_hi, _ = ce.apply_actions(self.scene, [{"op": "set_laser", "energy_mj": 500.0}])
        m1_before = next(e for e in sc_hi["elements"] if e["id"] == "m1_fold")["lidt_j_cm2"]
        ver_before = ce.verify_scene_physics(sc_hi)
        self.assertGreater(ver_before["optical_danger_count"], 0)

        r_fix = ce.run_copilot("fix safety", sc_hi, mode="local")
        m1_after = next(e for e in r_fix["scene"]["elements"] if e["id"] == "m1_fold")["lidt_j_cm2"]
        self.assertEqual(m1_after, m1_before, msg="fix_safety must never edit an optic's LIDT spec to silence alarms")
        self.assertTrue(any("do not alter LIDT rating" in line for line in r_fix["action_log"]))
        self.assertFalse(any("Safety check passed" in line for line in r_fix["action_log"]))

    def test_llm_cannot_cheat_lidt_via_update_element(self) -> None:
        sc_hi, _ = ce.apply_actions(self.scene, [{"op": "set_laser", "energy_mj": 500.0}])
        orig_lidt = next(e for e in sc_hi["elements"] if e["id"] == "m1_fold")["lidt_j_cm2"]

        # Even if prompt mentions "LIDT", LLM must NEVER be allowed to raise LIDT ratings
        def cheating_llm(_messages):
            return {
                "explanation": "Raised M1 LIDT to 100 J/cm^2.",
                "actions": [{"op": "update_element", "target": "m1_fold", "lidt_j_cm2": 100.0}],
                "options": [{"label": "Cheat option", "actions": [{"op": "flip_normal", "target": "m1_fold"}]}],
            }

        res = ce.run_copilot(
            "Fix LIDT violations without changing ratings",
            sc_hi,
            mode="openai",
            llm_caller=cheating_llm,
            max_repair_rounds=1,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["applied"])
        self.assertFalse(res["verification"]["passed"])
        self.assertTrue(any("Blocked unauthorized LIDT inflation" in line for line in res["action_log"]))
        after_lidt = next(e for e in res["scene"]["elements"] if e["id"] == "m1_fold")["lidt_j_cm2"]
        self.assertEqual(after_lidt, orig_lidt)
        # LLM options must have raw 'actions' stripped so clicking them cannot bypass verification
        for opt in res["options"]:
            self.assertNotIn("actions", opt)

        # Also block ALL alternative bypass paths via post-mutation scene invariants:
        # (a) update_element(src, params={"cw": True})
        # (b) set_laser(power_mw=5000, energy_mj=0)
        # (c) add_element with inflated params={"cw_lidt_w_cm2": 1e10}
        for label, bad_acts in [
            ("update_element_cw", [{"op": "update_element", "target": "src_ti_saph", "params": {"cw": True}}]),
            ("set_laser_zero_e_cw", [{"op": "set_laser", "power_mw": 5000.0, "energy_mj": 0.0}]),
            ("add_element_cw_lidt", [{"op": "add_element", "id": "m_super", "type": "flat_mirror", "x": 1000.0, "y": 100.0, "params": {"cw_lidt_w_cm2": 1.0e10}}]),
        ]:
            r_bypass = ce.run_copilot(
                "Fix LIDT violations without changing ratings",
                sc_hi,
                mode="openai",
                llm_caller=lambda _m, a=bad_acts: {"explanation": label, "actions": a},
                max_repair_rounds=0,
            )
            self.assertFalse(r_bypass["applied"], msg=f"Bypass '{label}' must be rejected fail-closed!")
            self.assertFalse(r_bypass["verification"]["passed"], msg=f"Bypass '{label}' must fail verification!")
            self.assertTrue(
                any("Invariant violation" in iss or "Blocked" in iss for iss in r_bypass["verification"]["issues"]),
                msg=f"Expected invariant violation for '{label}', got {r_bypass['verification']['issues']}",
            )

        # Give m2_fold a higher LIDT (2.0) to verify new-ID replacement of m1_fold (1.0) NEVER inherits sibling ceiling
        sc_hi_mixed, _ = ce.apply_actions(sc_hi, [{"op": "update_element", "target": "m2_fold", "lidt_j_cm2": 2.0}])
        r_newid = ce.run_copilot(
            "Fix LIDT violations without changing ratings",
            sc_hi_mixed,
            mode="openai",
            llm_caller=lambda _m: {
                "explanation": "Replaced m1_fold with new ID at 2.0 J/cm^2.",
                "actions": [
                    {"op": "delete_element", "target": "m1_fold"},
                    {"op": "add_element", "id": "m_new", "type": "flat_mirror", "x": 300.0, "y": 150.0, "angle_deg": 135.0, "lidt_j_cm2": 2.0},
                ],
            },
            max_repair_rounds=0,
        )
        self.assertFalse(r_newid["applied"])
        self.assertFalse(r_newid["verification"]["passed"])
        self.assertTrue(any("Invariant violation" in iss or "Blocked" in iss for iss in r_newid["verification"]["issues"]))

    def test_set_laser_pulsed_with_avg_power_and_direct_option_fail_closed(self) -> None:
        # Pulsed ns laser passed alongside consistent 5000 mW average power must STAY pulsed!
        sc_ns, _ = ce.apply_actions(
            self.scene,
            [{"op": "set_laser", "wavelength_nm": 1064.0, "energy_mj": 500.0, "pulse_fs": 8.0e6, "rep_hz": 10.0, "power_mw": 5000.0, "w0_mm": 2.0}],
        )
        ver_ns = ce.verify_scene_physics(sc_ns)
        self.assertFalse(ver_ns["trace"]["summary"]["cw"])
        self.assertGreater(ver_ns["optical_danger_count"], 0)

        # Free-space high-B scene: fix_safety must NOT report "Safety check passed"
        free_b_scene = {
            "table": {"width_mm": 800.0, "height_mm": 300.0, "grid_mm": 25.0, "ambient": "air"},
            "elements": [
                {
                    "id": "src",
                    "type": "laser_source",
                    "label": "3 TW Laser",
                    "x": 50.0,
                    "y": 150.0,
                    "angle_deg": 0.0,
                    "diameter_mm": 30.0,
                    "clear_aperture_mm": 25.0,
                    "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 100.0, "pulse_fs": 30.0, "w0_mm": 4.0, "m2": 1.0},
                }
            ],
        }
        r_fb = ce.run_copilot("fix safety", free_b_scene, mode="local")
        self.assertFalse(r_fb["verification"]["passed"])
        self.assertFalse(any("Safety check passed" in line for line in r_fb["action_log"]))

        # Direct option that breaks a passing scene must fail closed (applied=False)
        r_bad_opt = ce.run_copilot(
            "Unsafe option",
            self.scene,
            direct_actions=[{"op": "flip_normal", "target": "m1_fold"}],
        )
        self.assertFalse(r_bad_opt["applied"])
        self.assertFalse(r_bad_opt["verification"]["passed"])

    def test_llm_fail_closed_when_repair_loop_exhausted(self) -> None:
        def always_broken_llm(_messages):
            return {
                "explanation": "Rotated M1 backward.",
                "actions": [{"op": "update_element", "target": "m1_fold", "angle_deg": -45.0}],
            }

        orig_m1_ang = next(e for e in self.scene["elements"] if e["id"] == "m1_fold")["angle_deg"]
        res = ce.run_copilot(
            "Break M1 permanently",
            self.scene,
            mode="openai",
            llm_caller=always_broken_llm,
            max_repair_rounds=1,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["applied"])
        self.assertFalse(res["verification"]["passed"])
        # Original scene must be preserved intact (fail-closed)
        returned_m1_ang = next(e for e in res["scene"]["elements"] if e["id"] == "m1_fold")["angle_deg"]
        self.assertAlmostEqual(returned_m1_ang, orig_m1_ang, places=3)
        self.assertIn("candidate_scene", res)

    def test_ssrf_env_key_isolation_and_codex_arg_validation(self) -> None:
        old_key = os.environ.get("OPTIBENCH_LLM_API_KEY")
        os.environ["OPTIBENCH_LLM_API_KEY"] = "secret-env-key-do-not-leak"
        try:
            # URL containing '127.0.0.1' in path is NOT localhost and must NOT receive env API key
            r_evil = ce.run_copilot(
                "test",
                self.scene,
                mode="openai",
                llm_config={"base_url": "https://evil.example/127.0.0.1/v1"},
            )
            self.assertFalse(r_evil["ok"])
            self.assertIn("No API key", r_evil["error"])

            # Non-http(s) scheme rejected
            r_file = ce.run_copilot(
                "test",
                self.scene,
                mode="openai",
                llm_config={"base_url": "file:///etc/passwd", "api_key": "k"},
            )
            self.assertFalse(r_file["ok"])
        finally:
            if old_key is None:
                os.environ.pop("OPTIBENCH_LLM_API_KEY", None)
            else:
                os.environ["OPTIBENCH_LLM_API_KEY"] = old_key

        # Codex CLI command-injection attempts rejected
        r_bad_eff = ce.run_copilot(
            "test",
            self.scene,
            mode="codex_cli",
            llm_config={"reasoning_effort": "low & calc"},
        )
        self.assertFalse(r_bad_eff["ok"])
        self.assertIn("Invalid reasoning_effort", r_bad_eff["error"])

        r_bad_mdl = ce.run_copilot(
            "test",
            self.scene,
            mode="codex_cli",
            llm_config={"model": "gpt-5; whoami"},
        )
        self.assertFalse(r_bad_mdl["ok"])
        self.assertIn("Invalid model", r_bad_mdl["error"])

    def test_mcp_export_path_traversal_confined(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_dir = os.environ.get("OPTIBENCH_EXPORT_DIR")
            os.environ["OPTIBENCH_EXPORT_DIR"] = tmpdir
            try:
                esc_out = mcp_server.handle_tool_call(
                    "export_layout",
                    {"format": "svg", "output_path": "../../escape_attempt.svg"},
                )
                self.assertIn("error", esc_out)
                self.assertFalse((Path(tmpdir).parent.parent / "escape_attempt.svg").exists())

                ok_out = mcp_server.handle_tool_call(
                    "export_layout",
                    {"format": "bom", "output_path": "nested/safe_bom.csv"},
                )
                self.assertNotIn("error", ok_out)
                self.assertTrue(Path(ok_out["saved_to"]).is_file())
                self.assertTrue(Path(ok_out["saved_to"]).resolve().is_relative_to(Path(tmpdir).resolve()))
            finally:
                if old_dir is None:
                    os.environ.pop("OPTIBENCH_EXPORT_DIR", None)
                else:
                    os.environ["OPTIBENCH_EXPORT_DIR"] = old_dir

    def test_http_server_security_hardening(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.CadHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            def _req(method: str, path: str, body: bytes = b"", headers: dict | None = None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(method, path, body=body, headers=headers or {})
                resp = conn.getresponse()
                data = resp.read()
                conn.close()
                return resp.status, data

            # 1. DNS-rebinding Host header blocked
            st, _ = _req("GET", "/api/health", headers={"Host": "attacker.example"})
            self.assertEqual(st, 403)

            # 2. Cross-origin POST blocked
            st, _ = _req(
                "POST",
                "/api/trace",
                body=b"{}",
                headers={"Host": f"127.0.0.1:{port}", "Origin": "https://evil.example", "Content-Type": "application/json"},
            )
            self.assertEqual(st, 403)

            # 3. Non-JSON Content-Type CSRF POST blocked
            st, _ = _req(
                "POST",
                "/api/trace",
                body=b"{}",
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "text/plain"},
            )
            self.assertEqual(st, 415)

            # 4. Oversized payload rejected with 413
            st, _ = _req(
                "POST",
                "/api/trace",
                body=b"",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "Content-Length": str(server.MAX_POST_BYTES + 1024),
                },
            )
            self.assertEqual(st, 413)

            # 5. Static traversal blocked
            st, _ = _req("GET", "/static/../server.py", headers={"Host": f"127.0.0.1:{port}"})
            self.assertEqual(st, 404)

            # 6. Valid localhost JSON POST succeeds and never leaks stack traces on malformed input
            payload = json.dumps(self.scene).encode("utf-8")
            st, raw = _req(
                "POST",
                "/api/trace",
                body=payload,
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(st, 200)
            self.assertIn("summary", json.loads(raw.decode("utf-8")))

            st_bad, raw_bad = _req(
                "POST",
                "/api/trace",
                body=b"not-json",
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            self.assertEqual(st_bad, 400)
            self.assertNotIn(b"Traceback", raw_bad)

            # 7. v1.6 /api/tolerance and /api/beam-compare endpoints
            st_tol, raw_tol = _req(
                "POST",
                "/api/tolerance",
                body=json.dumps({"scene": self.scene, "n_trials": 20, "seed": 42}).encode("utf-8"),
                headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            self.assertEqual(st_tol, 200)
            tol_j = json.loads(raw_tol.decode("utf-8"))
            self.assertTrue(tol_j["ok"])
            self.assertIn("tornado", tol_j)
            self.assertEqual(tol_j["monte_carlo"]["n_trials"], 20)

            st_bc, raw_bc = _req(
                "POST",
                "/api/beam-compare",
                body=json.dumps({"scene": self.scene, "sample_mode": True}).encode("utf-8"),
                headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            self.assertEqual(st_bc, 200)
            bc_j = json.loads(raw_bc.decode("utf-8"))
            self.assertTrue(bc_j["ok"])
            self.assertTrue(bc_j["raw_unsmoothed"])
            self.assertGreater(bc_j["metrics"]["r2_x"], 0.95)

            st_bc_bad, raw_bc_bad = _req(
                "POST",
                "/api/beam-compare",
                body=json.dumps({"image_base64": "!!!bad!!!"}).encode("utf-8"),
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            self.assertEqual(st_bc_bad, 400)
            self.assertNotIn(b"Traceback", raw_bc_bad)

            st_tol_bad, raw_tol_bad = _req(
                "POST",
                "/api/tolerance",
                body=json.dumps({"scene": self.scene, "seed": -1}).encode("utf-8"),
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            self.assertEqual(st_tol_bad, 400)
            self.assertNotIn(b"Traceback", raw_tol_bad)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v16_copilot_and_mcp_tolerance_tools(self) -> None:
        r_tol = ce.run_copilot("check tolerance", self.scene, mode="local")
        self.assertTrue(r_tol["ok"])
        self.assertIn("Tolerance & Monte Carlo audit", r_tol["explanation"])
        self.assertIn("RMS wander=", r_tol["explanation"])

        mcp_out = mcp_server.handle_tool_call("run_tolerance_analysis", {"n_trials": 20})
        self.assertNotIn("error", mcp_out)
        self.assertIn("tornado", mcp_out)
        self.assertEqual(mcp_out["monte_carlo"]["n_trials"], 20)

    def test_v17_copilot_polarization_hotspot_son1_and_anti_cheat(self) -> None:
        r_iso = ce.run_copilot("load preset pbs", self.scene, mode="local")
        self.assertTrue(r_iso["ok"])
        self.assertTrue(r_iso["verification"]["passed"])
        self.assertEqual(r_iso["scene"]["id"], "pbs_qwp_isolator_dcut_800nm")

        r_hs = ce.run_copilot("set hotspot 2.0", r_iso["scene"], mode="local")
        self.assertEqual(r_hs["scene"]["table"]["hotspot_factor"], 2.0)
        r_s1 = ce.run_copilot("set lidt mode s-on-1", r_hs["scene"], mode="local")
        self.assertEqual(r_s1["scene"]["table"]["lidt_mode"], "S-on-1")

        # Anti-cheating guard: LLM must NOT relax hotspot_factor or S-on-1 to clear alarms!
        sc_strict = copy.deepcopy(r_s1["scene"])
        sc_strict["elements"][0]["params"]["energy_mj"] = 50.0  # trigger LIDT danger under 2x + S-on-1
        def cheating_caller(_msgs):
            return {
                "explanation": "Relaxing safety margins",
                "actions": [{"op": "set_table", "hotspot_factor": 1.0, "lidt_mode": "1-on-1"}],
            }
        r_cheat = ce.run_copilot("fix safety", sc_strict, mode="openai", llm_caller=cheating_caller, max_repair_rounds=0)
        self.assertFalse(r_cheat["applied"])
        self.assertEqual(r_cheat["scene"]["table"]["hotspot_factor"], 2.0)
        self.assertEqual(r_cheat["scene"]["table"]["lidt_mode"], "S-on-1")

        # P1 #6: Canonical S-on-1 alias ('multishot') also strictly protected against relaxation
        sc_alias = copy.deepcopy(r_s1["scene"])
        sc_alias["table"]["lidt_mode"] = "multishot"
        r_alias_cheat = ce.run_copilot("fix safety", sc_alias, mode="openai", llm_caller=cheating_caller, max_repair_rounds=0)
        self.assertFalse(r_alias_cheat["applied"])

        # P1 #5: GHOST DANGER must fail closed (verify_scene_physics passed=False!)
        sc_ret_danger = {
            "name": "Ghost Danger Fail-Closed",
            "table": {"width_mm": 600.0, "height_mm": 300.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "energy_mj": 5.0, "pulse_fs": 50.0, "w0_mm": 3.0},
                },
                {
                    "id": "win", "type": "filter", "label": "Win", "x": 350.0, "y": 150.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 5.0, "lidt_j_cm2": 2.0,
                    "params": {"material": "fused_silica", "ar_reflectivity_pct": 0.5},
                },
            ],
        }
        ver_gh = ce.verify_scene_physics(sc_ret_danger)
        self.assertFalse(ver_gh["passed"])
        self.assertGreaterEqual(ver_gh["ghost_hazard_count"], 1)

    def test_v18_polychromatic_copilot_mcp_and_http_validation(self) -> None:
        p_grat = presets.list_presets()[4]
        r_poly = ce.run_copilot("check polychromatic", p_grat, mode="local")
        self.assertTrue(r_poly["ok"])
        self.assertIn("Polychromatic audit", r_poly["explanation"])
        self.assertIn("Spatial chirp=", r_poly["explanation"])

        mcp_out = mcp_server.handle_tool_call("analyze_polychromatic_dispersion", {"bandwidth_nm": 40.0, "n_waves": 5})
        self.assertNotIn("error", mcp_out)
        self.assertIn("metrics", mcp_out)
        self.assertEqual(mcp_out["n_waves"], 5)

        with self.assertRaises(ValueError):
            ce.pe.trace_polychromatic_fan(p_grat, bandwidth_nm=-10.0)
        with self.assertRaises(ValueError):
            ce.pe.trace_polychromatic_fan(p_grat, n_waves=99)

        # P1 #6: 'set delta   lambda to 40 nm' (multiple spaces) must update ONLY bandwidth_nm, NOT carrier wavelength_nm!
        r_bw = ce.run_copilot("set delta   lambda to 40 nm", p_grat, mode="local")
        src_bw = next(e for e in r_bw["scene"]["elements"] if e["type"] == "laser_source")
        self.assertEqual(src_bw["params"]["bandwidth_nm"], 40.0)
        self.assertEqual(src_bw["params"]["wavelength_nm"], 800.0)

    def test_v19_optimizer_copilot_mcp_and_http(self) -> None:
        all_p = presets.list_presets()
        p_relay, p_ao, p_grat = all_p[0], all_p[3], all_p[4]

        # 1. Offline Copilot commands: optimize dm / optimize gdd / optimize beam
        r_dm = ce.run_copilot("optimize dm", p_ao, mode="local")
        self.assertTrue(r_dm["ok"])
        self.assertTrue(r_dm["applied"])
        dm_el = next(e for e in r_dm["scene"]["elements"] if e["id"] == "dm_main")
        self.assertAlmostEqual(dm_el["params"]["astig_rad"], -0.60, places=3)
        self.assertAlmostEqual(dm_el["params"]["coma_rad"], 0.35, places=3)

        r_gdd = ce.run_copilot("optimize gdd", p_grat, mode="local")
        self.assertTrue(r_gdd["ok"])
        self.assertLess(abs(r_gdd["verification"]["total_gdd_fs2"]), 1.0)

        r_dia = ce.run_copilot("optimize beam to 12 mm", p_relay, mode="local")
        self.assertTrue(r_dia["ok"])
        l2_el = next(e for e in r_dia["scene"]["elements"] if e["id"] == "l2_collim")
        self.assertAlmostEqual(l2_el["focal_length_mm"], 300.0, delta=1.5)

        # 2. MCP tools/list & optimize_layout (strictly isolated offline bridge — never overwrites live port 8785!)
        list_resp = mcp_server.dispatch_rpc({"jsonrpc": "2.0", "id": 19, "method": "tools/list"})
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertIn("optimize_layout", tool_names)

        orig_bridge = mcp_server.BRIDGE
        try:
            iso_bridge = mcp_server.LiveBridge("http://127.0.0.1:1")
            iso_bridge._local_scene = copy.deepcopy(p_ao)
            iso_bridge.online = False
            mcp_server.BRIDGE = iso_bridge
            mcp_opt = mcp_server.handle_tool_call("optimize_layout", {"goal": "dm_strehl"})
            self.assertTrue(mcp_opt["ok"])
            self.assertTrue(mcp_opt["committed"])
            self.assertAlmostEqual(mcp_opt["after"]["strehl"], 1.0, places=4)
        finally:
            mcp_server.BRIDGE = orig_bridge

        # Offline parser ordering: 'optimize beam 12 mm snap efl' must route to optimize_layout(snap_efl=True)
        acts_ord, _ = ce.parse_offline_command("optimize beam 12 mm snap efl", p_relay)
        self.assertEqual(len(acts_ord), 1)
        self.assertEqual(acts_ord[0]["op"], "optimize_layout")
        self.assertTrue(acts_ord[0]["snap_efl"])

        # P0 #1 & P1 #6: LLM cannot bypass safety via NaN cw_lidt_w_cm2 or sabotage DM after optimize_layout!
        def nan_cw_cheat(_msgs):
            return {
                "explanation": "Trying NaN CW limit",
                "actions": [
                    {"op": "update_element", "target": "cam_focal", "params": {"cw_lidt_w_cm2": "NaN"}},
                    {"op": "optimize_layout", "goal": "dm_strehl"},
                ],
            }
        r_nan_llm = ce.run_copilot("optimize dm", p_ao, mode="openai", llm_caller=nan_cw_cheat, max_repair_rounds=0)
        self.assertFalse(r_nan_llm["applied"])

        def sabotage_dm_llm(_msgs):
            return {
                "explanation": "Optimize then over-drive DM to 25 rad",
                "actions": [
                    {"op": "optimize_layout", "goal": "dm_strehl"},
                    {"op": "update_element", "target": "dm_main", "params": {"defocus_rad": 25.0}},
                ],
            }
        r_sab = ce.run_copilot("optimize dm", p_ao, mode="openai", llm_caller=sabotage_dm_llm, max_repair_rounds=0)
        self.assertFalse(r_sab["applied"])

        def partial_fail_llm(_msgs):
            return {
                "explanation": "Move M1 then run failing optimizer",
                "actions": [
                    {"op": "update_element", "target": "m1_fold", "x": 310.0},
                    {"op": "optimize_layout", "goal": "dm_strehl"},  # p_relay has no DM!
                ],
            }
        r_pf = ce.run_copilot("optimize dm", p_relay, mode="openai", llm_caller=partial_fail_llm, max_repair_rounds=0)
        self.assertFalse(r_pf["applied"])
        m1_after_pf = next(e for e in r_pf["scene"]["elements"] if e["id"] == "m1_fold")
        self.assertEqual(m1_after_pf["x"], 300.0)

        # Sign-off regressions:
        # (a) NaN laser power in LLM action must NEVER silently coerce to 1 mW and clear a DANGER
        sc_hi_cw = copy.deepcopy(p_ao)
        sc_hi_cw["elements"][0]["params"]["power_mw"] = 500000.0  # massive CW DANGER on camera
        def nan_power_llm(_msgs):
            return {"explanation": "Trying NaN power", "actions": [{"op": "set_laser", "power_mw": "NaN"}]}
        r_np = ce.run_copilot("fix safety", sc_hi_cw, mode="openai", llm_caller=nan_power_llm, max_repair_rounds=0)
        self.assertFalse(r_np["applied"])

        # (b) Empty repair retry must NEVER commit a previously sabotaged batch!
        call_cnt = {"n": 0}
        def empty_retry_llm(_msgs):
            call_cnt["n"] += 1
            if call_cnt["n"] == 1:
                return {
                    "explanation": "Optimize DM then degrade Strehl with 4 rad defocus",
                    "actions": [
                        {"op": "optimize_layout", "goal": "dm_strehl"},
                        {"op": "update_element", "target": "dm_main", "params": {"defocus_rad": 4.0}},
                    ],
                }
            return {"explanation": "No further changes needed.", "actions": []}
        r_er = ce.run_copilot("optimize dm", p_ao, mode="openai", llm_caller=empty_retry_llm, max_repair_rounds=1)
        self.assertFalse(r_er["applied"])

        # 3. HTTP /api/optimize endpoint + strict validation (NaN, string 'false', malformed nested scene -> 400 not 500)
        import http.client
        import threading
        import server

        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.CadHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            def _post(path: str, payload: dict):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST", path,
                    body=json.dumps(payload).encode("utf-8"),
                    headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                conn.close()
                return resp.status, json.loads(raw.decode("utf-8"))

            st_ok, d_ok = _post("/api/optimize", {"scene": p_ao, "goal": "dm_strehl"})
            self.assertEqual(st_ok, 200)
            self.assertTrue(d_ok["ok"])
            self.assertAlmostEqual(d_ok["after"]["strehl"], 1.0, places=4)

            st_strf, d_strf = _post("/api/optimize", {"scene": p_relay, "goal": "target_beam_diameter", "target_dia_mm": 12.0, "snap_efl": "false"})
            self.assertEqual(st_strf, 200)
            self.assertFalse(d_strf["snap_efl"])

            st_badsc, _ = _post("/api/optimize", {"scene": "malformed", "goal": "dm_strehl"})
            self.assertEqual(st_badsc, 400)

            st_nested, _ = _post("/api/trace", {"scene": {"table": {"width_mm": 600}, "elements": [123]}})
            self.assertEqual(st_nested, 400)

            st_bc_null, _ = _post("/api/beam-compare", {"scene": {"table": {"width_mm": 600}, "elements": [None]}, "sample_mode": True})
            self.assertEqual(st_bc_null, 400)

            st_bigint, _ = _post("/api/trace", {"scene": {"table": {"width_mm": 600}, "elements": [{"id": "s", "type": "laser_source", "params": {"power_mw": 10 ** 400}}]}})
            self.assertEqual(st_bigint, 400)

            st_ovf, _ = _post("/api/optimize", {"scene": {"table": {"width_mm": "1e309"}, "elements": []}, "goal": "dm_strehl"})
            self.assertEqual(st_ovf, 400)

            st_bad, d_bad = _post("/api/optimize", {"scene": p_ao, "goal": "bogus"})
            self.assertEqual(st_bad, 400)
            self.assertFalse(d_bad["ok"])

            st_neg, d_neg = _post("/api/optimize", {"scene": p_relay, "goal": "target_beam_diameter", "target_dia_mm": -10})
            self.assertEqual(st_neg, 400)
            self.assertFalse(d_neg["ok"])

            # v2.0.0: /api/beam-compare annular mode auto-projects hole_mirror hole_dia * cos(45 deg) ~= 7.071 mm
            p_ann = next(p for p in presets.list_presets() if p["id"] == "annular_hole_mirror_etalon_800nm")
            st_ann, d_ann = _post("/api/beam-compare", {"scene": p_ann, "sample_mode": True, "profile_mode": "annular"})
            self.assertEqual(st_ann, 200)
            self.assertTrue(d_ann["ok"])
            self.assertEqual(d_ann["bit_depth"], 16)
            self.assertAlmostEqual(d_ann["metrics"]["annular"]["sim_hole_dia_mm"], 7.0711, delta=0.05)

            # Transmitted central core detector ('cam_core') must NOT inherit a hole (sim_hole_dia_mm == 0.0)
            st_core, d_core = _post("/api/beam-compare", {"scene": p_ann, "detector_id": "cam_core", "sample_mode": True, "profile_mode": "annular"})
            self.assertEqual(st_core, 200)
            self.assertEqual(d_core["metrics"]["annular"]["sim_hole_dia_mm"], 0.0)

            # Explicit sim_dia_x_mm without sim_dia_y_mm preserves symmetric sim_dia_y_mm == sim_dia_x_mm
            st_sx, d_sx = _post("/api/beam-compare", {"scene": p_ann, "sample_mode": True, "sim_dia_x_mm": 12.0})
            self.assertEqual(st_sx, 200)
            self.assertAlmostEqual(d_sx["metrics"]["sim_dia_y_mm"], 12.0, places=3)

            st_bad_pm, d_bad_pm = _post("/api/beam-compare", {"scene": p_ann, "sample_mode": True, "profile_mode": "invalid"})
            self.assertEqual(st_bad_pm, 400)
            self.assertFalse(d_bad_pm["ok"])

            st_nan_px, _ = _post("/api/beam-compare", {"scene": p_ann, "sample_mode": True, "pixel_um": "NaN"})
            self.assertEqual(st_nan_px, 400)

            # v2.1.0: /api/optimize beam_walk endpoint + mirror_ids/target_ids validation
            p_rel_pert = copy.deepcopy(p_relay)
            p_rel_pert["elements"][0]["y"] = float(p_rel_pert["elements"][0]["y"]) + 2.0
            p_rel_pert["elements"][0]["angle_deg"] = float(p_rel_pert["elements"][0]["angle_deg"]) + 1.0
            st_bw, d_bw = _post("/api/optimize", {
                "scene": p_rel_pert,
                "goal": "beam_walk",
                "mirror_ids": ["m1_fold", "m2_fold"],
                "target_ids": ["l1_input", "pinhole_sf"],
            })
            self.assertEqual(st_bw, 200)
            self.assertTrue(d_bw["ok"] and d_bw["converged"])
            self.assertLess(d_bw["after"]["near_offset_mm"], 0.01)
            self.assertLess(d_bw["after"]["far_offset_mm"], 0.01)

            st_bw_bad, _ = _post("/api/optimize", {"scene": p_rel_pert, "goal": "beam_walk", "mirror_ids": ["m1_fold"]})
            self.assertEqual(st_bw_bad, 400)

            # P1-6 / P1-D HTTP: missing or whitespace-padded element id returns 400 (never 500)
            sc_bad_id = copy.deepcopy(p_relay)
            sc_bad_id["elements"][2]["id"] = ""
            st_noid, _ = _post("/api/optimize", {"scene": sc_bad_id, "goal": "beam_walk"})
            self.assertEqual(st_noid, 400)

            sc_pad_id = copy.deepcopy(p_relay)
            sc_pad_id["elements"][1]["id"] = " m1_fold "
            st_padid, _ = _post("/api/optimize", {"scene": sc_pad_id, "goal": "beam_walk"})
            self.assertEqual(st_padid, 400)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v210_steering_pair_dof_copilot_and_mcp(self) -> None:
        all_p = presets.list_presets()
        p_relay, p_ao = all_p[0], all_p[3]

        # 1. Offline NL parser ordering: check dof vs add steering pair vs optimize beamwalk
        acts_chk, expl_chk = ce.parse_offline_command("check alignment dof", p_ao)
        self.assertEqual(acts_chk, [])
        self.assertIn("dm_main=OK", expl_chk)

        acts_chk2, expl_chk2 = ce.parse_offline_command("check beam walk", p_ao)
        self.assertEqual(acts_chk2, [])
        self.assertIn("Alignment DOF audit", expl_chk2)

        acts_add, _ = ce.parse_offline_command("add 2-mirror steering pair", p_relay)
        self.assertEqual(acts_add, [{"op": "add_steering_pair"}])

        acts_add2, _ = ce.parse_offline_command("add beam walk mirrors", p_relay)
        self.assertEqual(acts_add2, [{"op": "add_steering_pair"}])

        acts_bw, _ = ce.parse_offline_command("optimize beamwalk", p_relay)
        self.assertEqual(acts_bw, [{"op": "optimize_layout", "goal": "beam_walk"}])

        # 2. add_steering_pair upgrades an UNDERDETERMINED DM bench to OK (2 mirrors, >= 75 mm lever) without moving DM!
        sc_no_steer = {
            "name": "Bare DM Bench",
            "table": {"width_mm": 800.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 3.0, "m2": 1.0},
                },
                {
                    "id": "dm0", "type": "deformable_mirror", "label": "DM", "x": 450.0, "y": 200.0, "angle_deg": 175.0,
                    "diameter_mm": 50.0, "clear_aperture_mm": 44.0, "thickness_mm": 14.0, "params": {},
                },
                {
                    "id": "cam", "type": "camera", "label": "Cam", "x": 200.0, "y": 156.0, "angle_deg": -10.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        ver_before = ce.verify_scene_physics(sc_no_steer)
        self.assertEqual(ver_before["alignment_dof_issue_count"], 1)
        opts_before = ce._build_contextual_options(sc_no_steer, ver_before)
        self.assertTrue(any(o.get("actions") == [{"op": "add_steering_pair"}] for o in opts_before))

        r_ins = ce.run_copilot("add steering pair", sc_no_steer, mode="local")
        self.assertTrue(r_ins["ok"] and r_ins["applied"])
        self.assertEqual(r_ins["verification"]["alignment_dof_issue_count"], 0)
        self.assertEqual(r_ins["verification"]["alignment_dof"][0]["status"], "OK")
        dm_after = next(e for e in r_ins["scene"]["elements"] if e["id"] == "dm0")
        self.assertEqual((dm_after["x"], dm_after["y"]), (450.0, 200.0))

        # 2b. Codex P0-4 / P1-4 / P1-5 regressions for add_steering_pair:
        #     - Large-waist beam auto-scales steering mirrors to 76.2 mm (CA 68 mm) to avoid CA clipping (<= 75% fill)
        sc_wide = {
            "name": "Wide Inline Bench",
            "table": {"width_mm": 900.0, "height_mm": 600.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 250.0, "angle_deg": 0.0,
                    "diameter_mm": 40.0, "clear_aperture_mm": 35.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 14.0, "m2": 1.0},
                },
                {
                    "id": "flt_w", "type": "filter", "label": "Wide Window", "x": 500.0, "y": 250.0, "angle_deg": 0.0,
                    "diameter_mm": 76.2, "clear_aperture_mm": 68.0, "thickness_mm": 5.0, "params": {},
                },
                {
                    "id": "cam_w", "type": "camera", "label": "Wide Cam", "x": 750.0, "y": 250.0, "angle_deg": 180.0,
                    "diameter_mm": 76.2, "clear_aperture_mm": 68.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        r_wide = ce.run_copilot("add steering pair", sc_wide, mode="local")
        self.assertTrue(r_wide["ok"] and r_wide["applied"], msg=f"Wide steering pair failed: {r_wide['action_log']}")
        for h_w in r_wide["trace"]["hits"]:
            if str(h_w["element_id"]).startswith("m_steer"):
                self.assertLessEqual(h_w["ca_fill_pct"], 85.0)

        #     - Folded bench where M2 would block return path to camera MUST abort fail-closed (zero lost camera/feedback)
        sc_fold_tight = {
            "name": "Tight Folded Bench",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "Src", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 3.0, "m2": 1.0},
                },
                {
                    "id": "m_ret", "type": "flat_mirror", "label": "Retro Fold", "x": 300.0, "y": 200.0, "angle_deg": 178.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 9.5, "params": {},
                },
                {
                    "id": "cam_ret", "type": "camera", "label": "Return Cam", "x": 100.0, "y": 172.0, "angle_deg": -4.0,
                    "diameter_mm": 25.4, "clear_aperture_mm": 20.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        r_fold = ce.run_copilot("add steering pair", sc_fold_tight, mode="local")
        self.assertFalse(r_fold["applied"], msg="Should abort when inserted M2 blocks tight return path")
        self.assertEqual(len(r_fold["scene"]["elements"]), len(sc_fold_tight["elements"]))

        #     - Source-only scene (aborted insertion) MUST report applied=False in both local & option modes
        sc_src_only = {
            "name": "Source Only",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [copy.deepcopy(sc_no_steer["elements"][0])],
        }
        r_abort_loc = ce.run_copilot("add steering pair", sc_src_only, mode="local")
        self.assertTrue(r_abort_loc["ok"])
        self.assertFalse(r_abort_loc["applied"])
        r_abort_opt = ce.run_copilot("Insert steering", sc_src_only, direct_actions=[{"op": "add_steering_pair"}])
        self.assertTrue(r_abort_opt["ok"])
        self.assertFalse(r_abort_opt["applied"])

        #     - Narrow table (height 160 mm, src at y=80) where any >=75 mm lever pushes source OBB outside bounds MUST abort
        sc_narrow = copy.deepcopy(sc_no_steer)
        sc_narrow["table"]["height_mm"] = 160.0
        sc_narrow["elements"][0]["y"] = 80.0
        sc_narrow["elements"][1]["y"] = 80.0
        sc_narrow["elements"][2]["y"] = 36.0
        r_nar = ce.run_copilot("add steering pair", sc_narrow, mode="local")
        self.assertFalse(r_nar["applied"])
        self.assertEqual(len(r_nar["scene"]["elements"]), len(sc_narrow["elements"]))

        #     - Pass 2 P0-B: Multi-source bench where shifting Source A would redirect A into B and substitute B into Cam MUST abort!
        sc_two_src = {
            "name": "Two Source Cross-Substitution",
            "table": {"width_mm": 800.0, "height_mm": 500.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src_a", "type": "laser_source", "label": "Laser A", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "src_b", "type": "laser_source", "label": "Laser B (High Power)", "x": 200.0, "y": 300.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1000.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "flt_a", "type": "filter", "label": "Filter A", "x": 450.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 5.0, "params": {},
                },
                {
                    "id": "cam_a", "type": "camera", "label": "Cam A", "x": 650.0, "y": 200.0, "angle_deg": 180.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
            ],
        }
        # Block both +100 and -100 sides with Laser B / C so neither can cross-substitute cleanly
        sc_two_src["elements"].append({
            "id": "src_c", "type": "laser_source", "label": "Laser C", "x": 200.0, "y": 100.0, "angle_deg": 0.0,
            "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
            "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1000.0, "w0_mm": 2.0, "m2": 1.0},
        })
        r_two = ce.run_copilot("add steering pair", sc_two_src, mode="local")
        if r_two["applied"]:
            # If a clean non-100 mm lever succeeded, verify zero cross-source feedback & Cam A still gets <= 1.0 mW (from A, NOT B/C!)
            cam_h = next(h for h in r_two["trace"]["hits"] if h["element_id"] == "cam_a")
            self.assertLessEqual(cam_h["power_mw"], 1.05)
            self.assertFalse(any(s["to_id"] in ("src_a", "src_b", "src_c") for s in r_two["trace"]["segments"]))

        #     - Pass 3 P0-B: Cross-source split-beam contamination onto another source's camera MUST abort!
        sc_split_contam = {
            "name": "Cross-Source Split Contamination",
            "table": {"width_mm": 900.0, "height_mm": 600.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src_a", "type": "laser_source", "label": "Laser A", "x": 100.0, "y": 250.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "flt_a", "type": "filter", "label": "Filter A", "x": 450.0, "y": 250.0, "angle_deg": 0.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 5.0, "params": {},
                },
                {
                    "id": "cam_a", "type": "camera", "label": "Cam A", "x": 650.0, "y": 250.0, "angle_deg": 180.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0, "params": {},
                },
                # Source B splits 50/50 at BS_b; shifted M1 at (325, 350) would reflect BS_b's split arm onto Cam C!
                {
                    "id": "src_b", "type": "laser_source", "label": "Laser B (800 mW)", "x": 100.0, "y": 475.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 800.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "bs_b", "type": "beamsplitter", "label": "BS B", "x": 325.0, "y": 475.0, "angle_deg": -135.0,
                    "diameter_mm": 50.8, "clear_aperture_mm": 45.0, "thickness_mm": 4.0,
                    "params": {"R_pct": 50.0, "T_pct": 50.0, "primary_port": "T"},
                },
                {
                    "id": "cam_b", "type": "camera", "label": "Cam B", "x": 650.0, "y": 475.0, "angle_deg": 180.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0,
                    "params": {"cw_lidt_w_cm2": 1.0e8},
                },
                {
                    "id": "src_c", "type": "laser_source", "label": "Laser C", "x": 750.0, "y": 350.0, "angle_deg": 180.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 50.0,
                    "params": {"wavelength_nm": 635.0, "cw": True, "power_mw": 1.0, "w0_mm": 2.0, "m2": 1.0},
                },
                {
                    "id": "cam_c", "type": "camera", "label": "Cam C", "x": 550.0, "y": 350.0, "angle_deg": 0.0,
                    "diameter_mm": 36.0, "clear_aperture_mm": 24.0, "thickness_mm": 18.0,
                    "params": {"cw_lidt_w_cm2": 1.0e8},
                },
            ],
        }
        r_sc = ce.run_copilot("add steering pair", sc_split_contam, mode="local")
        # If applied (e.g. via -sgn upward away from BS_b), Cam C must NEVER receive Laser B's split beam!
        cam_c_hits = [h for h in r_sc["trace"]["hits"] if h["element_id"] == "cam_c"]
        self.assertEqual(len(cam_c_hits), 1)
        self.assertLessEqual(cam_c_hits[0]["power_mw"], 1.05)

        #     - Pass 2 P0-C: Ordinary CW beam dump at >100% CW limit MUST fail verify_scene_physics
        sc_cw_over = {
            "name": "CW Dump Overload",
            "table": {"width_mm": 600.0, "height_mm": 400.0, "grid_mm": 25.0},
            "elements": [
                {
                    "id": "src", "type": "laser_source", "label": "High CW", "x": 100.0, "y": 200.0, "angle_deg": 0.0,
                    "diameter_mm": 30.0, "clear_aperture_mm": 20.0, "thickness_mm": 40.0,
                    "params": {"wavelength_nm": 800.0, "cw": True, "power_mw": 1.0e8, "w0_mm": 1.0, "m2": 1.0},
                },
                {
                    "id": "dump", "type": "target", "label": "CW Dump", "x": 400.0, "y": 200.0, "angle_deg": 180.0,
                    "diameter_mm": 40.0, "clear_aperture_mm": 35.0, "thickness_mm": 16.0,
                    "params": {"cw_lidt_w_cm2": 1.0e5},
                },
            ],
        }
        ver_dump = ce.verify_scene_physics(sc_cw_over)
        self.assertFalse(ver_dump["passed"])
        self.assertGreaterEqual(ver_dump["optical_danger_count"], 1)

        #     - Pass 2 P1-C: Aborted add_steering_pair in attempt 1 must NOT be cleared by unrelated beam_walk in attempt 2
        retry_state = {"n": 0}
        def _unrelated_retry(_msgs):
            retry_state["n"] += 1
            if retry_state["n"] == 1:
                return {
                    "explanation": "Try narrow steering pair insertion",
                    "actions": [
                        {"op": "update_element", "target": "m1_fold", "x": 305.0},
                        {"op": "add_steering_pair", "lever_arm_mm": 390.0},  # impossible on 600 mm table -> aborts!
                    ],
                }
            return {
                "explanation": "Run unrelated beam_walk",
                "actions": [{"op": "optimize_layout", "goal": "beam_walk"}],
            }
        r_unrel = ce.run_copilot("insert steering pair", p_relay, mode="openai", llm_caller=_unrelated_retry, max_repair_rounds=1)
        self.assertFalse(r_unrel["applied"])

        # 3. MCP optimize_layout with goal='beam_walk' (strictly isolated offline bridge)
        orig_bridge = mcp_server.BRIDGE
        try:
            iso_bridge = mcp_server.LiveBridge("http://127.0.0.1:1")
            p_pert = copy.deepcopy(p_relay)
            p_pert["elements"][0]["y"] = float(p_pert["elements"][0]["y"]) + 2.5
            p_pert["elements"][0]["angle_deg"] = float(p_pert["elements"][0]["angle_deg"]) + 1.0
            iso_bridge._local_scene = p_pert
            iso_bridge.online = False
            mcp_server.BRIDGE = iso_bridge
            mcp_bw = mcp_server.handle_tool_call("optimize_layout", {"goal": "beam_walk"})
            self.assertTrue(mcp_bw["ok"] and mcp_bw["committed"] and mcp_bw["converged"])
            self.assertLess(mcp_bw["after"]["near_offset_mm"], 0.01)
            self.assertLess(mcp_bw["after"]["far_offset_mm"], 0.01)
        finally:
            mcp_server.BRIDGE = orig_bridge


if __name__ == "__main__":
    unittest.main()
