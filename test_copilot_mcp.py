#!/usr/bin/env python3
"""Unit & integration tests for OptiBench CAD NL Copilot, Physics Repair Loop, and stdio MCP server."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest

import copilot_engine as ce
import presets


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
        self.assertEqual(len(presets_out["presets"]), 6)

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
        r_clip = ce.run_copilot("add grating at 700,400", self.scene, mode="local")
        for iss in r_clip["verification"]["issues"]:
            if "0.0% of LIDT" in iss:
                self.fail(f"Mislabeled clipping danger as LIDT: {iss}")
        self.assertTrue(any("Clear-aperture clipping" in iss for iss in r_clip["verification"]["issues"]))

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


if __name__ == "__main__":
    unittest.main()
