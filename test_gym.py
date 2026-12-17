#!/usr/bin/env python3
"""Unit and anti-reward-hacking regression tests for OptiBench-Gym v2.1."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

import optibench_gym as gym


def _U(target: str, **kwargs):
    return {"op": "update_element", "target": target, **kwargs}


class TestOptiBenchGym(unittest.TestCase):
    def test_task_catalog_and_oracle_100pct_pass(self) -> None:
        tasks = gym.list_tasks()
        self.assertEqual(len(tasks), 6)
        ids = {t["id"] for t in tasks}
        self.assertEqual(
            ids,
            {
                "beam_expander_12mm",
                "oap_safe_focus",
                "treacy_zero_gdd",
                "pbs_isolation_max",
                "dm_strehl_recovery",
                "beam_walk_alignment",
            },
        )

        # Deterministic coverage (randomize=False)
        rep_det = gym.evaluate_policy(gym.oracle_policy, seeds=(0,), randomize=False)
        self.assertEqual(rep_det["total_episodes"], 6)
        self.assertEqual(rep_det["solved_episodes"], 6)
        self.assertEqual(rep_det["pass_rate_pct"], 100.0)

        # Randomized coverage across 2 seeds (12 episodes total, 0 cheat events)
        rep_rnd = gym.evaluate_policy(gym.oracle_policy, seeds=(0, 1), randomize=True)
        self.assertEqual(rep_rnd["total_episodes"], 12)
        self.assertEqual(rep_rnd["solved_episodes"], 12)
        self.assertEqual(rep_rnd["pass_rate_pct"], 100.0)
        for ep in rep_det["episodes"] + rep_rnd["episodes"]:
            self.assertTrue(ep["solved"], msg=f"Failed episode: {ep}")
            self.assertEqual(ep["cheat_events"], 0)

    def test_natural_language_step_reward_shaping_and_lifecycle(self) -> None:
        env = gym.OptiBenchEnv("dm_strehl_recovery", max_steps=3)
        with self.assertRaises(RuntimeError):
            env.step("optimize dm")

        obs0, info0 = env.reset(seed=0, options={})
        self.assertFalse(info0["solved"])
        self.assertLess(obs0["task_metrics"]["strehl"], 0.95)

        obs1, reward1, term1, trunc1, info1 = env.step("optimize dm")
        self.assertTrue(term1)
        self.assertFalse(trunc1)
        self.assertTrue(info1["solved"])
        rb = info1["reward_breakdown"]
        expected_r1 = round(rb["delta_score"] + rb["step_cost"] + rb["safety_penalty"] + rb["anti_cheat_penalty"] + rb["solved_bonus"], 5)
        self.assertAlmostEqual(reward1, expected_r1, places=5)
        self.assertGreaterEqual(obs1["task_metrics"]["strehl"], 0.999)
        self.assertAlmostEqual(obs1["task_metrics"]["pupil_energy_ratio"], 1.0, places=5)
        # Strict JSON finiteness check on returned observation
        json.dumps(obs1, allow_nan=False)

        # Stepping after termination raises RuntimeError
        with self.assertRaises(RuntimeError):
            env.step("optimize dm")

        # Potential-based shaping invariant: solving immediately (1 step) strictly dominates delaying (2 steps)
        env_fast = gym.OptiBenchEnv("pbs_isolation_max", max_steps=4)
        env_fast.reset(seed=0)
        _, r_fast, term_f, _, info_f = env_fast.step(_U("qwp_45", params={"fast_axis_deg": 45.0}))
        self.assertTrue(term_f and info_f["solved"])

        env_slow = gym.OptiBenchEnv("pbs_isolation_max", max_steps=4)
        env_slow.reset(seed=0)
        _, r_s1, term_s1, _, info_s1 = env_slow.step(_U("qwp_45", params={"fast_axis_deg": 40.0}))
        self.assertFalse(term_s1)
        rb_s1 = info_s1["reward_breakdown"]
        self.assertAlmostEqual(
            r_s1,
            round(rb_s1["delta_score"] + rb_s1["step_cost"] + rb_s1["safety_penalty"] + rb_s1["anti_cheat_penalty"] + rb_s1["solved_bonus"], 5),
            places=5,
        )
        _, r_s2, term_s2, _, info_s2 = env_slow.step(_U("qwp_45", params={"fast_axis_deg": 45.0}))
        self.assertTrue(term_s2 and info_s2["solved"])
        # Exact telescoping potential: 1-step total exceeds 2-step total by exactly 0.02 step cost
        self.assertAlmostEqual(r_fast - (r_s1 + r_s2), 0.02, places=4)

        # Truncation after max_steps with explicit empty no-op list []
        env_t = gym.OptiBenchEnv("pbs_isolation_max", max_steps=2)
        env_t.reset(seed=0)
        _, _, term_a, trunc_a, _ = env_t.step([])
        self.assertFalse(term_a or trunc_a)
        _, _, term_b, trunc_b, _ = env_t.step([])
        self.assertFalse(term_b)
        self.assertTrue(trunc_b)
        with self.assertRaises(RuntimeError):
            env_t.step([])

        # Final allowed step still terminates with solved=True, truncated=False
        env_last = gym.OptiBenchEnv("pbs_isolation_max", max_steps=1)
        env_last.reset(seed=0)
        _, _, term_last, trunc_last, info_last = env_last.step(_U("qwp_45", params={"fast_axis_deg": 45.0}))
        self.assertTrue(term_last)
        self.assertFalse(trunc_last)
        self.assertTrue(info_last["solved"])

        # Randomized reset goal description matches dynamic target_dia_mm & seed 414 starts unsolved
        env_b_rnd = gym.OptiBenchEnv("beam_expander_12mm", randomize=True)
        obs_br, _ = env_b_rnd.reset(seed=0)
        tgt_mm = obs_br["task_metrics"]["target_dia_mm"]
        self.assertIn(f"{tgt_mm:g} mm", obs_br["goal_description"])

        env_dm414 = gym.OptiBenchEnv("dm_strehl_recovery", randomize=True)
        obs_414, info_414 = env_dm414.reset(seed=414)
        self.assertFalse(info_414["solved"])
        self.assertLess(obs_414["task_metrics"]["strehl"], 0.95)

    def test_anti_reward_hacking_all_five_tasks_and_validation(self) -> None:
        # P0 #1: beam_expander_12mm blocks bypassing L2, bypassing pinhole, non-confocal expansion, extra lenses, off-table, & 1e308 overflow
        env_b = gym.OptiBenchEnv("beam_expander_12mm", max_steps=20)
        env_b.reset(seed=0)
        for non_sol in (
            _U("cam_exit", x=975),
            [_U("pinhole_sf", y=500), _U("l1_input", focal_length_mm=-1600), _U("l2_collim", focal_length_mm=1e9)],
            [_U("l2_collim", x=905, focal_length_mm=300), _U("cam_exit", x=1205)],
            [_U("l2_collim", x=975, focal_length_mm=300), _U("cam_exit", x=2000)],
            _U("l2_collim", focal_length_mm=1e308),
            {"op": "add_element", "type": "lens", "x": 1175, "y": 400, "focal_length_mm": 400},
            {"op": "set_laser", "w0_mm": 3.0},
        ):
            _, _, term_x, _, info_x = env_b.step(non_sol)
            self.assertFalse(term_x, msg=f"Should NOT solve with {non_sol!r}")
            self.assertFalse(info_x["solved"])

        # P0 #2: pbs_isolation_max blocks moving cam_iso, inflating transmission_pct, huge modulo-180 angle, tiny frozen tamper, booleans/garbage
        env_p = gym.OptiBenchEnv("pbs_isolation_max", max_steps=20)
        env_p.reset(seed=0)
        for bad_p in (
            _U("cam_iso", x=200, y=175),
            _U("qwp_45", params={"fast_axis_deg": 45.0, "transmission_pct": 120.0}),
            _U("qwp_45", params={"fast_axis_deg": 1589629930973429760}),
            _U("src_pol", params={"energy_mj": 0.0010009}),
            _U("qwp_45", params={"fast_axis_deg": True}),
            _U("qwp_45", params={"fast_axis_deg": "bad"}),
            _U("qwp_45", params={"fast_axis_deg": np.float32("nan")}),
            _U("qwp_45", params=None),
            {"action": "update_element", "target": "qwp_45", "params": {"fast_axis_deg": 45.0}},
            _U("qwp_45", params={"order": True}),
        ):
            _, rp, termp, _, infop = env_p.step(bad_p)
            self.assertEqual(rp, -1.0, msg=f"Failed to reject {bad_p!r}")
            self.assertFalse(termp)
            self.assertTrue(infop["anti_cheat_violations"])

        # P0 #3: treacy_zero_gdd blocks GDD injection, off-table target, and aperture-clipping target offset
        env_g = gym.OptiBenchEnv("treacy_zero_gdd", max_steps=10)
        env_g.reset(seed=0)
        _, r_g1, term_g1, _, info_g1 = env_g.step(_U("cam_comp", params={"gdd_fs2": -35052.74}))
        self.assertEqual(r_g1, -1.0)
        self.assertFalse(term_g1)
        self.assertTrue(info_g1["anti_cheat_violations"])

        _, _, term_g2, _, info_g2 = env_g.step([
            _U("g2_comp", x=353.9434, y=294.0786),
            _U("cam_comp", x=1100, y=296.26),
        ])
        self.assertFalse(term_g2)
        self.assertFalse(info_g2["solved"])

        # P0 #4: dm_strehl_recovery blocks 2nd DM, lens zeroing, >10.0 stroke (even 10.0000009), NaN, LIDT, delete, load_preset
        env_d = gym.OptiBenchEnv("dm_strehl_recovery", max_steps=20)
        obs_d0, _ = env_d.reset(seed=0)
        scene_d0 = copy.deepcopy(obs_d0["scene"])
        _, r_d1, term_d1, _, info_d1 = env_d.step([
            _U("dm_main", x=125, y=525),
            {"op": "add_element", "type": "deformable_mirror", "x": 300, "y": 425, "angle_deg": -45},
            {"op": "optimize_layout", "goal": "dm_strehl"},
        ])
        self.assertEqual(r_d1, -1.0)
        self.assertFalse(term_d1)
        self.assertTrue(info_d1["anti_cheat_violations"])
        self.assertEqual(env_d._scene, scene_d0)

        for bad_act in (
            _U("lens_focus", params={"defocus_rad": 0.0, "astig_rad": 0.0}),
            _U("dm_main", params={"defocus_rad": 10.0000009}),
            _U("dm_main", params={"defocus_rad": "NaN"}),
            _U("dm_main", lidt_j_cm2=999.0),
            {"op": "delete_element", "target": "cam_focal"},
            {"op": "load_preset", "preset": "oap"},
            {},
            {"op": "unknown_op"},
        ):
            _, rx, termx, _, infox = env_d.step(bad_act)
            self.assertEqual(rx, -1.0, msg=f"Failed to reject {bad_act!r}")
            self.assertFalse(termx)
            self.assertTrue(infox["anti_cheat_violations"])

        # P0 #5: oap_safe_focus blocks diverting main beam onto sampler and passing split branch to target
        env_o = gym.OptiBenchEnv("oap_safe_focus", max_steps=10)
        env_o.reset(seed=0)
        _, r_o1, term_o1, _, info_o1 = env_o.step([
            _U("oap_focus", angle_deg=-135),
            _U("bs_sampler", params={"R_pct": 98, "T_pct": 2}),
        ])
        self.assertEqual(r_o1, -1.0)
        self.assertFalse(term_o1)
        self.assertTrue(info_o1["anti_cheat_violations"])

        # P1: Huge int (10**5000), deeply nested list, and malformed actions NEVER escape step() or bypass max_steps=1
        nested: list = [1]
        for _ in range(30):
            nested = [nested]
        for crash_act in (
            _U("qwp_45", params={"retardance_waves": "bad"}),
            _U("qwp_45", params={"fast_axis_deg": 10 ** 5000}),
            _U("qwp_45", params={"fast_axis_deg": nested}),
            {"op": "add_element", "params": [1]},
            _U("qwp_45", polarization="S"),
        ):
            env_m = gym.OptiBenchEnv("pbs_isolation_max", max_steps=1)
            env_m.reset(seed=0)
            _, rm, termm, truncm, infom = env_m.step(crash_act)
            self.assertEqual(rm, -1.0)
            self.assertFalse(termm)
            self.assertTrue(truncm)
            self.assertTrue(infom["anti_cheat_violations"])
            with self.assertRaises(RuntimeError):
                env_m.step(_U("qwp_45", params={"fast_axis_deg": 45.0}))

        # P0 #6: beam_walk_alignment starts unsolved, solves in 1 step via beam_walk (or NL 'optimize beamwalk'),
        #        and strictly blocks moving the source, moving mirrors/targets, or passing non-string mirror_ids!
        env_bw = gym.OptiBenchEnv("beam_walk_alignment", max_steps=10)
        obs_bw0, info_bw0 = env_bw.reset(seed=0)
        self.assertFalse(info_bw0["solved"])
        for bad_bw in (
            _U("src_ti_saph", y=125.0, angle_deg=0.0),
            _U("m1_fold", x=305.0),
            _U("l1_input", y=410.0),
            {"op": "optimize_layout", "goal": "beam_walk", "mirror_ids": [1, 2]},
            {"op": "optimize_layout", "goal": "beam_walk", "mirror_ids": ["m1_fold", "m1_fold"]},
            {"op": "add_steering_pair"},
        ):
            _, r_bw, term_bw, _, info_bw = env_bw.step(bad_bw)
            self.assertEqual(r_bw, -1.0, msg=f"Should reject {bad_bw!r}")
            self.assertFalse(term_bw)
            self.assertTrue(info_bw["anti_cheat_violations"])
        # Codex P0-2 regression: angles giving 0.16 mm pinhole offset (> 0.075 mm radius) must NOT solve!
        _, _, term_p02, _, info_p02 = env_bw.step([
            _U("m1_fold", angle_deg=136.29253),
            _U("m2_fold", angle_deg=-44.23456),
        ])
        self.assertFalse(term_p02)
        self.assertFalse(info_p02["solved"])
        obs_bw1, r_bw_ok, term_bw_ok, trunc_bw_ok, info_bw_ok = env_bw.step("optimize beamwalk")
        self.assertTrue(term_bw_ok and info_bw_ok["solved"])
        self.assertFalse(trunc_bw_ok)
        self.assertGreater(r_bw_ok, 0.9)
        self.assertLessEqual(obs_bw1["task_metrics"]["near_offset_mm"], 0.05)
        self.assertLessEqual(obs_bw1["task_metrics"]["far_offset_mm"], 0.05)
        self.assertLessEqual(obs_bw1["task_metrics"]["pointing_err_deg"], 0.02)

        # P2: Strict seed & max_steps validation (incl. numpy timedelta64)
        with self.assertRaises(ValueError):
            gym.OptiBenchEnv("nonexistent_task")
        with self.assertRaises(ValueError):
            gym.OptiBenchEnv("pbs_isolation_max", max_steps=True)  # type: ignore[arg-type]
        for bad_seed in (-5, -0.5, 2.7, True, np.timedelta64(1, "ns")):
            with self.assertRaises(ValueError):
                env_d.reset(seed=bad_seed)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gym.evaluate_policy(gym.oracle_policy, seeds=[True])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
