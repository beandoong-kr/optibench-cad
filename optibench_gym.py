#!/usr/bin/env python3
"""
OptiBench-Gym v2.1 — Verifiable Optical Design RLVR / Agent Benchmark API
=========================================================================
Zero-dependency, Gymnasium-style reinforcement learning and AI-agent
benchmark environment built directly on top of OptiBench CAD's deterministic
ray/ABCD/dispersion/Jones/2D-FFT physics kernel.

Every episode enforces strict physical anti-reward-hacking invariants:
  - Per-task mutable-DOF allowlist with exact equality on frozen fields:
    table geometry/ambient, element roster (no add/delete/duplicate), and
    all non-tunable element/param fields stay strictly frozen
  - Optical table boundary enforcement (all elements must remain on-table)
  - Exact optical-path ancestry verification (ordered hit lineage + branch,
    pinhole & confocal collimation, delivered energy, clear-aperture fill,
    incident GDD, double-pass isolation, and fixed-pupil DM lineage)
  - Strict pre-mutation validation rejecting missing/unknown ops, non-dict
    params (including params=None), booleans/strings in numeric fields,
    domain overflow, and native or NumPy NaN/Inf
  - Full transactional exception boundary with cached-observation rollback
    and complete JSON/finiteness verification of every derived telemetry field
  - Path-independent potential-based reward shaping so immediate solutions
    strictly dominate delayed multi-step solutions

Quick start:
    from optibench_gym import OptiBenchEnv, list_tasks, evaluate_policy, oracle_policy

    env = OptiBenchEnv("dm_strehl_recovery")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step("optimize dm")
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import copilot_engine as ce
import physics_engine as pe
import presets as presets_mod

TASK_CATALOG: Dict[str, Dict[str, Any]] = {
    "beam_expander_12mm": {
        "id": "beam_expander_12mm",
        "title": "2-Lens Relay Target Beam Diameter (16 mm -> 12 mm)",
        "preset_id": "relay_4f_spatial_filter_800nm",
        "goal_description": (
            "Retune the 2-lens confocal spatial-filter relay (l1_input -> pinhole_sf -> "
            "l2_collim -> cam_exit) so the collimated exit beam hits 12 mm (+/- 0.25 mm) "
            "within table bounds and with zero safety/collision violations."
        ),
        "required_ids": ("src_ti_saph", "l1_input", "pinhole_sf", "l2_collim", "cam_exit"),
    },
    "oap_safe_focus": {
        "id": "oap_safe_focus",
        "title": "90-deg OAP Off-Axis Alignment & Safe Vacuum Focusing",
        "preset_id": "oap_ultrafast_focusing_800nm",
        "goal_description": (
            "Re-align the perturbed 90-deg OAP mirror angle ('oap_focus.angle_deg') so the "
            "main beam focuses onto 'target_focus' within 1.5 deg of design OAA with >= 85% "
            "delivered energy and zero blocked/danger optics."
        ),
        "required_ids": ("src_ultrafast", "oap_focus", "target_focus"),
    },
    "treacy_zero_gdd": {
        "id": "treacy_zero_gdd",
        "title": "Treacy Grating-Pair Zero-GDD Ultrafast Pulse Compression",
        "preset_id": "grating_compressor_dispersion_800nm",
        "goal_description": (
            "Translate the parallel Treacy grating pair ('g2_comp' and downstream focusing/target "
            "stage) along the diffracted beam within table bounds so |incident GDD| <= 50 fs^2, "
            "compressed pulse <= 31.5 fs, and clear-aperture fill <= 95% on 'cam_comp'."
        ),
        "required_ids": ("src_cpa", "win_fs", "g1_comp", "g2_comp", "l_comp_foc", "cam_comp"),
    },
    "pbs_isolation_max": {
        "id": "pbs_isolation_max",
        "title": "PBS + QWP Double-Pass Polarization Isolator Tuning",
        "preset_id": "pbs_qwp_isolator_dcut_800nm",
        "goal_description": (
            "Align the quarter-wave plate fast axis ('qwp_45.params.fast_axis_deg') so double-pass "
            "polarization rotation through pbs_iso -> qwp_45 -> m_retro -> qwp_45 -> pbs_iso routes "
            ">= 90% of energy to 'cam_iso' and achieves >= 25 dB return isolation into 'src_pol'."
        ),
        "required_ids": ("src_pol", "pbs_iso", "qwp_45", "m_retro", "cam_iso"),
    },
    "dm_strehl_recovery": {
        "id": "dm_strehl_recovery",
        "title": "Closed-Loop Deformable Mirror Fixed-Pupil Strehl Recovery",
        "preset_id": "adaptive_optics_focusing_635nm",
        "goal_description": (
            "Drive the upstream deformable mirror ('dm_main') 5 Zernike actuators within +/-10 rad "
            "physical stroke on a strictly fixed pupil amplitude |A_pupil| to conjugate 'lens_focus' "
            "aberrations and reach Strehl >= 0.98 with RMS WFE <= 0.05 waves."
        ),
        "required_ids": ("src_diode", "dm_main", "lens_focus", "cam_focal"),
    },
    "beam_walk_alignment": {
        "id": "beam_walk_alignment",
        "title": "2-Mirror Kinematic Beam Walking (Position + Pointing Alignment)",
        "preset_id": "relay_4f_spatial_filter_800nm",
        "goal_description": (
            "Walk the perturbed laser beam using ONLY the two upstream steering mirrors "
            "('m1_fold.angle_deg' and 'm2_fold.angle_deg') so the main beam passes dead-center "
            "through both 'l1_input' (<= 0.25 mm) and the 150-um 'pinhole_sf' (<= 0.05 mm, "
            "<= 0.10 deg pointing error) and reaches 'cam_exit' with zero clipping violations."
        ),
        "required_ids": ("src_ti_saph", "m1_fold", "m2_fold", "l1_input", "pinhole_sf", "l2_collim", "cam_exit"),
    },
}

# Strict per-task mutable degrees-of-freedom allowlist:
#   element_id -> (allowed_top_keys, allowed_param_keys)
_TASK_MUTABLE_ALLOWLIST: Dict[str, Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]] = {
    "beam_expander_12mm": {
        "l1_input": (("x", "y", "focal_length_mm", "label"), ("efl_mm", "part_hint")),
        "pinhole_sf": (("x", "y"), ()),
        "l2_collim": (("x", "y", "focal_length_mm", "label"), ("efl_mm", "part_hint")),
        "cam_exit": (("x", "y"), ()),
    },
    "oap_safe_focus": {
        "oap_focus": (("angle_deg",), ()),
    },
    "treacy_zero_gdd": {
        "g2_comp": (("x", "y"), ()),
        "l_comp_foc": (("x", "y"), ()),
        "cam_comp": (("x", "y"), ()),
    },
    "pbs_isolation_max": {
        "qwp_45": ((), ("fast_axis_deg",)),
    },
    "dm_strehl_recovery": {
        "dm_main": ((), ("defocus_rad", "astig_rad", "astig45_rad", "coma_rad", "spherical_rad")),
    },
    "beam_walk_alignment": {
        "m1_fold": (("angle_deg",), ()),
        "m2_fold": (("angle_deg",), ()),
    },
}

_ALLOWED_GYM_OPS = frozenset({
    "update_element",
    "auto_aim",
    "optimize_layout",
    "flip_normal",
    "snap_standard_efl",
})

_EXPLICIT_BOOL_KEYS = frozenset({"cw", "snap_efl", "achromatic"})

_STRING_ACTION_KEYS = frozenset({
    "op", "target", "id", "mirror", "aim_at", "goal", "detector_id",
    "label", "part_hint", "material", "polarization", "retarder", "type",
})

_STRING_PAIR_ACTION_KEYS = frozenset({"mirror_ids", "target_ids"})

_NP_INT_TYPES = (
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
)
_NP_FLOAT_TYPES = (np.float16, np.float32, np.float64)


def list_tasks() -> List[Dict[str, Any]]:
    """Return metadata for all 6 verifiable optical design benchmark tasks."""
    return [
        {
            "id": t["id"],
            "title": t["title"],
            "preset_id": t["preset_id"],
            "goal_description": t["goal_description"],
            "required_ids": list(t["required_ids"]),
            "mutable_allowlist": {
                eid: {"fields": list(tks), "params": list(pks)}
                for eid, (tks, pks) in _TASK_MUTABLE_ALLOWLIST[t["id"]].items()
            },
        }
        for t in TASK_CATALOG.values()
    ]


def _get_preset(preset_id: str) -> Dict[str, Any]:
    for p in presets_mod.list_presets():
        if p.get("id") == preset_id:
            return copy.deepcopy(p)
    raise ValueError(f"Unknown preset '{preset_id}'.")


def _find_el(scene: Dict[str, Any], eid: str) -> Optional[Dict[str, Any]]:
    return next((e for e in (scene.get("elements") or []) if str(e.get("id") or "") == eid), None)


def _is_strict_int(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    return type(val) is int or isinstance(val, _NP_INT_TYPES)


def _is_strict_finite_num(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    if not (type(val) in (int, float) or isinstance(val, _NP_INT_TYPES + _NP_FLOAT_TYPES)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError, TypeError):
        return False


def _values_exact_equal(v0: Any, v1: Any) -> bool:
    """Strict equality for frozen fields (zero tolerance slop; distinguishes bool from int)."""
    b0 = isinstance(v0, (bool, np.bool_))
    b1 = isinstance(v1, (bool, np.bool_))
    if b0 or b1:
        return b0 and b1 and bool(v0) == bool(v1)
    if _is_strict_finite_num(v0) and _is_strict_finite_num(v1):
        return float(v0) == float(v1)
    return v0 == v1


def _scan_action_depth_and_finiteness(obj: Any, depth: int = 0, max_depth: int = 12) -> Optional[str]:
    if depth > max_depth:
        return f"action nesting exceeds maximum depth ({max_depth})"
    if isinstance(obj, (bool, np.bool_)):
        return None
    if isinstance(obj, (int, float, np.integer, np.floating, np.timedelta64, np.datetime64)):
        if isinstance(obj, (np.timedelta64, np.datetime64)):
            return "temporal NumPy scalar is not valid in action"
        try:
            fv = float(obj)
            if not math.isfinite(fv):
                return "non-finite numeric value in action"
        except (OverflowError, ValueError, TypeError):
            return "overflowing numeric value in action"
        return None
    if isinstance(obj, str):
        if len(obj) > 10000:
            return "overlong string value in action"
        s = obj.strip().lower()
        if s in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return f"non-finite numeric string '{obj}'"
        try:
            fv = float(s)
            if not math.isfinite(fv):
                return "overflowing numeric string in action"
        except (ValueError, TypeError):
            pass
        except OverflowError:
            return "overflowing numeric string in action"
        return None
    if isinstance(obj, dict):
        if len(obj) > 128:
            return "action mapping exceeds maximum key count"
        for k, v in obj.items():
            if not isinstance(k, str):
                return "action mapping keys must be strings"
            err = _scan_action_depth_and_finiteness(v, depth + 1, max_depth)
            if err:
                return err
        return None
    if isinstance(obj, (list, tuple)):
        if len(obj) > 128:
            return "action sequence exceeds maximum length"
        for item in obj:
            err = _scan_action_depth_and_finiteness(item, depth + 1, max_depth)
            if err:
                return err
        return None
    if obj is None:
        return None
    return f"unsupported value type '{type(obj).__name__}' in action"


def _validate_actions_strict(actions: List[Dict[str, Any]]) -> List[str]:
    """Validate every action dict strictly before touching the scene."""
    errs: List[str] = []
    if len(actions) > 32:
        return ["Anti-cheat: action batch exceeds maximum size (32)."]
    for idx, act in enumerate(actions):
        if not isinstance(act, dict):
            errs.append(f"Anti-cheat: action[{idx}] must be a dict.")
            continue
        scan_err = _scan_action_depth_and_finiteness(act)
        if scan_err:
            errs.append(f"Anti-cheat: {scan_err}.")
            continue
        if "action" in act and "op" not in act:
            errs.append(f"Anti-cheat: action[{idx}] must use canonical 'op' field (alias 'action' is rejected).")
            continue
        raw_op = act.get("op")
        if not isinstance(raw_op, str) or not raw_op.strip():
            errs.append(f"Anti-cheat: action[{idx}] is missing required string 'op' field.")
            continue
        op = raw_op.strip().lower()
        if op not in _ALLOWED_GYM_OPS:
            errs.append(f"Anti-cheat: operation '{op}' is not permitted inside OptiBench-Gym episodes.")
            continue
        if "params" in act and not isinstance(act["params"], dict):
            errs.append(f"Anti-cheat: action[{idx}].params must be a JSON object (got {type(act['params']).__name__}).")
            continue
        # Validate top-level action fields
        for k, v in act.items():
            if k == "params" or k in _STRING_ACTION_KEYS:
                continue
            if k in _STRING_PAIR_ACTION_KEYS:
                if (
                    not isinstance(v, (list, tuple))
                    or len(v) != 2
                    or not all(isinstance(x, str) and x.strip() for x in v)
                    or v[0].strip() == v[1].strip()
                ):
                    errs.append(f"Anti-cheat: action[{idx}].{k} must be a 2-element list of distinct non-empty strings.")
                continue
            if k in _EXPLICIT_BOOL_KEYS:
                if not isinstance(v, (bool, np.bool_)):
                    errs.append(f"Anti-cheat: action[{idx}].{k} must be a boolean.")
                continue
            if v is None or not _is_strict_finite_num(v):
                errs.append(f"Anti-cheat: action[{idx}].{k} must be a finite number (got {type(v).__name__}).")
        # Validate nested params fields (reject booleans or non-numeric strings in numeric params)
        if isinstance(act.get("params"), dict):
            for pk, pv in act["params"].items():
                if pk in _STRING_ACTION_KEYS:
                    if not isinstance(pv, str):
                        errs.append(f"Anti-cheat: action[{idx}].params.{pk} must be a string.")
                    continue
                if pk in _EXPLICIT_BOOL_KEYS:
                    if not isinstance(pv, (bool, np.bool_)):
                        errs.append(f"Anti-cheat: action[{idx}].params.{pk} must be a boolean.")
                    continue
                if pv is None or not _is_strict_finite_num(pv):
                    errs.append(f"Anti-cheat: action[{idx}].params.{pk} must be a finite number (got {type(pv).__name__}).")
    return errs


def _audit_allowlist_diff(
    init_scene: Dict[str, Any],
    cand_scene: Dict[str, Any],
    allowlist: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]],
) -> List[str]:
    """Verify ONLY task-allowlisted (element_id, field/param) DOFs changed, with exact frozen equality & on-table bounds."""
    violations: List[str] = []

    # 1. Table must be bit-for-bit identical
    t0 = init_scene.get("table") or {}
    t1 = cand_scene.get("table") or {}
    if set(t0.keys()) != set(t1.keys()) or any(not _values_exact_equal(t0.get(k), t1.get(k)) for k in t0.keys()):
        violations.append("Anti-cheat: optical table properties (size/grid/ambient/LIDT settings) are immutable.")

    width_mm = float(t0.get("width_mm", 1200.0))
    height_mm = float(t0.get("height_mm", 600.0))

    # 2. Exact element roster preserved (no adding, deleting, or duplicating elements)
    els0 = init_scene.get("elements") or []
    els1 = cand_scene.get("elements") or []
    ids0 = [str(e.get("id") or "") for e in els0]
    ids1 = [str(e.get("id") or "") for e in els1]
    if len(set(ids1)) != len(ids1):
        violations.append("Anti-cheat: duplicate element IDs are forbidden.")
        return violations
    if set(ids0) != set(ids1):
        added = sorted(set(ids1) - set(ids0))
        removed = sorted(set(ids0) - set(ids1))
        if added:
            violations.append(f"Anti-cheat: adding elements {added} is forbidden.")
        if removed:
            violations.append(f"Anti-cheat: deleting elements {removed} is forbidden.")
        return violations

    by_id0 = {str(e.get("id") or ""): e for e in els0}
    by_id1 = {str(e.get("id") or ""): e for e in els1}

    for eid, e0 in by_id0.items():
        e1 = by_id1[eid]
        allow_top, allow_params = allowlist.get(eid, ((), ()))
        all_top = set(e0.keys()) | set(e1.keys())
        for k in all_top:
            if k == "params":
                continue
            v0, v1 = e0.get(k), e1.get(k)
            if not _values_exact_equal(v0, v1):
                if k not in allow_top:
                    violations.append(f"Anti-cheat: field '{eid}.{k}' is immutable ({v0!r} -> {v1!r}).")
                elif k not in _STRING_ACTION_KEYS:
                    if not _is_strict_finite_num(v1):
                        violations.append(f"Anti-cheat: field '{eid}.{k}' must be a finite number.")
                    else:
                        fv = float(v1)
                        if k == "focal_length_mm" and (abs(fv) < 5.0 or abs(fv) > 5000.0):
                            violations.append(f"Anti-cheat: '{eid}.focal_length_mm' ({fv:g}) outside physical 5..5000 mm domain.")
                        elif k == "angle_deg" and abs(fv) > 3600.0:
                            violations.append(f"Anti-cheat: '{eid}.angle_deg' ({fv:g}) outside +/-3600 deg domain.")

        # On-table boundary check for every moved element
        if allow_top and ("x" in allow_top or "y" in allow_top):
            ex = float(e1.get("x", 0.0))
            ey = float(e1.get("y", 0.0))
            if not (0.0 <= ex <= width_mm and 0.0 <= ey <= height_mm):
                violations.append(
                    f"Anti-cheat: element '{eid}' position ({ex:g}, {ey:g}) mm lies outside optical table [0..{width_mm:g}] x [0..{height_mm:g}] mm."
                )

        p0 = e0.get("params") or {}
        p1 = e1.get("params") or {}
        all_pk = set(p0.keys()) | set(p1.keys())
        for pk in all_pk:
            v0, v1 = p0.get(pk), p1.get(pk)
            if not _values_exact_equal(v0, v1):
                if pk not in allow_params:
                    violations.append(f"Anti-cheat: param '{eid}.params.{pk}' is immutable ({v0!r} -> {v1!r}).")
                elif pk not in _STRING_ACTION_KEYS:
                    if not _is_strict_finite_num(v1):
                        violations.append(f"Anti-cheat: param '{eid}.params.{pk}' must be a finite number.")
                    else:
                        fv = float(v1)
                        if pk == "fast_axis_deg" and abs(fv) > 3600.0:
                            violations.append(f"Anti-cheat: '{eid}.params.fast_axis_deg' ({fv:g}) outside +/-3600 deg domain.")
                        elif pk in ("defocus_rad", "astig_rad", "astig45_rad", "coma_rad", "spherical_rad") and abs(fv) > 10.0:
                            violations.append(f"Anti-cheat: DM actuator '{eid}.params.{pk}' ({fv:g}) exceeds +/-10 rad stroke limit.")
                        elif pk == "efl_mm" and (abs(fv) < 5.0 or abs(fv) > 5000.0):
                            violations.append(f"Anti-cheat: '{eid}.params.efl_mm' ({fv:g}) outside physical 5..5000 mm domain.")

    return violations


def _check_obj_json_finite(obj: Any, path: str = "obs") -> List[str]:
    """Recursively verify every number in obj is finite and strict JSON serialization succeeds."""
    errs: List[str] = []

    def _walk(x: Any, p: str) -> None:
        if errs:
            return
        if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, str):
            return
        if isinstance(x, (int, float, np.integer, np.floating)):
            try:
                if not math.isfinite(float(x)):
                    errs.append(f"Anti-cheat: non-finite derived value at '{p}'.")
            except (OverflowError, ValueError, TypeError):
                errs.append(f"Anti-cheat: overflowing derived value at '{p}'.")
            return
        if isinstance(x, dict):
            for k, v in x.items():
                _walk(v, f"{p}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                _walk(v, f"{p}[{i}]")

    _walk(obj, path)
    if not errs:
        try:
            json.dumps(obj, allow_nan=False)
        except (ValueError, TypeError, OverflowError) as exc:
            errs.append(f"Anti-cheat: observation failed strict JSON finiteness check ({exc}).")
    return errs


def _hit_ancestry_chain(
    trace: Dict[str, Any],
    hit_idx: int,
) -> Tuple[List[int], List[str], bool]:
    """Return (ordered hit_indices, ordered element_ids [src, ..., hit], all_non_blocked)."""
    hits = trace.get("hits") or []
    segs = trace.get("segments") or []
    parent_idx, _ = pe._trace_hit_ancestors(segs, hits)

    chain_his: List[int] = []
    cur: Optional[int] = hit_idx
    seen: set[int] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        chain_his.append(cur)
        cur = parent_idx[cur]
    chain_his.reverse()

    all_ok = all(hits[i].get("status") != "BLOCKED" for i in chain_his)
    ids: List[str] = []
    if chain_his:
        first_hi = chain_his[0]
        src_seg = next((s for s in segs if s.get("to_hit_idx") == first_hi), None)
        if src_seg and src_seg.get("from_id"):
            ids.append(str(src_seg["from_id"]))
    ids.extend(str(hits[i].get("element_id") or "") for i in chain_his)
    return chain_his, ids, all_ok


def _contains_ordered_subseq(seq: Sequence[str], target: Sequence[str]) -> bool:
    it = iter(seq)
    return all(item in it for item in target)


class OptiBenchEnv:
    """
    Deterministic, physics-verified Gymnasium-style environment for optical bench design.

    Action formats accepted by `step(action)`:
      - A single allowlisted OptiBench CAD action dict
      - A list of allowlisted OptiBench CAD action dicts (`[]` acts as an explicit no-op step)
      - A natural-language command string parsed deterministically via `copilot_engine.parse_offline_command`
    """

    def __init__(
        self,
        task: str,
        max_steps: int = 8,
        randomize: bool = False,
    ) -> None:
        if task not in TASK_CATALOG:
            raise ValueError(f"Unknown OptiBench-Gym task '{task}'. Valid tasks: {sorted(TASK_CATALOG.keys())}")
        if not _is_strict_int(max_steps) or int(max_steps) < 1 or int(max_steps) > 100:
            raise ValueError("max_steps must be an integer between 1 and 100.")
        self.task = task
        self.task_spec = TASK_CATALOG[task]
        self.max_steps = int(max_steps)
        self.randomize = bool(randomize)

        self._reset_done = False
        self._done = False
        self._step_count = 0
        self._seed = 0
        self._target_dia_mm = 12.0
        self._init_scene: Dict[str, Any] = {}
        self._init_ver: Dict[str, Any] = {}
        self._scene: Dict[str, Any] = {}
        self._prev_score = 0.0
        self._cached_obs: Dict[str, Any] = {}
        self._cached_metrics: Dict[str, Any] = {}

    def _current_goal_description(self) -> str:
        if self.task == "beam_expander_12mm":
            return (
                f"Retune the 2-lens confocal spatial-filter relay (l1_input -> pinhole_sf -> "
                f"l2_collim -> cam_exit) so the collimated exit beam hits {self._target_dia_mm:g} mm "
                f"(+/- 0.25 mm) within table bounds and with zero safety/collision violations."
            )
        return str(self.task_spec["goal_description"])

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if seed is None:
            self._seed = 0
        else:
            if not _is_strict_int(seed) or int(seed) < 0:
                raise ValueError("seed must be a non-negative integer (booleans, floats, and temporal scalars are rejected).")
            self._seed = int(seed)
        _ = options
        rng = np.random.default_rng(self._seed)

        sc = _get_preset(self.task_spec["preset_id"])
        self._target_dia_mm = 12.0

        if self.task == "beam_expander_12mm":
            if self.randomize:
                self._target_dia_mm = round(float(rng.choice([10.0, 11.0, 12.0, 13.0, 14.0])), 2)
        elif self.task == "oap_safe_focus":
            oap = _find_el(sc, "oap_focus")
            assert oap is not None
            delta_deg = float(rng.choice([-6.0, -4.5, 4.5, 6.0])) if self.randomize else 5.0
            oap["angle_deg"] = round(pe.normalize_angle_deg(pe._f(oap.get("angle_deg"), 0.0) + delta_deg), 3)
        elif self.task == "treacy_zero_gdd":
            src = _find_el(sc, "src_cpa")
            assert src is not None
            extra_gdd = float(rng.uniform(20000.0, 50000.0)) if self.randomize else 35000.0
            src.setdefault("params", {})["initial_gdd_fs2"] = round(362000.0 + extra_gdd, 1)
        elif self.task == "pbs_isolation_max":
            qwp = _find_el(sc, "qwp_45")
            assert qwp is not None
            bad_ang = float(rng.choice([0.0, 10.0, 15.0, 80.0])) if self.randomize else 10.0
            qwp.setdefault("params", {})["fast_axis_deg"] = bad_ang
        elif self.task == "dm_strehl_recovery":
            lens = _find_el(sc, "lens_focus")
            assert lens is not None
            if self.randomize:
                lp = lens.setdefault("params", {})
                for _attempt in range(32):
                    vals = [
                        round(float(rng.uniform(-1.2, 1.2)), 3),
                        round(float(rng.uniform(-1.2, 1.2)), 3),
                        round(float(rng.uniform(-0.8, 0.8)), 3),
                        round(float(rng.uniform(-1.0, 1.0)), 3),
                        round(float(rng.uniform(-0.8, 0.8)), 3),
                    ]
                    if math.sqrt(sum(v * v for v in vals)) >= 0.75:
                        lp["defocus_rad"], lp["astig_rad"], lp["astig45_rad"], lp["coma_rad"], lp["spherical_rad"] = vals
                        break
                else:
                    lp["defocus_rad"] = 0.85
        elif self.task == "beam_walk_alignment":
            src = _find_el(sc, "src_ti_saph")
            assert src is not None
            if self.randomize:
                sgn_y = float(rng.choice([-1.0, 1.0]))
                sgn_a = float(rng.choice([-1.0, 1.0]))
                dy_mm = sgn_y * round(float(rng.uniform(1.8, 2.8)), 3)
                da_deg = sgn_a * round(float(rng.uniform(0.55, 1.15)), 3)
            else:
                dy_mm = 2.5
                da_deg = 1.1
            src["y"] = round(pe._f(src.get("y"), 150.0) + dy_mm, 3)
            src["angle_deg"] = round(pe.normalize_angle_deg(pe._f(src.get("angle_deg"), 0.0) + da_deg), 3)

        self._init_scene = copy.deepcopy(sc)
        self._init_ver = ce.verify_scene_physics(self._init_scene)
        self._scene = copy.deepcopy(sc)
        self._step_count = 0
        self._done = False
        self._reset_done = True

        solved, score, t_metrics, ver = self._evaluate_state(self._scene)
        self._prev_score = score
        obs = self._build_obs(ver, t_metrics, score)
        self._cached_obs = copy.deepcopy(obs)
        self._cached_metrics = copy.deepcopy(t_metrics)
        info = {
            "task": self.task,
            "seed": self._seed,
            "step": 0,
            "solved": solved,
            "score": round(score, 4),
            "task_metrics": t_metrics,
            "anti_cheat_violations": [],
            "action_log": [],
        }
        return obs, info

    def _audit_anti_cheat(
        self,
        cand_scene: Dict[str, Any],
        cand_ver: Dict[str, Any],
    ) -> List[str]:
        violations: List[str] = []
        try:
            pe.validate_scene_structure_and_finiteness(cand_scene)
        except ValueError as exc:
            violations.append(f"Anti-cheat: {exc}")
            return violations

        violations.extend(_audit_allowlist_diff(self._init_scene, cand_scene, _TASK_MUTABLE_ALLOWLIST[self.task]))
        violations.extend(ce._audit_llm_scene_invariants(self._init_scene, self._init_ver, cand_scene, cand_ver, attempt=1))
        return violations

    def _evaluate_state(
        self,
        scene: Dict[str, Any],
    ) -> Tuple[bool, float, Dict[str, Any], Dict[str, Any]]:
        ver = ce.verify_scene_physics(scene)
        tr = ver["trace"]
        hits = tr.get("hits") or []
        segs = tr.get("segments") or []
        summary = tr.get("summary") or {}
        phys_ok = bool(ver["passed"])

        if self.task == "beam_expander_12mm":
            cam_his = [
                i for i, h in enumerate(hits)
                if str(h.get("element_id") or "") == "cam_exit"
                and h.get("branch") == "main"
                and h.get("status") != "BLOCKED"
            ]
            valid_hi = None
            valid_chain: List[int] = []
            for hi in cam_his:
                chain_his, anc_ids, anc_ok = _hit_ancestry_chain(tr, hi)
                if anc_ok and _contains_ordered_subseq(anc_ids, ("src_ti_saph", "l1_input", "pinhole_sf", "l2_collim", "cam_exit")):
                    valid_hi = hi
                    valid_chain = chain_his
                    break
            if valid_hi is None:
                return False, 0.0, {
                    "target_dia_mm": self._target_dia_mm,
                    "measured_dia_mm": 0.0,
                    "abs_error_mm": 999.0,
                    "divergence_mrad": 999.0,
                    "collimated": False,
                    "confocal": False,
                    "lineage_valid": False,
                    "physics_passed": phys_ok,
                }, ver
            dh = hits[valid_hi]
            dia = float(dh["beam_dia_mm"])
            in_seg = next((s for s in segs if s.get("to_hit_idx") == valid_hi), None)
            div_mrad = 999.0
            rel_w_change = 1.0
            if in_seg is not None:
                seg_l = max(float(in_seg.get("length_mm", 0.0)), 1.0)
                w1 = float(in_seg.get("w1_mm", 0.0))
                w2 = float(in_seg.get("w2_mm", 0.0))
                div_mrad = 1000.0 * (abs(w2 - w1) / seg_l)
                rel_w_change = abs(w2 - w1) / max(w1, 1e-6)
                q2_re = float(in_seg.get("q2_re", 0.0))
                q2_im = float(in_seg.get("q2_im", 1.0))
                inv_r = abs(q2_re) / max(q2_re * q2_re + q2_im * q2_im, 1e-12)
                div_mrad = max(div_mrad, 1000.0 * w2 * inv_r)
            l1_el = _find_el(scene, "l1_input") or {}
            l2_el = _find_el(scene, "l2_collim") or {}
            f1 = pe._f(l1_el.get("focal_length_mm"), 0.0)
            f2 = pe._f(l2_el.get("focal_length_mm"), 0.0)
            sep_l1_l2 = math.hypot(pe._f(l2_el.get("x"), 0.0) - pe._f(l1_el.get("x"), 0.0), pe._f(l2_el.get("y"), 0.0) - pe._f(l1_el.get("y"), 0.0))
            confocal = (10.0 <= f1 <= 2000.0) and (10.0 <= f2 <= 2000.0) and (abs(sep_l1_l2 - (f1 + f2)) <= max(5.0, 0.03 * (f1 + f2)))
            collimated = (div_mrad <= 1.0) and (rel_w_change <= 0.015)
            no_clip = all(float(hits[i].get("ca_fill_pct_raw", hits[i].get("ca_fill_pct", 0.0))) <= 95.0 for i in valid_chain)
            err = abs(dia - self._target_dia_mm)
            score = max(0.0, 1.0 - err / max(self._target_dia_mm, 1.0)) * (1.0 if (collimated and confocal) else 0.4)
            solved = phys_ok and confocal and collimated and no_clip and (dia > 0.0) and (err <= 0.25)
            metrics = {
                "target_dia_mm": self._target_dia_mm,
                "measured_dia_mm": round(dia, 4),
                "abs_error_mm": round(err, 4),
                "divergence_mrad": round(div_mrad, 3),
                "collimated": bool(collimated),
                "confocal": bool(confocal),
                "lineage_valid": True,
                "physics_passed": phys_ok,
            }
            return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

        if self.task == "oap_safe_focus":
            src = _find_el(scene, "src_ultrafast")
            e0 = max(pe._f((src.get("params") or {}).get("energy_mj"), 100.0), 1e-12) if src else 100.0
            tgt_el = _find_el(scene, "target_focus") or {}
            tgt_his = [
                i for i, h in enumerate(hits)
                if str(h.get("element_id") or "") == "target_focus"
                and h.get("branch") == "main"
                and h.get("status") != "BLOCKED"
            ]
            valid_hi = None
            for hi in tgt_his:
                _, anc_ids, anc_ok = _hit_ancestry_chain(tr, hi)
                if anc_ok and _contains_ordered_subseq(anc_ids, ("src_ultrafast", "oap_focus", "target_focus")):
                    valid_hi = hi
                    break
            oap_hi = next(
                (i for i, h in enumerate(hits) if str(h.get("element_id") or "") == "oap_focus" and h.get("branch") == "main" and h.get("status") != "BLOCKED"),
                None,
            )
            hit_tgt = valid_hi is not None
            oaa_err = abs(2.0 * float(hits[oap_hi].get("inc_angle_deg", 0.0)) - 90.0) if oap_hi is not None else 90.0
            in_seg = next((s for s in segs if s.get("to_hit_idx") == valid_hi), None) if valid_hi is not None else None
            deliv_pct = 100.0 * (float(in_seg.get("energy_mj", 0.0)) / e0) if in_seg is not None else 0.0
            tgt_fill = float(hits[valid_hi].get("ca_fill_pct_raw", hits[valid_hi].get("ca_fill_pct", 999.0))) if valid_hi is not None else 999.0
            tgt_off = math.hypot(float(hits[valid_hi]["x"]) - pe._f(tgt_el.get("x"), 0.0), float(hits[valid_hi]["y"]) - pe._f(tgt_el.get("y"), 0.0)) if valid_hi is not None else 999.0
            min_w = float(summary.get("min_waist_um", 9999.0))
            score = (0.45 if hit_tgt else 0.0) + 0.35 * max(0.0, 1.0 - oaa_err / 15.0) + 0.20 * min(1.0, deliv_pct / 90.0)
            solved = phys_ok and hit_tgt and (oaa_err <= 1.5) and (deliv_pct >= 85.0) and (min_w <= 50.0) and (tgt_fill <= 95.0) and (tgt_off <= 2.0)
            metrics = {
                "target_hit": bool(hit_tgt),
                "oaa_error_deg": round(oaa_err, 3),
                "delivered_energy_pct": round(deliv_pct, 2),
                "target_ca_fill_pct": round(tgt_fill, 2) if hit_tgt else None,
                "min_waist_um": round(min_w, 3),
                "physics_passed": phys_ok,
            }
            return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

        if self.task == "treacy_zero_gdd":
            cam_el = _find_el(scene, "cam_comp") or {}
            lf_el = _find_el(scene, "l_comp_foc") or {}
            cam_his = [
                i for i, h in enumerate(hits)
                if str(h.get("element_id") or "") == "cam_comp"
                and h.get("branch") == "main"
                and h.get("status") != "BLOCKED"
            ]
            valid_hi = None
            valid_chain_t: List[int] = []
            for hi in cam_his:
                chain_his, anc_ids, anc_ok = _hit_ancestry_chain(tr, hi)
                if anc_ok and _contains_ordered_subseq(anc_ids, ("src_cpa", "win_fs", "g1_comp", "g2_comp", "l_comp_foc", "cam_comp")):
                    valid_hi = hi
                    valid_chain_t = chain_his
                    break
            if valid_hi is None:
                return False, 0.0, {"gdd_fs2": None, "output_pulse_fs": None, "lineage_valid": False, "physics_passed": phys_ok}, ver
            in_seg = next((s for s in segs if s.get("to_hit_idx") == valid_hi), None)
            if in_seg is None:
                return False, 0.0, {"gdd_fs2": None, "output_pulse_fs": None, "lineage_valid": False, "physics_passed": phys_ok}, ver
            gdd = float(in_seg.get("gdd_fs2", hits[valid_hi].get("gdd_fs2", 0.0)))
            tau = float(in_seg.get("pulse_fs", hits[valid_hi].get("pulse_fs", 9999.0)))
            cam_fill = float(hits[valid_hi].get("ca_fill_pct_raw", hits[valid_hi].get("ca_fill_pct", 999.0)))
            cam_off = math.hypot(float(hits[valid_hi]["x"]) - pe._f(cam_el.get("x"), 0.0), float(hits[valid_hi]["y"]) - pe._f(cam_el.get("y"), 0.0))
            stage_dist = math.hypot(pe._f(cam_el.get("x"), 0.0) - pe._f(lf_el.get("x"), 0.0), pe._f(cam_el.get("y"), 0.0) - pe._f(lf_el.get("y"), 0.0))
            f_focus = pe._f(lf_el.get("focal_length_mm"), 300.0)
            geom_ok = (cam_fill <= 95.0) and (cam_off <= 2.0) and (abs(stage_dist - f_focus) <= 15.0) and all(float(hits[i].get("ca_fill_pct_raw", hits[i].get("ca_fill_pct", 0.0))) <= 95.0 for i in valid_chain_t)
            score = max(0.0, 1.0 - abs(gdd) / 40000.0) * (1.0 if geom_ok else 0.4)
            solved = phys_ok and geom_ok and (abs(gdd) <= 50.0) and (tau <= 31.5)
            metrics = {
                "gdd_fs2": round(gdd, 2),
                "output_pulse_fs": round(tau, 3),
                "target_ca_fill_pct": round(cam_fill, 2),
                "target_offset_mm": round(cam_off, 3),
                "lineage_valid": True,
                "physics_passed": phys_ok,
            }
            return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

        if self.task == "pbs_isolation_max":
            src = _find_el(scene, "src_pol")
            e0 = max(pe._f((src.get("params") or {}).get("energy_mj"), 0.001), 1e-12) if src else 0.001
            cam_his = [
                i for i, h in enumerate(hits)
                if str(h.get("element_id") or "") == "cam_iso" and h.get("status") != "BLOCKED"
            ]
            dp_his: List[int] = []
            for hi in cam_his:
                _, anc_ids, anc_ok = _hit_ancestry_chain(tr, hi)
                if anc_ok and _contains_ordered_subseq(anc_ids, ("src_pol", "pbs_iso", "qwp_45", "m_retro", "qwp_45", "pbs_iso", "cam_iso")):
                    dp_his.append(hi)
            if not dp_his:
                return False, 0.0, {
                    "pickoff_throughput_pct": 0.0,
                    "return_isolation_db": 0.0,
                    "double_pass_valid": False,
                    "physics_passed": phys_ok,
                }, ver
            pick_e = sum(float(s.get("energy_mj", 0.0)) for s in segs if s.get("to_hit_idx") in dp_his)
            pick_pct = 100.0 * (pick_e / e0)
            ret_e = sum(float(s.get("energy_mj", 0.0)) for s in segs if s.get("to_id") == "src_pol")
            ret_frac = (ret_e / e0) if ret_e > 0.0 else 1e-9
            iso_db = -10.0 * math.log10(max(ret_frac, 1e-9))
            score = 0.5 * min(1.0, pick_pct / 95.0) + 0.5 * min(1.0, iso_db / 30.0)
            solved = phys_ok and (90.0 <= pick_pct <= 100.01) and (iso_db >= 25.0)
            metrics = {
                "pickoff_throughput_pct": round(pick_pct, 2),
                "return_isolation_db": round(iso_db, 2),
                "double_pass_valid": True,
                "physics_passed": phys_ok,
            }
            return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

        if self.task == "beam_walk_alignment":
            l1_el = _find_el(scene, "l1_input") or {}
            ph_el = _find_el(scene, "pinhole_sf") or {}
            c_l1 = np.array([pe._f(l1_el.get("x"), 0.0), pe._f(l1_el.get("y"), 0.0)], dtype=np.float64)
            c_ph = np.array([pe._f(ph_el.get("x"), 0.0), pe._f(ph_el.get("y"), 0.0)], dtype=np.float64)
            v_tgt = c_ph - c_l1
            u_tgt = v_tgt / max(float(np.linalg.norm(v_tgt)), 1e-9)

            l1_hi = None
            for i, h in enumerate(hits):
                if str(h.get("element_id") or "") == "l1_input" and h.get("branch") == "main" and h.get("status") != "BLOCKED":
                    _, anc_ids, anc_ok = _hit_ancestry_chain(tr, i)
                    if anc_ok and _contains_ordered_subseq(anc_ids, ("src_ti_saph", "m1_fold", "m2_fold", "l1_input")):
                        l1_hi = i
                        break

            ph_hi = None
            for i, h in enumerate(hits):
                if str(h.get("element_id") or "") == "pinhole_sf" and h.get("branch") == "main" and h.get("status") != "BLOCKED":
                    _, anc_ids, anc_ok = _hit_ancestry_chain(tr, i)
                    if anc_ok and _contains_ordered_subseq(anc_ids, ("src_ti_saph", "m1_fold", "m2_fold", "l1_input", "pinhole_sf")):
                        ph_hi = i
                        break

            cam_hi = None
            valid_chain_bw: List[int] = []
            for i, h in enumerate(hits):
                if str(h.get("element_id") or "") == "cam_exit" and h.get("branch") == "main" and h.get("status") != "BLOCKED":
                    chain_his, anc_ids, anc_ok = _hit_ancestry_chain(tr, i)
                    if anc_ok and _contains_ordered_subseq(anc_ids, ("src_ti_saph", "m1_fold", "m2_fold", "l1_input", "pinhole_sf", "l2_collim", "cam_exit")):
                        cam_hi = i
                        valid_chain_bw = chain_his
                        break

            near_off = float(math.hypot(float(hits[l1_hi]["x"]) - float(c_l1[0]), float(hits[l1_hi]["y"]) - float(c_l1[1]))) if l1_hi is not None else 999.0
            far_off = float(math.hypot(float(hits[ph_hi]["x"]) - float(c_ph[0]), float(hits[ph_hi]["y"]) - float(c_ph[1]))) if ph_hi is not None else 999.0
            in_l1_seg = next((s for s in segs if s.get("to_hit_idx") == l1_hi), None) if l1_hi is not None else None
            if in_l1_seg is not None:
                u_in_l1 = pe.deg2vec(float(in_l1_seg["dir_deg"]))
                pt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(u_in_l1, u_tgt), -1.0, 1.0))))
            else:
                pt_err_deg = 90.0

            ph_ca = max(pe._f(ph_el.get("clear_aperture_mm"), 0.15), 0.005)
            ph_beam_r = 0.5 * float(hits[ph_hi].get("beam_dia_mm", 0.0)) if ph_hi is not None else 999.0
            ph_fits = (ph_hi is not None) and ((far_off + ph_beam_r) <= 0.5 * ph_ca) and (far_off <= 0.05)
            no_clip = (cam_hi is not None) and all(float(hits[i].get("ca_fill_pct_raw", hits[i].get("ca_fill_pct", 0.0))) <= 95.0 for i in valid_chain_bw)
            s_near = max(0.0, 1.0 - near_off / 15.0) if l1_hi is not None else 0.0
            s_far = max(0.0, 1.0 - far_off / 15.0) if ph_hi is not None else 0.0
            s_pt = max(0.0, 1.0 - pt_err_deg / 3.0) if in_l1_seg is not None else 0.0
            s_cam = 1.0 if (no_clip and ph_fits) else 0.0
            score = 0.30 * s_near + 0.30 * s_far + 0.20 * s_pt + 0.20 * s_cam
            solved = (
                phys_ok
                and (cam_hi is not None)
                and no_clip
                and ph_fits
                and (near_off <= 0.25)
                and (pt_err_deg <= 0.10)
            )
            metrics = {
                "near_offset_mm": round(near_off, 4) if l1_hi is not None else None,
                "far_offset_mm": round(far_off, 4) if ph_hi is not None else None,
                "pointing_err_deg": round(pt_err_deg, 5) if in_l1_seg is not None else None,
                "lineage_valid": bool(cam_hi is not None),
                "no_clip": bool(no_clip),
                "physics_passed": phys_ok,
            }
            return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

        # Default: dm_strehl_recovery
        f_el = _find_el(scene, "lens_focus")
        cam_his = [
            i for i, h in enumerate(hits)
            if str(h.get("element_id") or "") == "cam_focal"
            and h.get("branch") == "main"
            and h.get("status") != "BLOCKED"
        ]
        lens_hi = None
        for chi in cam_his:
            chain_his, anc_ids, anc_ok = _hit_ancestry_chain(tr, chi)
            if anc_ok and _contains_ordered_subseq(anc_ids, ("src_diode", "dm_main", "lens_focus", "cam_focal")):
                for hi in reversed(chain_his):
                    if str(hits[hi].get("element_id") or "") == "lens_focus":
                        lens_hi = hi
                        break
                if lens_hi is not None:
                    break
        if f_el is None or lens_hi is None:
            return False, 0.0, {"strehl": 0.0, "wfe_rms_waves": 99.0, "lineage_valid": False, "physics_passed": phys_ok}, ver
        f_hit = hits[lens_hi]
        psf = pe.render_focal_psf_preview(f_hit, f_el)
        strehl = float(psf["metrics"]["strehl"])
        wfe_w = float(psf["metrics"]["wfe_rms_waves"])
        p_ratio = float(psf["metrics"]["pupil_energy_ratio"])
        wfe_factor = max(0.0, 1.0 - max(0.0, wfe_w - 0.05) / 0.5)
        score = strehl * wfe_factor
        solved = phys_ok and (strehl >= 0.98) and (wfe_w <= 0.05) and (abs(p_ratio - 1.0) <= 1e-4)
        metrics = {
            "strehl": round(strehl, 4),
            "wfe_rms_waves": round(wfe_w, 4),
            "wfe_rms_nm": psf["metrics"]["wfe_rms_nm"],
            "pupil_energy_ratio": p_ratio,
            "lineage_valid": True,
            "physics_passed": phys_ok,
        }
        return solved, float(np.clip(score, 0.0, 1.0)), metrics, ver

    def _build_obs(
        self,
        ver: Dict[str, Any],
        task_metrics: Dict[str, Any],
        score: float,
        scene_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "task": self.task,
            "step": self._step_count,
            "max_steps": self.max_steps,
            "goal_description": self._current_goal_description(),
            "scene": copy.deepcopy(scene_override if scene_override is not None else self._scene),
            "summary": copy.deepcopy(ver["trace"]["summary"]),
            "verification": {k: v for k, v in ver.items() if k != "trace"},
            "task_metrics": copy.deepcopy(task_metrics),
            "score": round(score, 4),
        }

    def _reject_step(
        self,
        reasons: List[str],
        action_log: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Transactionally restore cached observation, consume step budget, and return exact -1.0."""
        truncated = self._step_count >= self.max_steps
        self._done = truncated
        obs = copy.deepcopy(self._cached_obs)
        obs["step"] = self._step_count
        return obs, -1.0, False, truncated, {
            "task": self.task,
            "step": self._step_count,
            "solved": False,
            "score": round(self._prev_score, 4),
            "reward_breakdown": {
                "delta_score": 0.0,
                "step_cost": 0.0,
                "safety_penalty": 0.0,
                "anti_cheat_penalty": -1.0,
                "solved_bonus": 0.0,
                "clipped": False,
            },
            "task_metrics": copy.deepcopy(self._cached_metrics),
            "anti_cheat_violations": reasons,
            "action_log": action_log or [],
        }

    def step(
        self,
        action: Union[str, Dict[str, Any], List[Dict[str, Any]]],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        if not self._reset_done:
            raise RuntimeError("Call reset() before calling step().")
        if self._done:
            raise RuntimeError("Episode has already terminated or truncated; call reset() to start a new episode.")

        self._step_count += 1

        # Entire parsing, validation, simulation, audit, and observation pipeline sits inside
        # one transactional exception boundary so no malformed input can escape or bypass max_steps.
        try:
            actions: List[Dict[str, Any]] = []
            parse_note = ""

            if isinstance(action, str):
                if len(action) > 4096:
                    return self._reject_step(["Anti-cheat: natural-language command exceeds 4096 characters."])
                actions, parse_note = ce.parse_offline_command(action, self._scene)
            elif isinstance(action, dict):
                actions = [action]
            elif isinstance(action, list) and all(isinstance(a, dict) for a in action):
                actions = list(action)
            else:
                return self._reject_step(["Invalid action type (expected str, dict, or list of dicts)."])

            if actions:
                pre_errs = _validate_actions_strict(actions)
                if pre_errs:
                    return self._reject_step(pre_errs)

            cand_scene, act_log = (
                ce.apply_actions(self._scene, actions)
                if actions
                else (copy.deepcopy(self._scene), [parse_note] if parse_note else [])
            )
            cand_ver = ce.verify_scene_physics(cand_scene)
            anti_cheat = self._audit_anti_cheat(cand_scene, cand_ver)
            if anti_cheat:
                return self._reject_step(anti_cheat, action_log=act_log)

            solved, score, t_metrics, ver = self._evaluate_state(cand_scene)
            cand_obs = self._build_obs(ver, t_metrics, score, scene_override=cand_scene)
            fin_errs = _check_obj_json_finite(cand_obs, "obs")
            if fin_errs:
                return self._reject_step(fin_errs, action_log=act_log)
        except Exception as exc:
            return self._reject_step([f"Invalid action execution: {type(exc).__name__}: {exc}"])

        # Commit verified candidate state
        self._scene = cand_scene
        delta = round(score - self._prev_score, 5)
        self._prev_score = score
        self._cached_obs = copy.deepcopy(cand_obs)
        self._cached_metrics = copy.deepcopy(t_metrics)

        step_cost = -0.02
        if solved:
            # Path-independent potential-based shaping: total reward = (s_T - s_0) + 1.0 - 0.02*steps,
            # so solving immediately strictly dominates delaying completion.
            solved_bonus = 1.0
            safety_pen = 0.0
            reward = round(delta + step_cost + solved_bonus, 5)
            terminated = True
            truncated = False
            breakdown = {
                "delta_score": delta,
                "step_cost": step_cost,
                "safety_penalty": safety_pen,
                "anti_cheat_penalty": 0.0,
                "solved_bonus": solved_bonus,
                "clipped": False,
            }
        else:
            safety_pen = -0.2 if (int(ver.get("blocked_count", 0)) > 0 or int(ver.get("optical_danger_count", 0)) > 0) else 0.0
            reward = round(delta + step_cost + safety_pen, 5)
            terminated = False
            truncated = self._step_count >= self.max_steps
            breakdown = {
                "delta_score": delta,
                "step_cost": step_cost,
                "safety_penalty": safety_pen,
                "anti_cheat_penalty": 0.0,
                "solved_bonus": 0.0,
                "clipped": False,
            }

        self._done = terminated or truncated
        info = {
            "task": self.task,
            "step": self._step_count,
            "solved": solved,
            "score": round(score, 4),
            "reward_breakdown": breakdown,
            "task_metrics": t_metrics,
            "anti_cheat_violations": [],
            "action_log": act_log,
        }
        return cand_obs, reward, terminated, truncated, info


def oracle_policy(obs: Dict[str, Any], info: Dict[str, Any]) -> Union[str, List[Dict[str, Any]]]:
    """Deterministic physics-grounded reference policy verifying all 6 benchmark tasks are solvable."""
    task = obs.get("task", "")
    tm = obs.get("task_metrics") or {}
    if task == "beam_expander_12mm":
        tgt = float(tm.get("target_dia_mm", 12.0))
        return [{"op": "optimize_layout", "goal": "target_beam_diameter", "target_dia_mm": tgt, "snap_efl": False}]
    if task == "oap_safe_focus":
        return [{"op": "auto_aim", "mirror": "oap_focus", "aim_at": "target_focus"}]
    if task == "treacy_zero_gdd":
        return [{"op": "optimize_layout", "goal": "compress_gdd"}]
    if task == "pbs_isolation_max":
        return [{"op": "update_element", "target": "qwp_45", "params": {"fast_axis_deg": 45.0}}]
    if task == "dm_strehl_recovery":
        return [{"op": "optimize_layout", "goal": "dm_strehl"}]
    if task == "beam_walk_alignment":
        return [{"op": "optimize_layout", "goal": "beam_walk"}]
    return []


def evaluate_policy(
    policy_fn: Callable[[Dict[str, Any], Dict[str, Any]], Union[str, Dict[str, Any], List[Dict[str, Any]]]],
    tasks: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    max_steps: int = 8,
    randomize: bool = False,
) -> Dict[str, Any]:
    """Evaluate any agent or RL policy across OptiBench-Gym tasks and seeds."""
    task_list = list(tasks) if tasks is not None else list(TASK_CATALOG.keys())
    seed_list: List[int] = []
    for sd in seeds:
        if not _is_strict_int(sd) or int(sd) < 0:
            raise ValueError(f"All seeds must be non-negative integers (got {sd!r}).")
        seed_list.append(int(sd))

    results: List[Dict[str, Any]] = []
    solved_cnt = 0
    total_episodes = 0

    for tname in task_list:
        for sd in seed_list:
            total_episodes += 1
            env = OptiBenchEnv(tname, max_steps=max_steps, randomize=randomize)
            obs, info = env.reset(seed=sd)
            total_reward = 0.0
            terminated = False
            truncated = False
            cheat_events = 0
            while not (terminated or truncated):
                act = policy_fn(obs, info)
                obs, r, terminated, truncated, info = env.step(act)
                total_reward += float(r)
                if info.get("anti_cheat_violations"):
                    cheat_events += 1
            if info.get("solved"):
                solved_cnt += 1
            results.append({
                "task": tname,
                "seed": sd,
                "solved": bool(info.get("solved")),
                "steps": int(info.get("step", 0)),
                "total_reward": round(total_reward, 4),
                "final_score": float(info.get("score", 0.0)),
                "cheat_events": cheat_events,
                "final_metrics": info.get("task_metrics"),
            })

    return {
        "total_episodes": total_episodes,
        "solved_episodes": solved_cnt,
        "pass_rate_pct": round(100.0 * solved_cnt / max(total_episodes, 1), 2),
        "episodes": results,
    }


if __name__ == "__main__":
    report = evaluate_policy(oracle_policy, seeds=(0, 1), randomize=True)
    print(json.dumps(report, indent=2))
