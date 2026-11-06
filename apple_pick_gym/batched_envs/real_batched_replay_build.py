"""Shared real-replay env build helpers for vic_pose datasets."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from apple_pick_gym.batched_envs import ApplePickBatchedSysIdEnv
from apple_pick_gym.batched_envs.support_joint_penalties import (
    apply_per_env_support_joint_penalties,
    apply_per_env_support_roll_penalties,
)
from apple_pick_sim.coupled_fruiting.batched_heterogeneous_config import (
    BatchedHeterogeneousCoupledSimConfig,
    ObsConfig,
)
from apple_pick_sim.fruiting_system.joint_kd_scaling import support_dowel_length_m
from apple_pick_sim.fruiting_system.params import (
    GripperProxyConfig,
    parse_sim_build,
)
from apple_pick_sim.coupled_fruiting.batched_heterogeneous_build import (
    apply_post_grasp_vbd_settle,
)
from apple_pick_sim.robot.fr3_robot.controllers.ee_impedance import ImpedanceGains
from apple_pick_sim.system_id.batched_digital_twin_init import (
    apply_logged_post_grasp_se3_to_cable,
    gripper_proxy_for_real_batched_replay,
    translate_apple_to_logged_grasp,
    translate_fruiting_worlds,
)
from apple_pick_sim.system_id.real_to_batched_sysid import GRASP_TRANSPORT_TRANSLATE_ONLY

# Canonical real-replay VBD settle defaults (pre-grasp free settle / post-grasp welded).
DEFAULT_PRE_GRASP_SETTLE_SUBSTEPS = 5000
DEFAULT_POST_GRASP_SETTLE_SUBSTEPS = 2000
# CMA vic_pose replay uses longer pre-grasp settle than standalone real replay.
CMA_PRE_GRASP_SETTLE_SUBSTEPS = 6000
CMA_POST_GRASP_SETTLE_SUBSTEPS = DEFAULT_POST_GRASP_SETTLE_SUBSTEPS
_SETTLE_SUBSTEPS = DEFAULT_PRE_GRASP_SETTLE_SUBSTEPS
_SETTLE_QUIET_EVERY: int | None = 100
_SETTLE_GRAVITY_RAMP = False
_POST_GRASP_SETTLE_SUBSTEPS = DEFAULT_POST_GRASP_SETTLE_SUBSTEPS
_DEFAULT_CONTROLLER_MODE = "vic_pose"
# Match apple_pullto_static OSC: sep_ori rotation map + null-space Kd=15.
_REAL_OSC_KP_NULL = 10.0
_REAL_OSC_KD_NULL = 15.0
_REAL_OSC_SEP_ORI = True


def dataset_declares_vic_pose(
    collection: Mapping[str, Any],
    episode_meta: Mapping[str, Any] | None = None,
) -> bool:
    """True when collection or episode metadata carries 19D vic_pose actions."""
    if collection.get("action_layout") == "vic_pose_v1":
        return True
    if episode_meta is not None and episode_meta.get("action_layout") == "vic_pose_v1":
        return True
    if int(collection.get("action_dim") or 0) == 19:
        return True
    if episode_meta is not None and int(episode_meta.get("action_dim") or 0) == 19:
        return True
    return False


def fruiting_base_pos_from_episode_metadata(
    meta: Mapping[str, Any],
) -> tuple[float, float, float]:
    """T-junction base from converted episode metadata (native rebuild)."""
    raw = meta.get("fruiting_base_pos")
    if raw is None:
        raise ValueError("episode metadata missing fruiting_base_pos")
    arr = np.asarray(raw, dtype=np.float64).reshape(3)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def bootstrap_joint_q_from_episode_metadata(
    meta: Mapping[str, Any],
) -> tuple[float, ...]:
    """Recorded grasp arm joints for open-loop FR3 placement (skip IK)."""
    raw = meta.get("initial_robot_joint_q")
    if raw is None:
        raise ValueError("episode metadata missing initial_robot_joint_q")
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 1:
        raise ValueError("initial_robot_joint_q must be non-empty")
    return tuple(float(x) for x in arr.tolist())


def control_hz_from_episode_metadata(
    meta: Mapping[str, Any],
    *,
    collection: Mapping[str, Any] | None = None,
) -> float:
    """Recorded control rate [Hz] from episode meta, else collection."""
    raw = meta.get("control_hz")
    if raw is None and collection is not None:
        raw = collection.get("control_hz")
    if raw is None:
        raise ValueError("episode metadata missing control_hz")
    hz = float(raw)
    if hz <= 0.0:
        raise ValueError(f"control_hz must be positive, got {hz}")
    return hz


def check_action_semantics(
    *,
    controller_mode: str,
    collection: Mapping[str, Any],
    episode_meta: Mapping[str, Any],
    allow_wrench_as_twist: bool,
) -> None:
    """Raise ``SystemExit`` when ``action`` semantics do not match ``controller_mode``."""
    pose_packed = dataset_declares_vic_pose(collection, episode_meta)
    if controller_mode == "vic" and allow_wrench_as_twist and pose_packed:
        raise SystemExit(
            "--allow-wrench-as-twist only applies to legacy 6D wrench-as-twist exports; "
            "this dataset already carries 19D vic_pose actions "
            "(action_layout=vic_pose_v1). Use --controller-mode vic_pose instead."
        )

    wrench_marked = (
        episode_meta.get("action_compatible_with_vic_twist") is False
        or collection.get("action_compatible_with_vic_twist") is False
    )
    if controller_mode == "vic" and wrench_marked and not allow_wrench_as_twist:
        raise SystemExit(
            "dataset action is a real pose-control wrench, not an EE twist for "
            "mode=vic. Refuse incorrect physics. Use --controller-mode vic_pose "
            "for 19D pose actions, or pass --allow-wrench-as-twist for format/GL "
            "smoke only."
        )


def _sim_build_knobs(ranges: dict) -> tuple[
    ImpedanceGains | None,
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    float | None,
]:
    """Fixture ``sim_build`` joint/VIC knobs (same contract as MMD-grid collect)."""
    sb = parse_sim_build(ranges)
    if sb is None:
        return None, {}, {}, {}, {}, None
    return (
        ImpedanceGains(
            linear_k=sb.vic_gains.linear_k,
            linear_d=sb.vic_gains.linear_d,
            angular_k=sb.vic_gains.angular_k,
            angular_d=sb.vic_gains.angular_d,
        ),
        dict(sb.joint_angular_kd_overrides),
        dict(sb.joint_linear_kd_overrides),
        dict(sb.joint_angular_kp_overrides),
        dict(sb.joint_linear_kp_overrides),
        sb.joint_damping_ratio,
    )


def real_replay_sim_config(
    *,
    num_envs: int,
    topology_seed: int,
    fruiting_base_pos: tuple[float, float, float],
    ranges: dict,
    settle_substeps: int = _SETTLE_SUBSTEPS,
    settle_quiet_every: int | None = _SETTLE_QUIET_EVERY,
    settle_gravity_ramp: bool = _SETTLE_GRAVITY_RAMP,
    post_grasp_settle_substeps: int = _POST_GRASP_SETTLE_SUBSTEPS,
    bootstrap_joint_q: tuple[float, ...] | None = None,
    controller_mode: str = _DEFAULT_CONTROLLER_MODE,
    control_hz: float | None = None,
    reuse_replicated_mujoco: bool = False,
    enable_self_collisions: bool = False,
    dynamic_apple: bool = True,
) -> BatchedHeterogeneousCoupledSimConfig:
    """Gym FR3+VIC config with fixture sim_build; episode fruiting_base_pos.

    ``dynamic_apple`` defaults to True: the apple stays VBD-dynamic under fix-to-apple
    and TCP harvest uses the proxy↔apple weld reaction (``tcp_harvest_source="weld"``).
    Pass ``False`` for prescribed apple + stem harvest.
    """
    gym_cfg = BatchedHeterogeneousCoupledSimConfig.gym_defaults(num_envs=num_envs)
    harvest_source = "weld" if dynamic_apple else "stem"
    (
        vic_gains,
        joint_angular_kd,
        joint_linear_kd,
        joint_angular_kp,
        joint_linear_kp,
        joint_damping_ratio,
    ) = _sim_build_knobs(ranges)
    controller = dataclasses.replace(
        gym_cfg.controller,
        mode=controller_mode,
        action_dim={"vic_pose": 19, "tcp_pose": 7}.get(
            controller_mode, gym_cfg.controller.action_dim
        ),
        linear_speed=1.0,
        angular_speed=1.0,
    )
    if controller_mode == "vic_pose":
        controller = dataclasses.replace(
            controller,
            kp_null=_REAL_OSC_KP_NULL,
            kd_null=_REAL_OSC_KD_NULL,
            sep_ori=_REAL_OSC_SEP_ORI,
        )
    if vic_gains is not None:
        controller = dataclasses.replace(controller, vic_gains=vic_gains)
    runtime = gym_cfg.runtime
    if control_hz is not None:
        runtime = dataclasses.replace(runtime, control_hz=float(control_hz))
    return dataclasses.replace(
        gym_cfg,
        runtime=runtime,
        robot=dataclasses.replace(
            gym_cfg.robot,
            kind="fr3",
            step_mode="coupled",
            fix_to_apple=True,
            skip_ik_bootstrap=True,
            defer_template_robot_bootstrap=True,
            force_batched_layout=True,
            robot_base_pos=(0.0, 0.0, 0.0),
            per_env_ik=False,
            bootstrap_joint_q=bootstrap_joint_q,
            reuse_replicated_mujoco=bool(reuse_replicated_mujoco),
            gripper=dataclasses.replace(
                gym_cfg.robot.gripper,
                dynamic_apple=bool(dynamic_apple),
            ),
        ),
        scene=dataclasses.replace(
            gym_cfg.scene,
            settle_substeps=int(settle_substeps),
            settle_quiet_every=settle_quiet_every,
            settle_gravity_ramp=bool(settle_gravity_ramp),
            post_grasp_settle_substeps=int(post_grasp_settle_substeps),
            fruiting_base_pos=fruiting_base_pos,
            enable_self_collisions=bool(enable_self_collisions),
        ),
        controller=controller,
        fruiting_system=dataclasses.replace(
            gym_cfg.fruiting_system,
            joint_angular_kd_overrides=joint_angular_kd,
            joint_linear_kd_overrides=joint_linear_kd,
            joint_angular_kp_overrides=joint_angular_kp,
            joint_linear_kp_overrides=joint_linear_kp,
            joint_damping_ratio=joint_damping_ratio,
            tcp_harvest_source=harvest_source,
        ),
        domain_randomization=dataclasses.replace(
            gym_cfg.domain_randomization,
            topology_seed=int(topology_seed),
        ),
        obs=ObsConfig(allocate_buffers=True),
    )


def anchor_settled_junction_to_rest(
    env: ApplePickBatchedSysIdEnv,
    per_env_meta: Sequence[Mapping[str, Any]],
    *,
    z_only: bool = False,
    lift_m: float = 0.0,
) -> np.ndarray:
    """Translate each free-settled plant so its T junction sits at the logged rest one.

    The build base is a camera estimate and the candidate's gravity sag is not known
    ahead of time, so after the pre-grasp settle each world's plant is shifted by
    ``rest_junction_pos - settled primary_spur junction`` (the during-run frame-0
    junction). Rigid translation keeps the settle exact under uniform gravity.
    ``z_only`` keeps the built x/y and shifts height only; ``lift_m`` raises the target
    above the logged (loaded) junction, so the later grasp pulls the plant down onto it.
    Returns the ``(num_envs, 3)`` shifts.
    """
    scene = env._sim.scene
    layout = scene.layout
    n_envs = int(layout.num_envs)
    if len(per_env_meta) != n_envs:
        raise ValueError(f"per_env_meta length {len(per_env_meta)} != num_envs {n_envs}")
    names = list(env.junction_names)
    j = names.index("primary_spur")
    obs = env._sim.gather_obs()
    settled = obs["woody_parent_pos"].numpy().reshape(n_envs, len(names), 3)[:, j, :]
    targets = np.empty((n_envs, 3), dtype=np.float64)
    for w, meta in enumerate(per_env_meta):
        raw = meta.get("rest_junction_pos")
        if raw is None:
            raise ValueError(
                "episode metadata missing rest_junction_pos; reconvert the real dataset"
            )
        targets[w] = np.asarray(raw, dtype=np.float64).reshape(3) + np.asarray(
            layout.world_origin(w), dtype=np.float64
        )
    targets[:, 2] += float(lift_m)
    shifts = targets - settled.astype(np.float64)
    if z_only:
        shifts[:, 0:2] = 0.0
    translate_fruiting_worlds(scene.cable, shifts)
    return shifts


TAUT_LIFT_MODES: tuple[str, ...] = ("weight", "force")
# Build-level lift modes: ``force_direction`` is ``force`` solved per world (one lift per
# direction, not the candidate median) and allowed to lower the plant as well as raise it.
TAUT_LIFT_BUILD_MODES: tuple[str, ...] = (*TAUT_LIFT_MODES, "force_direction")
_TAUT_MAX_LIFT_M = 0.025
# Probe slopes under this (N/m) are within read noise (~0.2 N over the 3 mm probe) of a
# dead probe; two secant refinements close a convex Fz(lift) to ~0.1 N.
_TAUT_MIN_SLOPE_N_PER_M = 100.0
_TAUT_LIFT_REFINE_STEPS = 2
_GRAVITY_MPS2 = 9.81


def close_taut_lift(
    *,
    mode: str,
    read_fz: Callable[[], np.ndarray],
    translate: Callable[[np.ndarray], None],
    settle: Callable[[], None],
    group_keys: Sequence[Any],
    apple_mass_kg: np.ndarray,
    real_static_fz: np.ndarray | None = None,
    probe_m: float = 0.003,
    max_lift_m: float = 0.025,
    min_lift_m: float = 0.0,
    per_world: bool = False,
    refine_steps: int = _TAUT_LIFT_REFINE_STEPS,
    min_slope_n_per_m: float = _TAUT_MIN_SLOPE_N_PER_M,
) -> dict[str, Any]:
    """Raise each settled, grasped plant so it carries the right static load.

    The logged T junction is the loaded height; the build anchors the plant there, so
    the gripper ends up holding the apple. Lifting the plant (not the apple) by ``L``
    adds about ``k * L`` of static wrist Fz, with ``k`` the candidate's own stiffness.
    ``mode`` sets the target Fz: ``"weight"`` -> ``Fz0 + m_apple * g`` (the plant
    carries the apple's weight), ``"force"`` -> ``real_static_fz``. One probe lift
    measures ``k`` per world; a slope under ``min_slope_n_per_m`` is unusable (within
    read noise of a dead probe). ``group_keys`` names each world's candidate: shared
    mode gives the candidate the median of its worlds' lifts; ``per_world`` keeps each
    world's own lift and gives a bad-slope world the candidate median instead (lift 0
    when no world of the candidate has a usable slope). Then up to ``refine_steps``
    secant corrections (one settle each) walk the lift onto the target, since Fz(L)
    stiffens as the plant goes taut; they stop once no lift moves by 0.1 mm. Lifts are
    clamped to ``[min_lift_m, max_lift_m]`` (a negative ``min_lift_m`` lets the plant be
    lowered). ``clamped`` flags worlds that fell back or hit a bound.
    """
    if mode not in TAUT_LIFT_MODES:
        raise ValueError(f"mode must be one of {TAUT_LIFT_MODES}, got {mode!r}")
    if mode == "force" and real_static_fz is None:
        raise ValueError("force mode needs real_static_fz (episode static_ft_wrist_z)")
    lo, hi = float(min_lift_m), float(max_lift_m)
    f0 = np.asarray(read_fz(), dtype=np.float64).reshape(-1)
    n = f0.shape[0]
    if mode == "weight":
        target = f0 + np.asarray(apple_mass_kg, dtype=np.float64) * _GRAVITY_MPS2
    else:
        target = np.asarray(real_static_fz, dtype=np.float64).reshape(-1)
    keys = list(group_keys)
    groups = [[w for w, k in enumerate(keys) if k == key] for key in dict.fromkeys(keys)]

    def move_to(lift_now: np.ndarray, lift_new: np.ndarray) -> np.ndarray:
        shift = np.zeros((n, 3), dtype=np.float64)
        shift[:, 2] = lift_new - lift_now
        translate(shift)
        settle()
        return np.asarray(read_fz(), dtype=np.float64).reshape(-1)

    def pool(step: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-world (or candidate-median) step; ``solved`` False where no world of the
        candidate has a usable ``step``."""
        out = np.zeros(n, dtype=np.float64)
        solved = np.zeros(n, dtype=bool)
        for members in groups:
            ok = [w for w in members if good[w]]
            if not ok:
                continue
            median = float(np.median(step[ok]))
            for w in members:
                out[w] = step[w] if per_world and good[w] else median
                solved[w] = True
        return out, solved

    probe = np.full(n, float(probe_m))
    f1 = move_to(np.zeros(n), probe)
    slope = (f1 - f0) / float(probe_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_world_lift = (target - f0) / slope
    usable = np.isfinite(per_world_lift) & (slope >= float(min_slope_n_per_m))
    raw, solved = pool(per_world_lift, usable)
    own = usable if per_world else np.zeros(n, dtype=bool)
    fallback = [bool(not own[w]) if per_world else bool(not solved[w]) for w in range(n)]
    lift = np.where(solved, np.clip(raw, lo, hi), 0.0)
    out_of_range = (raw < lo) | (raw > hi)
    fz = move_to(probe, lift)
    prev_lift, prev_fz = probe, f1
    refine_slope = np.where(usable, slope, np.nan)
    for _ in range(max(int(refine_steps), 0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            secant = (fz - prev_fz) / (lift - prev_lift)
        trusted = (np.abs(lift - prev_lift) >= 1e-3) & np.isfinite(secant)
        trusted &= secant >= float(min_slope_n_per_m)
        refine_slope = np.where(trusted, secant, refine_slope)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = (target - fz) / refine_slope
        # A fallback world has no usable slope of its own: it takes the candidate step.
        delta, moved = pool(step, np.isfinite(step) & ~np.asarray(fallback, dtype=bool))
        new_lift = np.where(solved & moved, np.clip(lift + delta, lo, hi), lift)
        if float(np.max(np.abs(new_lift - lift))) < 1e-4:
            break
        prev_lift, prev_fz = lift, fz
        out_of_range = (lift + delta < lo) | (lift + delta > hi)
        fz = move_to(lift, new_lift)
        lift = new_lift
    clamped = [
        bool(fallback[w] or not solved[w] or out_of_range[w]) for w in range(n)
    ]
    return {
        "mode": mode,
        "lift_m": lift,
        "slope_n_per_m": slope,
        "per_world_lift_m": per_world_lift,
        "fz_before_n": f0,
        "fz_after_n": fz,
        "target_fz_n": target,
        "residual_n": fz - target,
        "fallback": fallback,
        "clamped": clamped,
    }


def _static_wrist_fz(env: ApplePickBatchedSysIdEnv) -> np.ndarray:
    """Per-world static wrist Fz (N) the first replay frame sees, from the post-settle
    seeded coupling cache (``tcp_force`` for a kinematic arm, as ``ft_wrist`` uses)."""
    obs = env._sim.gather_obs()
    key = "tcp_force" if getattr(env._sim.scene, "ft_from_proxy_forces", False) else (
        "tcp_coupling_force"
    )
    return np.asarray(obs[key].numpy(), dtype=np.float64).reshape(-1, 6)[:, 2]


def _run_taut_lift_closure(
    env: ApplePickBatchedSysIdEnv,
    metas: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    settle: Callable[[], None],
    support_kp: Sequence[float] | None,
    support_roll_kp: Sequence[float] | None,
    support_zeta: Sequence[float] | None,
) -> dict[str, Any]:
    """Wire :func:`close_taut_lift` to a built env: lift woody bodies only (apple and
    gripper proxy stay welded at the grasp); one candidate = equal support drives.
    ``force_direction`` gives every world (direction) its own lift and a +/- clamp; the
    candidate grouping then only supplies the bad-probe fallback."""
    if mode not in TAUT_LIFT_BUILD_MODES:
        raise ValueError(f"mode must be one of {TAUT_LIFT_BUILD_MODES}, got {mode!r}")
    per_direction = mode == "force_direction"
    scene = env._sim.scene
    layout = scene.layout
    exclude = tuple(int(i) for i in layout.apple_body_indices) + tuple(
        int(i) for i in layout.proxy_body_indices
    )
    n = len(metas)
    masses = np.array(
        [
            4.0 / 3.0 * math.pi * float(p.apple_radius) ** 3 * float(p.apple_density)
            for p in env._sim.per_env_params
        ],
        dtype=np.float64,
    )
    group_keys = [
        (
            None if support_kp is None else float(support_kp[w]),
            None if support_roll_kp is None else float(support_roll_kp[w]),
            None if support_zeta is None else float(support_zeta[w]),
        )
        if any(v is not None for v in (support_kp, support_roll_kp, support_zeta))
        else w
        for w in range(n)
    ]
    static = [m.get("static_ft_wrist_z") for m in metas]
    report = close_taut_lift(
        mode="force" if per_direction else mode,
        read_fz=lambda: _static_wrist_fz(env),
        translate=lambda shifts: translate_fruiting_worlds(
            scene.cable, shifts, exclude_bodies=exclude
        ),
        settle=settle,
        group_keys=group_keys,
        apple_mass_kg=masses,
        real_static_fz=None if any(v is None for v in static) else np.asarray(static, float),
        max_lift_m=_TAUT_MAX_LIFT_M,
        min_lift_m=-_TAUT_MAX_LIFT_M if per_direction else 0.0,
        per_world=per_direction,
    )
    print(
        f"taut lift closure ({mode}) lift mm / slope N/mm / Fz before->after (target) N: "
        + "  ".join(
            f"[{1e3 * l:.1f} {1e-3 * k:.3f} {a:+.2f}->{b:+.2f} ({t:+.2f})"
            f"{' clamp' if c else ''}]"
            for l, k, a, b, t, c in zip(
                report["lift_m"],
                report["slope_n_per_m"],
                report["fz_before_n"],
                report["fz_after_n"],
                report["target_fz_n"],
                report["clamped"],
                strict=True,
            )
        ),
        flush=True,
    )
    return report


def _report_junction_offset_from_logged(
    env: ApplePickBatchedSysIdEnv,
    per_env_meta: Sequence[Mapping[str, Any]],
) -> np.ndarray | None:
    """Print/return each world's post-settle T junction minus the logged during-run one."""
    names = list(env.junction_names)
    if "primary_spur" not in names or any(
        m.get("rest_junction_pos") is None for m in per_env_meta
    ):
        return None
    n_envs = len(per_env_meta)
    obs = env._sim.gather_obs()
    settled = obs["woody_parent_pos"].numpy().reshape(n_envs, len(names), 3)[
        :, names.index("primary_spur"), :
    ]
    logged = np.asarray([m["rest_junction_pos"] for m in per_env_meta], dtype=np.float64)
    delta = settled.astype(np.float64) - logged
    print(
        "taut-tcp post-settle T junction minus logged (mm): "
        + "  ".join(
            "[" + " ".join(f"{1e3 * v:+.1f}" for v in row) + "]" for row in delta
        ),
        flush=True,
    )
    return delta


def make_real_replay_build_env_fn(
    *,
    ranges_path: Path,
    ranges: dict,
    topology_seed: int,
    fruiting_base_pos: tuple[float, float, float],
    episode_meta: Mapping[str, Any],
    settle_substeps: int = _SETTLE_SUBSTEPS,
    settle_quiet_every: int | None = _SETTLE_QUIET_EVERY,
    settle_gravity_ramp: bool = _SETTLE_GRAVITY_RAMP,
    post_grasp_settle_substeps: int = _POST_GRASP_SETTLE_SUBSTEPS,
    bootstrap_joint_q: tuple[float, ...] | None = None,
    controller_mode: str = _DEFAULT_CONTROLLER_MODE,
    control_hz: float | None = None,
    reuse_replicated_mujoco: bool = False,
    enable_self_collisions: bool = False,
    dynamic_apple: bool = True,
    anchor_rest_junction: bool | None = None,
    anchor_taut_junction: bool = False,
    anchor_taut_z_only: bool = False,
    anchor_taut_lift_m: float = 0.0,
    anchor_taut_lift_mode: str | None = None,
) -> Callable[..., ApplePickBatchedSysIdEnv]:
    """``anchor_rest_junction`` (default: on for ``tcp_pose``) pins each settled plant's
    T junction to the logged frame-0 one; see :func:`anchor_settled_junction_to_rest`.

    ``anchor_taut_junction`` applies the same per-candidate anchor to taut-TCP
    (translate-only) datasets before the apple is moved to the grasp, replacing the
    fixed ``base_lift_m`` sag guess: each candidate's free-settled T lands on its
    logged one whatever its stiffness. The shifts are kept on
    ``build_env_fn.last_taut_junction_shift_m`` (the candidate's effective lift).
    ``anchor_taut_z_only`` restricts that anchor to height; ``anchor_taut_lift_m``
    raises its target above the logged junction. ``anchor_taut_lift_mode`` instead
    solves that lift per candidate after the grasp (:func:`close_taut_lift`); the report
    is kept on ``build_env_fn.last_taut_lift_closure``."""
    if anchor_rest_junction is None:
        anchor_rest_junction = controller_mode == "tcp_pose"

    def build_env_fn(
        *,
        num_envs: int,
        per_env_params: list[Any],
        max_episode_steps: int,
        gripper: GripperProxyConfig | None = None,
        per_env_grippers: list[GripperProxyConfig] | None = None,
        per_env_episode_meta: Sequence[Mapping[str, Any]] | None = None,
        support_kp_per_env: Sequence[float] | None = None,
        support_roll_kp_per_env: Sequence[float] | None = None,
        support_zeta_per_env: Sequence[float] | None = None,
    ) -> ApplePickBatchedSysIdEnv:
        if gripper is not None and per_env_grippers is not None:
            raise ValueError("scalar gripper and per_env_grippers cannot both be provided")
        if per_env_grippers is not None:
            grippers = list(per_env_grippers)
        elif gripper is not None:
            grippers = [gripper] * int(num_envs)
        else:
            real_g = gripper_proxy_for_real_batched_replay(dict(episode_meta))
            grippers = [real_g] * int(num_envs)
        if dynamic_apple:
            grippers = [
                dataclasses.replace(g, dynamic_apple=True, fix_to_apple=True)
                for g in grippers
            ]

        post_grasp_n = int(post_grasp_settle_substeps)
        sim_config = real_replay_sim_config(
            num_envs=num_envs,
            topology_seed=topology_seed,
            fruiting_base_pos=fruiting_base_pos,
            ranges=ranges,
            settle_substeps=settle_substeps,
            settle_quiet_every=settle_quiet_every,
            settle_gravity_ramp=settle_gravity_ramp,
            post_grasp_settle_substeps=0,
            bootstrap_joint_q=bootstrap_joint_q,
            controller_mode=controller_mode,
            control_hz=control_hz,
            reuse_replicated_mujoco=reuse_replicated_mujoco,
            enable_self_collisions=enable_self_collisions,
            dynamic_apple=dynamic_apple,
        )
        support_kp_tuple: tuple[float, ...] | None = None
        if support_kp_per_env is not None:
            support_kp_tuple = tuple(float(kp) for kp in support_kp_per_env)
            if len(support_kp_tuple) != int(num_envs):
                raise ValueError(
                    f"support_kp_per_env length ({len(support_kp_tuple)}) must match "
                    f"num_envs ({num_envs})"
                )
            sim_config = dataclasses.replace(
                sim_config,
                fruiting_system=dataclasses.replace(
                    sim_config.fruiting_system,
                    support_kp_per_env=support_kp_tuple,
                ),
            )
        support_roll_kp_tuple: tuple[float, ...] | None = None
        if support_roll_kp_per_env is not None:
            support_roll_kp_tuple = tuple(float(kp) for kp in support_roll_kp_per_env)
            if len(support_roll_kp_tuple) != int(num_envs):
                raise ValueError(
                    f"support_roll_kp_per_env length ({len(support_roll_kp_tuple)}) "
                    f"must match num_envs ({num_envs})"
                )
            sim_config = dataclasses.replace(
                sim_config,
                fruiting_system=dataclasses.replace(
                    sim_config.fruiting_system,
                    support_roll_kp_per_env=support_roll_kp_tuple,
                ),
            )
        support_zeta_tuple: tuple[float, ...] | None = None
        if support_zeta_per_env is not None:
            support_zeta_tuple = tuple(float(z) for z in support_zeta_per_env)
            if len(support_zeta_tuple) != int(num_envs):
                raise ValueError(
                    f"support_zeta_per_env length ({len(support_zeta_tuple)}) "
                    f"must match num_envs ({num_envs})"
                )
            for idx, z in enumerate(support_zeta_tuple):
                if not math.isfinite(z) or z < 0.0:
                    raise ValueError(
                        f"support_zeta_per_env[{idx}] must be finite and >= 0, got {z!r}"
                    )
            sim_config = dataclasses.replace(
                sim_config,
                fruiting_system=dataclasses.replace(
                    sim_config.fruiting_system,
                    support_zeta_per_env=support_zeta_tuple,
                ),
            )
        robot_updates: dict[str, Any] = {"gripper": grippers[0]}
        if per_env_episode_meta is not None:
            robot_updates["per_world_bootstrap_joint_q"] = tuple(
                bootstrap_joint_q_from_episode_metadata(env_meta)
                for env_meta in per_env_episode_meta
            )
        sim_config = dataclasses.replace(
            sim_config,
            robot=dataclasses.replace(sim_config.robot, **robot_updates),
        )
        env = ApplePickBatchedSysIdEnv(
            num_envs=num_envs,
            max_episode_steps=max_episode_steps,
            ranges_path=ranges_path,
            topology_seed=topology_seed,
            use_settle_cache=False,
            sim_config=sim_config,
            per_env_params=per_env_params,
            per_env_grippers=grippers,
            control_hz=None if control_hz is None else float(control_hz),
        )
        scene = env._sim.scene
        layout = getattr(scene, "layout", None)
        cable = getattr(scene, "cable", None)
        metas = (
            list(per_env_episode_meta)
            if per_env_episode_meta is not None
            else [episode_meta] * int(num_envs)
        )
        translate_only = all(
            m.get("grasp_transport") == GRASP_TRANSPORT_TRANSLATE_ONLY for m in metas
        )
        if not translate_only and any(
            m.get("grasp_transport") == GRASP_TRANSPORT_TRANSLATE_ONLY for m in metas
        ):
            raise ValueError("mixed grasp_transport across envs; reconvert the dataset")
        if cable is not None:
            if translate_only:
                # Taut-TCP datasets: the apple moves to the logged grasp by translation
                # only. Without ``anchor_taut_junction`` the plant keeps its settled sag.
                if anchor_taut_junction:
                    build_env_fn.last_taut_junction_shift_m = (
                        anchor_settled_junction_to_rest(
                            env,
                            metas,
                            z_only=bool(anchor_taut_z_only),
                            lift_m=float(anchor_taut_lift_m),
                        )
                    )
                    print(
                        "taut-tcp T anchor shift mm: "
                        + "  ".join(
                            "[" + " ".join(f"{1e3 * v:+.1f}" for v in row) + "]"
                            for row in build_env_fn.last_taut_junction_shift_m
                        ),
                        flush=True,
                    )
                gaps = translate_apple_to_logged_grasp(scene, metas)
                build_env_fn.last_grasp_transport_gap_m = gaps
                print(
                    "taut-tcp grasp transport gap mm: "
                    + " ".join(f"{1e3 * g:.1f}" for g in gaps),
                    flush=True,
                )
            else:
                if anchor_rest_junction:
                    build_env_fn.last_rest_junction_shift = (
                        anchor_settled_junction_to_rest(env, metas)
                    )
                if per_env_episode_meta is not None:
                    apply_logged_post_grasp_se3_to_cable(
                        cable,
                        dict(episode_meta),
                        layout=layout,
                        per_env_meta=per_env_episode_meta,
                    )
                else:
                    apply_logged_post_grasp_se3_to_cable(
                        cable, dict(episode_meta), layout=layout
                    )
            # Weld rebuild re-applies fixture support kp/roll; restore candidate
            # values before post-grasp settle so snapshot stores correct drives.
            zeta = sim_config.fruiting_system.joint_damping_ratio
            if zeta is None:
                zeta = 1.0
            zeta_per_env = support_zeta_tuple
            if support_kp_tuple is not None and layout is not None:
                apply_kwargs: dict[str, Any] = {
                    "num_envs": int(layout.num_envs),
                    "joints_per_world": int(layout.joints_per_world),
                    "dowel_length_m_per_env": [
                        support_dowel_length_m(p) for p in env._sim.per_env_params
                    ],
                }
                if zeta_per_env is not None:
                    apply_kwargs["zeta_per_env"] = zeta_per_env
                else:
                    apply_kwargs["zeta"] = float(zeta)
                apply_per_env_support_joint_penalties(
                    scene,
                    support_kp_tuple,
                    **apply_kwargs,
                )
            if support_roll_kp_tuple is not None and layout is not None:
                roll_kwargs: dict[str, Any] = {
                    "num_envs": int(layout.num_envs),
                    "joints_per_world": int(layout.joints_per_world),
                }
                if zeta_per_env is not None:
                    roll_kwargs["zeta_per_env"] = zeta_per_env
                else:
                    roll_kwargs["zeta"] = float(zeta)
                apply_per_env_support_roll_penalties(
                    scene,
                    support_roll_kp_tuple,
                    **roll_kwargs,
                )
            settle_config = dataclasses.replace(
                env._sim.config,
                scene=dataclasses.replace(
                    env._sim.config.scene,
                    post_grasp_settle_substeps=post_grasp_n,
                ),
            )
            apply_post_grasp_vbd_settle(
                scene,
                config=settle_config,
                per_env_params=env._sim.per_env_params,
                substeps=post_grasp_n,
            )
            if translate_only and anchor_taut_junction and anchor_taut_lift_mode is not None:
                build_env_fn.last_taut_lift_closure = _run_taut_lift_closure(
                    env,
                    metas,
                    mode=str(anchor_taut_lift_mode),
                    settle=lambda: apply_post_grasp_vbd_settle(
                        scene,
                        config=settle_config,
                        per_env_params=env._sim.per_env_params,
                        substeps=post_grasp_n,
                    ),
                    support_kp=support_kp_tuple,
                    support_roll_kp=support_roll_kp_tuple,
                    support_zeta=support_zeta_tuple,
                )
            if translate_only:
                build_env_fn.last_junction_offset_from_logged_m = (
                    _report_junction_offset_from_logged(env, metas)
                )
            # Construct snapshots settle→weld before SE(3). Recapture after
            # teleport + post-grasp settle so reset() keeps the relaxed grasp.
            env._sim.capture_episode_snapshot()
        return env

    build_env_fn.wants_per_env_meta = True
    build_env_fn.wants_support_kp_per_env = True
    build_env_fn.wants_support_roll_kp_per_env = True
    build_env_fn.wants_support_zeta_per_env = True
    # ``tcp_pose`` builds a kinematic arm: the fused replay then prescribes the
    # recorded TCP motion instead of driving the recorded vic_pose targets.
    build_env_fn.replay_mode = (
        "tcp_prescribed" if controller_mode == "tcp_pose" else "closed_loop"
    )
    return build_env_fn
