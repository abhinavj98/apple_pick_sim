"""Post-grasp harvest env: 13-D delta-pose action -> 19-D vic_pose, arm+plant DR,
sensor-realistic obs, privileged info.

Builds on `ApplePickBatchedBaseEnv` with `ControllerConfig(mode="vic_pose",
action_dim=19)` -- the real rig's own pose-PD interface (H2
`docs/handbook-variable-impedance.md` sec 3), not the twist-mode `vic` used by
the sibling ``ApplePickBatchedVicEnv``. The policy commands a bounded delta
around a per-env target pose the env itself integrates (Task 1
``harvest_action.py``); the target is packed into the 19-D action every step.

Domain randomization sources (see the design spec and Task 2/3 for full
rationale):

- **Plant** (spur/stem moduli, damping ratios, primary density, support
  kp/roll_kp/zeta) is baked at build from
  ``fruiting_system_ranges_rl_harvest_true.json`` (real sys-ID data, true geometry) and the
  ``sim_build.support_dr`` block. Fixed for the run, matching the plan's
  "plant DR cannot be re-randomized; baked at build" note.
- **Arm joint dynamics** (armature, friction, damping) resample on every
  ``reset()`` -- cheap, safe, and exactly what Task 2's ``apply_joint_dynamics_dr``
  supports (it always derives from the true nominal, so repeated resampling
  never compounds).
- **Arm link-mass/inertia and EE-payload DR** are applied **once**, right
  after build, not resampled per reset. Task 2's ``apply_link_mass_inertia_dr``/
  ``apply_ee_payload_dr`` scale the model's *current* value, so calling them
  again on an already-scaled value would compound rather than resample --
  correct per-episode resampling for these two axes needs a reset-to-nominal
  entry point that Task 2 does not yet have. Tracked as a follow-up.
- **Grasp direction** is sampled once per env at build (`per_env_grippers`),
  reusing the existing sys-ID Fibonacci-hemisphere sampler for diversity
  rather than inventing new geometry. Diversity comes from N, not resampling
  (grasps are fixed for the run, matching the design decision that per-env
  grasp placement happens once via IK at build time).

**IK convergence gate (measured, Task 6 Step 5).** Per-env grasps are placed
by IK against `IK_TELEOP_POS_TOL_M = 0.005` m tolerance for the target-pose
*orientation frame* used during teleop; the coarser build-time bootstrap
tolerance is 0.05 m, and warnings above it are what this default cone was
tuned against. At the FULL hemisphere (``max_polar_angle_rad=pi/2``,
sys-ID's own default), measured convergence was only **56% (14/32 envs
missed, up to 0.128 m error)** -- consistent with a background investigation
that separately found `IKBootstrapConvergenceWarning`s at N=512 up to
0.158 m. Narrowing the default cone to ``pi/6`` (30 degrees around
straight-down) improved this to **81% (6/32 missed, up to 0.126 m)**.
**The residual ~19% failure is not eliminated by cone angle alone** -- it is
consistent with the separately-documented finding that per-env IK bootstrap
placement is not perfectly reproducible/convex even for a fixed, reachable
target (see the Task 0a report). Rejection-sampling failed grasps at build
time would close this further but needs a build-path change outside this
task's file list; tracked as a follow-up. At N in the hundreds, ~19% lost
envs is a real but survivable cost, not a training blocker.
"""

from __future__ import annotations

import math

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp

try:
    from gymnasium import spaces
except Exception as e:  # pragma: no cover
    raise ImportError(
        "apple_pick_gym requires gymnasium. Install from repo root (uv sync --extra gym)."
    ) from e

from apple_pick_gym.batched_envs.apple_pick_batched_base_env import ApplePickBatchedBaseEnv
from apple_pick_gym.batched_envs.harvest_action import (
    HarvestActionBounds,
    clamp_commanded_force,
    clamp_target_advance,
    grip_axis,
    integrate_delta_pose,
    leash_target_pose,
    pack_vic_pose_action,
    split_harvest_action,
    tool_delta_to_world,
)
from apple_pick_gym.batched_envs.harvest_detach import (
    bend_pull_detach_force,
    carried_rest_chord,
    chord_angle_deg,
    detach_index,
    detach_scales,
    junction_wrench_at_anchor,
    shift_moment,
    stem_tension,
    to_body_frame,
)
from apple_pick_gym.batched_envs.harvest_episode import (
    EpisodeConfig,
    FreezeMask,
    SuccessStreakTracker,
)
from apple_pick_gym.batched_envs.harvest_obs import rotate_tool_wrench_to_world, tool_frame_obs
from apple_pick_gym.batched_envs.harvest_outcome import evaluate_harvest_step
from apple_pick_gym.batched_envs.harvest_reward import (
    HarvestRewardConfig,
    quat_rotate_vector,
)
from apple_pick_gym.batched_envs.sensor_realism import FtSensorConfig, FtSensorModel
from apple_pick_gym.batched_envs.material_ellipsoid_dr import material_ellipsoid_worlds
from apple_pick_gym.batched_envs.support_joint_dr import sample_support_joint_dr

_ACTION_DIM = 13
_VIC_POSE_ACTION_DIM = 19


@dataclasses.dataclass(frozen=True)
class HoldSettleConfig:
    """Robot-stepped settle run once after build, before the episode snapshot is stored.

    The arm holds its current TCP pose with a fixed impedance while the plant relaxes, so
    the stored snapshot is a force-balanced coupled equilibrium (arm sag = load / linear_k).
    """

    enabled: bool = True
    # [D17] stiffened from 100 N/m / 10 N*m/rad (maintainer): the soft hold let the hanging load
    # sag and twist the TCP + welded apple by up to ~70 deg from the sampled grasp. Damping keeps
    # the old ratios (zeta 0.75 linear, 0.47 angular).
    linear_k: float = 500.0
    linear_d: float = 33.54
    angular_k: float = 30.0
    angular_d: float = 5.196
    max_frames: int = 240
    check_every: int = 10
    force_tol_n: float = 0.5
    speed_tol_m_s: float = 1e-3
    # Envs whose settled TCP sits farther than this from the hold target are flagged
    # invalid (failed IK grasp: the apple is welded to a TCP centimetres away and the
    # weld drags the plant with hundreds of newtons). Healthy envs settle within a few mm.
    max_rest_pos_err_m: float = 0.02
    # ...or whose settled wrist force exceeds this (a failed grasp can settle within
    # the position tolerance while the weld still loads the wrist with >100 N; healthy
    # envs rest at a few newtons).
    max_rest_wrist_force_n: float = 20.0


_N_ARM_DOF = 7

_RL_HARVEST_RANGES_FIXTURE = (
    Path(__file__).resolve().parent.parent.parent
    / "apple_pick_sim"
    / "fixtures"
    / "fruiting_system_ranges_rl_harvest_true.json"
)
# Real sys-ID data (make_rl_harvest_real_fixture.py): CMA materials mu +- 1 sigma, real
# structure geometry mu +- 0.5 sigma, stem angles uniform over the real range, and the robot
# base 0.2 m toward the plant so every default grasp is IK-reachable. The older
# fruiting_system_ranges_rl_harvest_variance.json put CMA moduli (identified on thin real
# rods) onto 2-4x thicker rods, which made the plant far too stiff and unstable.


def _rotate_cap_to_pole(local: np.ndarray, pole: np.ndarray) -> np.ndarray:
    """Rotate ``(n, 3)`` unit vectors drawn about +z so that +z maps to the unit ``pole``."""
    p = pole / np.linalg.norm(pole)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, p), float(np.dot(z, p))
    if np.linalg.norm(v) < 1e-12:
        return local if c > 0 else local * np.array([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    rot = np.eye(3) + vx + vx @ vx / (1.0 + c)
    return local @ rot.T


def _rotate_z_axis_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """The frame's +z axis in world for ``(N, 4)`` xyzw quaternions."""
    z = torch.zeros_like(quat_xyzw[:, :3])
    z[:, 2] = 1.0
    return quat_rotate_vector(quat_xyzw, z)


def _xyzw_to_wxyz(quat_xyzw: torch.Tensor) -> torch.Tensor:
    return quat_xyzw[:, [3, 0, 1, 2]]


class ApplePickVicHarvestEnv(ApplePickBatchedBaseEnv):
    """Post-grasp harvest env: 13-D delta-pose action, `vic_pose` (19D) controller."""

    TARGET_JUNCTION_NAME = "spur_stem"

    def __init__(
        self,
        *,
        num_envs: int = 1,
        render_mode: str | None = None,
        max_episode_steps: int = 500,
        max_woody_parts: int = 64,
        device: str | None = None,
        sim_config: Any | None = None,
        ranges_path: Path | str | None = None,
        topology_seed: int = 42,
        use_settle_cache: bool = False,
        per_env_params: Any | None = None,
        per_env_grippers: Any | None = None,
        action_bounds: HarvestActionBounds | None = None,
        arm_dr_ranges: Any | None = None,
        ft_sensor_config: FtSensorConfig | None = None,
        target_junction_name: str | None = None,
        dr_seed: int = 0,
        grasp_hemisphere_pole: tuple[float, float, float] = (0.0, 0.0, -1.0),
        grasp_max_polar_angle_rad: float = np.pi / 6.0,
        grasp_roll_max_rad: float = 0.0,
        grasp_weld_frame: str = "apple",
        grasp_sampling: str = "fibonacci",
        reward_config: HarvestRewardConfig | None = None,
        episode_config: EpisodeConfig | None = None,
        hold_settle: HoldSettleConfig | None = None,
        support_dr_sample: Any | None = None,
        arm_build_dr_scales: dict[str, Any] | None = None,
        episode_snapshot_path: Path | str | None = None,
        action_frame: str = "world",
        realized_k_scale_range: tuple[float, float] | None = None,
        fast_snapshot_build: bool = True,
    ) -> None:
        """``support_dr_sample`` / ``arm_build_dr_scales`` (with ``per_env_params`` and
        ``per_env_grippers``) rebuild exact worlds from a screened world set -- see
        :func:`apple_pick_gym.batched_envs.world_set.world_specs_to_env_kwargs`.

        ``episode_snapshot_path`` (a :meth:`save_world_snapshot` file for these same
        worlds) replaces the hold settle: the vetted settled state is restored and becomes
        the reset baseline, so training does not depend on this build's settle outcome.
        With ``fast_snapshot_build`` the build is seeded from the snapshot's cable poses and skips the
        gravity and post-grasp settles whose result the snapshot overwrites.

        [D17] ``action_frame="tool"`` expresses the pose delta in the current TCP frame and makes
        the per-axis VIC gains act along the TCP axes (``ControllerConfig.vic_gain_frame``).
        ``realized_k_scale_range`` (lo, hi) draws a per-env, per-axis factor at every reset by
        which the applied stiffness differs from the commanded one (DR; damping stays commanded)."""
        from apple_pick_sim.robot.fr3_robot.arm_domain_randomization import (
            ArmDomainRandomizationRanges,
        )

        self._action_bounds = action_bounds or HarvestActionBounds()
        self._arm_dr_ranges = arm_dr_ranges or ArmDomainRandomizationRanges()
        self._ft_sensor_config = ft_sensor_config or FtSensorConfig()
        self._target_junction_name = target_junction_name or self.TARGET_JUNCTION_NAME
        self._reward_cfg = reward_config or HarvestRewardConfig()
        self._episode_cfg = episode_config or EpisodeConfig()
        self._hold_cfg = hold_settle or HoldSettleConfig()
        self._hold_target_pose: torch.Tensor | None = None
        self._invalid_env_mask: torch.Tensor | None = None
        self._dr_rng = np.random.default_rng(dr_seed)
        self._last_full_obs: dict[str, Any] | None = None
        self._last_arm_dr_sample = None
        self._arm_build_dr_scales = arm_build_dr_scales
        self._arm_build_dr_sample = None
        self._pending_terminated: torch.Tensor | None = None
        self._last_tcp_pose_wxyz: torch.Tensor | None = None
        self._collateral_baseline_norm: dict[str, torch.Tensor] | None = None
        self._collateral_baseline_torque_norm: dict[str, torch.Tensor] | None = None
        self._collateral_baseline_force: dict[str, torch.Tensor] | None = None  # [D17m] rest vectors
        self._progress_prev: torch.Tensor | None = None
        self._peak_collateral: torch.Tensor | None = None
        # [D17] bend-pull criterion state: the stem chord at reset (theta_b = 0) and the per-env
        # detach-force scale, both re-drawn / re-recorded in reset()
        self._rest_chord: torch.Tensor | None = None
        self._rest_chord_world: torch.Tensor | None = None
        self._detach_scale: torch.Tensor | None = None
        if action_frame not in ("world", "tool"):
            raise ValueError(f"action_frame must be 'world' or 'tool', got {action_frame!r}")
        self._action_frame = action_frame
        rk = realized_k_scale_range
        if rk is not None and (len(rk) != 2 or not 0.0 < float(rk[0]) <= float(rk[1])):
            raise ValueError(f"realized_k_scale_range must be (lo, hi) with 0 < lo <= hi, got {rk}")
        self._realized_k_scale_range = rk
        self._realized_k_scale: torch.Tensor | None = None  # (N, 6), drawn per reset
        self._start_tcp_pose: torch.Tensor | None = None  # [D17] (N, 7) xyzw, recorded at reset
        self._grasp_axis_rest: torch.Tensor | None = None  # [D17] realized apple->gripper axis

        if sim_config is None:
            from apple_pick_sim.coupled_fruiting import BatchedHeterogeneousCoupledSimConfig
            from apple_pick_gym.batched_envs.real_batched_replay_build import (
                _REAL_OSC_KD_NULL,
                _REAL_OSC_KP_NULL,
                _REAL_OSC_SEP_ORI,
            )
            from apple_pick_sim.coupled_fruiting.batched_heterogeneous_config import (
                ControllerConfig,
            )

            sim_config = BatchedHeterogeneousCoupledSimConfig.gym_defaults(num_envs=int(num_envs))
            # Dynamic apple welded to the proxy, weld-reaction TCP harvest, and the real
            # collection OSC (rotation without Lambda, real kd_null) -- same as the sys-ID
            # real-replay build (real_replay_sim_config, dynamic_apple=True), so K_ang
            # means the same thing here as on the rig.
            sim_config = dataclasses.replace(
                sim_config,
                controller=ControllerConfig(
                    mode="vic_pose",
                    action_dim=_VIC_POSE_ACTION_DIM,
                    kp_null=_REAL_OSC_KP_NULL,
                    kd_null=_REAL_OSC_KD_NULL,
                    sep_ori=_REAL_OSC_SEP_ORI,
                ),
                robot=dataclasses.replace(
                    sim_config.robot,
                    gripper=dataclasses.replace(sim_config.robot.gripper, dynamic_apple=True),
                ),
                fruiting_system=dataclasses.replace(
                    sim_config.fruiting_system, tcp_harvest_source="weld"
                ),
            )
        if action_frame == "tool":
            sim_config = dataclasses.replace(
                sim_config, controller=dataclasses.replace(sim_config.controller, vic_gain_frame="tool")
            )
        if ranges_path is None:
            ranges_path = _RL_HARVEST_RANGES_FIXTURE

        # [material ellipsoid] a fixture with sim_build.material_ellipsoid draws the nine sys-ID material
        # knobs jointly: spur / stem moduli + zeta go into the per-env params, support kp / roll_kp / zeta
        # into the support-DR sample. Explicit per_env_params / support_dr_sample (world sets) win.
        if per_env_params is None and support_dr_sample is None:
            from apple_pick_sim.fruiting_system import load_ranges

            joint = material_ellipsoid_worlds(
                load_ranges(Path(ranges_path)),
                num_envs=int(num_envs),
                topology_seed=int(topology_seed),
                rng=self._dr_rng,
            )
            if joint is not None:
                per_env_params, material_sample = joint
                support_dr_sample = material_sample.to_support_sample()

        # Support-joint DR must be in the config BEFORE the build so the pre- and
        # post-grasp settles and the episode snapshot all see the randomized
        # kp/roll_kp/zeta. Applying it after build (and after the snapshot) is
        # silently reverted by restore_episode_snapshot() (it restores
        # joint_penalty_k) and never gets a settle.
        self._last_support_dr_sample = None
        sim_config = self._with_support_dr(
            sim_config,
            ranges_path=ranges_path,
            num_envs=int(num_envs),
            sample=support_dr_sample,
        )

        if per_env_grippers is None:
            per_env_grippers = self._sample_default_grasps(
                num_envs=int(num_envs),
                pole=grasp_hemisphere_pole,
                max_polar_angle_rad=grasp_max_polar_angle_rad,
                seed=dr_seed,
                roll_max_rad=grasp_roll_max_rad,
                weld_frame=grasp_weld_frame,
                sampling=grasp_sampling,
            )
        self._per_env_grippers = list(per_env_grippers)

        # [D17q] a snapshot overwrites the settled state anyway: seed the welded build from its
        # cable poses (skips the gravity settle) and drop the post-grasp settle
        seed_body_q = None
        if episode_snapshot_path is not None and fast_snapshot_build:
            from apple_pick_sim.coupled_fruiting.episode_state_snapshot import load_snapshot_npz

            seed_body_q = load_snapshot_npz(episode_snapshot_path)[0]["cable_body_q_0"]
            sim_config = dataclasses.replace(
                sim_config, scene=dataclasses.replace(sim_config.scene, post_grasp_settle_substeps=0)
            )

        super().__init__(
            num_envs=num_envs,
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            max_woody_parts=max_woody_parts,
            device=device,
            sim_config=sim_config,
            ranges_path=ranges_path,
            topology_seed=topology_seed,
            use_settle_cache=use_settle_cache,
            per_env_params=per_env_params,
            per_env_grippers=per_env_grippers,
            seed_body_q=seed_body_q,
        )

        if self._target_junction_name not in self._junction_names:
            raise ValueError(
                f"target_junction_name={self._target_junction_name!r} not found in "
                f"junction_names={self._junction_names}"
            )
        self._target_junction_idx = self._junction_names.index(self._target_junction_name)
        self._target_child_body = self._resolve_target_child_bodies()
        self._junction_child_body = self._resolve_junction_child_bodies()  # [D17q] (N, J), for anchor torques
        self._target_parent_body = self._resolve_target_parent_bodies()
        self._stem_root = self._resolve_stem_root_joints()

        b = self._action_bounds
        self.action_space = spaces.Box(
            low=np.array(
                [-b.linear_delta_m] * 3
                + [-b.angular_delta_rad] * 3
                + [b.k_lin_min] * 3
                + [b.k_ang_min] * 3
                + [b.zeta_min],
                dtype=np.float32,
            ),
            high=np.array(
                [b.linear_delta_m] * 3
                + [b.angular_delta_rad] * 3
                + [b.k_lin_max] * 3
                + [b.k_ang_max] * 3
                + [b.zeta_max],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.observation_space = self._harvest_observation_space()

        self._last_action = torch.zeros(
            (self.num_envs, _ACTION_DIM), dtype=torch.float32, device=self.device
        )
        self._target_pose = torch.zeros((self.num_envs, 7), dtype=torch.float32, device=self.device)
        self._ft_sensor = FtSensorModel(
            num_envs=self.num_envs, device=self.device, config=self._ft_sensor_config
        )
        self._success_tracker = SuccessStreakTracker(num_envs=self.num_envs, device=self.device)
        self._freeze_mask = FreezeMask(num_envs=self.num_envs, device=self.device)

        if self.device.type == "cpu":
            import warnings

            warnings.warn(
                "ApplePickVicHarvestEnv on a CPU Warp device: the batched FR3 arm runs on "
                "Newton's MuJoCo-CPU backend, which does not integrate replicated "
                "(separate_worlds) arms -- the TCP stays fixed whatever the action. CPU is "
                "fine for wiring tests only; train and evaluate on CUDA.",
                UserWarning,
                stacklevel=2,
            )
        self._apply_build_time_dr()
        if episode_snapshot_path is not None:
            self.load_world_snapshot(episode_snapshot_path)
        else:
            if self._hold_cfg.enabled:
                self._hold_settle()
            self._invalid_env_mask = self._detect_invalid_envs()

    def _resolve_target_child_bodies(self) -> torch.Tensor:
        """Per env: the cable-model body index of the target junction's child (``(N,)`` long)."""
        bufs = self._sim.obs_bufs
        joint_idx = bufs.woody_joint_indices.numpy().reshape(self.num_envs, -1)[:, self._target_junction_idx]
        child = self._sim.scene.cable.model.joint_child.numpy()[joint_idx]
        return torch.as_tensor(child.astype(np.int64), device=self.device)

    def _resolve_junction_child_bodies(self) -> torch.Tensor:
        """[D17q] Per env and junction (``self._junction_names`` order): the child body index, ``(N, J)`` long."""
        bufs = self._sim.obs_bufs
        joint_idx = bufs.woody_joint_indices.numpy().reshape(self.num_envs, -1)
        child = self._sim.scene.cable.model.joint_child.numpy()[joint_idx]
        return torch.as_tensor(child.astype(np.int64), device=self.device)

    def _junction_torque_at_anchor(self, woody_part_force: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """[D17q] Every non-target junction's moment shifted from the child COM to the joint anchor, ``(N, 3)``
        each -- the bending moment the joint carries (the collateral torque term reads this)."""
        cable = self._sim.scene.cable
        body_q = wp.to_torch(cable.state_0.body_q).to(device=self.device, dtype=torch.float32)
        body_com = wp.to_torch(cable.model.body_com).to(device=self.device, dtype=torch.float32)
        info = self._last_full_obs["woody_part_info"]
        out = {}
        for j, name in enumerate(self._junction_names):
            if name == self._target_junction_name:
                continue
            idx = self._junction_child_body[:, j]
            q = body_q[idx]
            com = q[:, :3] + quat_rotate_vector(q[:, 3:7], body_com[idx])
            w = junction_wrench_at_anchor(
                woody_part_force[name].float(), child_anchor=info[name]["anchors_pos"][:, 3:6].float(), child_com=com
            )
            out[name] = w[:, 3:6]
        return out

    def _resolve_target_parent_bodies(self) -> torch.Tensor:
        """Per env: the cable-model body index of the target junction's parent, the spur tip
        segment for ``spur_stem`` (``(N,)`` long). [D17n] ``bend_frame="spur"`` carries the rest
        chord with this body's rotation."""
        bufs = self._sim.obs_bufs
        joint_idx = bufs.woody_joint_indices.numpy().reshape(self.num_envs, -1)[:, self._target_junction_idx]
        parent = self._sim.scene.cable.model.joint_parent.numpy()[joint_idx]
        return torch.as_tensor(parent.astype(np.int64), device=self.device)

    def _target_parent_quat(self) -> torch.Tensor:
        """``(N, 4)`` ``[x, y, z, w]`` world rotation of the target junction's parent body (the spur tip)."""
        body_q = wp.to_torch(self._sim.scene.cable.state_0.body_q).to(device=self.device, dtype=torch.float32)
        return body_q[self._target_parent_body, 3:7]

    def _resolve_stem_root_joints(self) -> dict[str, Any] | None:
        """Per env: the first soft stem cable joint after the target junction (parent = the junction's
        child segment). ``None`` if any env has none -- the envelope then falls back to the readout."""
        import newton

        model = self._sim.scene.cable.model
        jtype = model.joint_type.numpy()
        parent = model.joint_parent.numpy()
        joints = []
        for seg0 in self._target_child_body.cpu().numpy():
            hits = np.nonzero((parent == int(seg0)) & (jtype == int(newton.JointType.CABLE)))[0]
            if hits.size == 0:
                return None
            joints.append(int(hits[0]))
        j = np.asarray(joints, dtype=np.int32)
        return {
            "joints_wp": wp.array(j, dtype=wp.int32, device=model.joint_child.device),
            "child": torch.as_tensor(model.joint_child.numpy()[j].astype(np.int64), device=self.device),
            "x_c": torch.as_tensor(model.joint_X_c.numpy()[j][:, :3], dtype=torch.float32, device=self.device),
        }

    def _stem_root_wrench(self) -> torch.Tensor | None:
        """[D1] Spur-stem junction wrench from the first stem cable joint's elastic wrench.

        The cable joint's wrench on its child segment (force F, couple M_A at the joint anchor A),
        moved to the junction's child anchor J by statics: ``M_J = M_A + (A - J) x F``. This
        ignores the ~mg of one stem segment between the two joints (~1e-4 N).
        """
        if self._stem_root is None:
            return None
        from apple_pick_sim.vbd_fixed_joint_wrenches import gather_joint_wrench_child_com_device

        sim = self._sim
        cable = sim.scene.cable
        f, t = gather_joint_wrench_child_com_device(
            cable.model,
            cable.solver,
            body_q=cable.state_0.body_q,
            body_q_prev=cable.state_1.body_q,
            joint_indices=self._stem_root["joints_wp"],
            dt=float(sim.sub_dt),
        )
        force = wp.to_torch(f).to(device=self.device, dtype=torch.float32)
        torque_com = wp.to_torch(t).to(device=self.device, dtype=torch.float32)
        body_q = wp.to_torch(cable.state_0.body_q).to(device=self.device, dtype=torch.float32)
        body_com = wp.to_torch(cable.model.body_com).to(device=self.device, dtype=torch.float32)
        child = self._stem_root["child"]
        q = body_q[child]
        com = q[:, :3] + quat_rotate_vector(q[:, 3:7], body_com[child])
        anchor = q[:, :3] + quat_rotate_vector(q[:, 3:7], self._stem_root["x_c"])
        at_a = junction_wrench_at_anchor(torch.cat([force, torque_com], dim=-1), child_anchor=anchor, child_com=com)
        j = self._last_full_obs["woody_part_info"][self._target_junction_name]["anchors_pos"][:, 3:6]
        return torch.cat([at_a[:, :3], shift_moment(at_a[:, 3:], at_a[:, :3], from_point=anchor, to_point=j)], dim=-1)

    def _target_child_com_world(self) -> torch.Tensor:
        """``(N, 3)`` world COM of the target junction's child body (same state the gather reads)."""
        cable = self._sim.scene.cable
        body_q = wp.to_torch(cable.state_0.body_q).to(device=self.device, dtype=torch.float32)
        body_com = wp.to_torch(cable.model.body_com).to(device=self.device, dtype=torch.float32)
        idx = self._target_child_body
        q = body_q[idx]
        return q[:, :3] + quat_rotate_vector(q[:, 3:7], body_com[idx])

    def _target_stem_axis(self) -> torch.Tensor | None:
        """``(N, 3)`` unit stem axis at the target junction: from the spur-stem child anchor to the
        stem-apple parent anchor (the stem's two ends). ``None`` if there is no stem-apple junction."""
        info = self._last_full_obs["woody_part_info"]
        if "stem_apple" not in info or self._target_junction_name == "stem_apple":
            return None
        a0 = info[self._target_junction_name]["anchors_pos"][:, 3:6]
        a1 = info["stem_apple"]["anchors_pos"][:, :3]
        return torch.nn.functional.normalize(a1 - a0, dim=-1)

    def _detect_invalid_envs(self) -> torch.Tensor:
        """Flag envs whose stored rest state is a failed IK grasp.

        Criteria: rest TCP far from the hold target, or rest wrist force too high.

        These envs start the episode with the weld dragging the plant (wrist and
        junction forces in the hundreds of newtons), so they are frozen with zero
        reward from every reset and reported via ``info["invalid_env"]``.
        """
        from apple_pick_gym.batched_envs.apple_pick_batched_base_env import ApplePickBatchedBaseEnv

        cfg = self._hold_cfg
        full = ApplePickBatchedBaseEnv._gather_obs(self)
        tcp = wp.to_torch(self._sim.obs_bufs.tcp_pose).to(device=self.device, dtype=torch.float32)
        wrist = torch.linalg.norm(full["ft_wrist"][:, :3], dim=-1)
        if self._hold_target_pose is None:
            err = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        else:
            err = torch.linalg.norm(tcp[:, :3] - self._hold_target_pose[:, :3], dim=-1)
        invalid = (err > float(cfg.max_rest_pos_err_m)) | (wrist > float(cfg.max_rest_wrist_force_n))
        if bool(invalid.any()):
            import warnings

            idx = torch.nonzero(invalid).flatten().tolist()
            warnings.warn(
                f"{len(idx)}/{self.num_envs} envs flagged invalid (rest TCP error "
                f"{[round(float(err[i]), 3) for i in idx]} m, rest wrist "
                f"{[round(float(wrist[i]), 1) for i in idx]} N; limits "
                f"{cfg.max_rest_pos_err_m} m / {cfg.max_rest_wrist_force_n} N); "
                f"frozen with zero reward: {idx}",
                UserWarning,
                stacklevel=3,
            )
        return invalid

    def _hold_settle(self) -> None:
        """Step arm + plant with the arm holding its pose, then re-store the snapshot.

        The post-grasp settle in the build is cable-only (the arm is not stepped), so the
        stored state is not a coupled equilibrium. Here the VIC target is the TCP pose at
        the start; the arm settles to ``target - load / linear_k`` and the plant to its
        balanced state. ``reset()`` then restores that snapshot and starts the episode
        target at the *stored target* (not the sagged TCP), keeping the state balanced.
        """
        from apple_pick_gym.batched_envs.apple_pick_batched_base_env import ApplePickBatchedBaseEnv

        cfg = self._hold_cfg
        sim = self._sim
        n = self.num_envs
        sim.gather_obs()
        tcp_pose = wp.to_torch(sim.obs_bufs.tcp_pose).to(device=self.device, dtype=torch.float32)
        target = torch.cat([tcp_pose[:, :3], _xyzw_to_wxyz(tcp_pose[:, 3:7])], dim=-1)
        kp = torch.tensor(
            [cfg.linear_k] * 3 + [cfg.angular_k] * 3, dtype=torch.float32, device=self.device
        ).expand(n, 6)
        kd = torch.tensor(
            [cfg.linear_d] * 3 + [cfg.angular_d] * 3, dtype=torch.float32, device=self.device
        ).expand(n, 6)
        sim_cfg = sim.config
        action = sim_cfg.controller.validate_actions(
            torch.cat([target, kp, kd], dim=-1),
            num_envs=n,
            device=str(self.device),
            robot_step_mode=sim_cfg.robot.step_mode,
        )

        prev_force = None
        converged = False
        for frame in range(1, int(cfg.max_frames) + 1):
            sim.step(action)
            if frame % int(cfg.check_every) != 0:
                continue
            full = ApplePickBatchedBaseEnv._gather_obs(self)
            force = torch.linalg.norm(
                full["woody_part_info"][self._target_junction_name]["anchor_force"][:, :3], dim=-1
            )
            speed = torch.linalg.norm(full["tcp_velocity"][:, :3], dim=-1)
            if (
                prev_force is not None
                and float((force - prev_force).abs().max()) < cfg.force_tol_n
                and float(speed.max()) < cfg.speed_tol_m_s
            ):
                converged = True
                break
            prev_force = force
        if not converged:
            import warnings

            warnings.warn(
                f"hold settle not converged after {cfg.max_frames} frames "
                f"(target-junction force {prev_force.tolist() if prev_force is not None else None})",
                UserWarning,
                stacklevel=2,
            )
        self._hold_target_pose = target.clone()
        sim.capture_episode_snapshot()

    @staticmethod
    def _sample_default_grasps(
        *,
        num_envs: int,
        pole: tuple[float, float, float],
        max_polar_angle_rad: float,
        seed: int,
        roll_max_rad: float = 0.0,
        weld_frame: str = "apple",
        sampling: str = "fibonacci",
    ) -> list[Any]:
        """Per-env grasp approach-direction diversity via the existing sys-ID sampler.

        Diversity comes from N (fixed per env at build), reusing
        ``apple_pick_sim.system_id.fibonacci_hemisphere.sample_fibonacci_hemisphere``
        rather than inventing new grasp geometry. This is a simple default
        (direction only, no roll); a caller wanting more control should pass
        ``per_env_grippers`` explicitly.
        """
        from apple_pick_sim.fruiting_system import GripperProxyConfig, PLACEHOLDER_EE_MASS_KG
        from apple_pick_sim.system_id.fibonacci_hemisphere import sample_fibonacci_hemisphere

        n = int(num_envs)
        # [D17] the grasp draws get their own stream: the build-time DR draws from default_rng(dr_seed),
        # and reusing it made the roll a monotone function of support kp
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x6A55]))
        if sampling == "fibonacci":
            # legacy: a deterministic lattice, the same n directions for every seed
            directions = sample_fibonacci_hemisphere(n, np.asarray(pole), max_polar_angle=float(max_polar_angle_rad))
        elif sampling == "random":
            # [D17] i.i.d. area-uniform in the cap: cos(polar) ~ U(cos cap, 1), azimuth ~ U(0, 2 pi)
            cz = rng.uniform(math.cos(float(max_polar_angle_rad)), 1.0, size=n)
            az = rng.uniform(0.0, 2.0 * math.pi, size=n)
            sz = np.sqrt(np.clip(1.0 - cz * cz, 0.0, None))
            local = np.stack([sz * np.cos(az), sz * np.sin(az), cz], axis=-1)
            directions = _rotate_cap_to_pole(local, np.asarray(pole, dtype=np.float64))
        else:
            raise ValueError(f"grasp sampling must be 'fibonacci' or 'random', got {sampling!r}")
        # [D17] gripper roll about the approach axis, uniform in +-roll_max (0: the look-at, no draw)
        rolls = rng.uniform(-roll_max_rad, roll_max_rad, size=n) if roll_max_rad > 0.0 else [None] * n
        return [
            GripperProxyConfig(
                mass=PLACEHOLDER_EE_MASS_KG,
                fix_to_apple=True,
                dynamic_apple=True,
                robot_facing_weld=False,
                weld_direction=tuple(float(x) for x in directions[i]),
                weld_roll_rad=None if rolls[i] is None else float(rolls[i]),
                weld_direction_frame=weld_frame,
            )
            for i in range(int(num_envs))
        ]

    def _with_support_dr(
        self, sim_config: Any, *, ranges_path: Path | str, num_envs: int, sample: Any | None = None
    ) -> Any:
        """Sample (or take the given) per-env support kp/roll_kp/zeta and bake them into ``sim_config``."""
        from apple_pick_sim.fruiting_system import load_ranges
        from apple_pick_sim.fruiting_system.params import parse_sim_build

        if sample is None:
            sim_build = parse_sim_build(load_ranges(Path(ranges_path)))
            if sim_build is None or sim_build.support_dr is None:
                return sim_config
            sample = sample_support_joint_dr(sim_build.support_dr, num_envs=num_envs, rng=self._dr_rng)
        elif len(sample.kp) != num_envs:
            raise ValueError(f"support_dr_sample has {len(sample.kp)} envs, expected {num_envs}")
        self._last_support_dr_sample = sample
        return dataclasses.replace(
            sim_config,
            fruiting_system=dataclasses.replace(
                sim_config.fruiting_system,
                support_kp_per_env=tuple(float(x) for x in sample.kp),
                support_roll_kp_per_env=tuple(float(x) for x in sample.roll_kp),
                support_zeta_per_env=tuple(float(x) for x in sample.zeta),
            ),
        )

    def _apply_build_time_dr(self) -> None:
        """Arm link-mass/EE-payload DR, applied once after build (arm state is not
        part of what the plant snapshot must keep consistent)."""
        from apple_pick_sim.robot.fr3_robot.arm_domain_randomization import (
            apply_ee_payload_dr,
            apply_link_mass_inertia_dr,
            sample_arm_domain_randomization,
        )

        layout = self._sim.scene.layout
        arm_sample = sample_arm_domain_randomization(
            self._arm_dr_ranges, num_envs=self.num_envs, rng=self._dr_rng
        )
        if self._arm_build_dr_scales is not None:
            overrides = {k: np.asarray(v, dtype=np.float32) for k, v in self._arm_build_dr_scales.items()}
            for k, v in overrides.items():
                if v.shape != (self.num_envs,):
                    raise ValueError(f"arm_build_dr_scales[{k!r}] shape {v.shape}, expected ({self.num_envs},)")
            arm_sample = dataclasses.replace(arm_sample, **overrides)
        self._arm_build_dr_sample = arm_sample
        apply_link_mass_inertia_dr(
            self._sim.scene.robot_model,
            self._sim.scene.mj_solver,
            arm_sample,
            robot_bodies_per_world=layout.robot_bodies_per_world,
            num_envs=self.num_envs,
        )
        apply_ee_payload_dr(
            self._sim.scene.robot_model,
            self._sim.scene.mj_solver,
            arm_sample,
            robot_bodies_per_world=layout.robot_bodies_per_world,
            num_envs=self.num_envs,
        )

    def _world_fingerprints(self) -> list[str]:
        """Per env: hash of the exact plant params + grasp direction (snapshot pairing key)."""
        import hashlib

        from apple_pick_sim.fruiting_system.params import fruiting_params_to_json

        out = []
        any_world = any(g.weld_direction_frame == "world" for g in self._per_env_grippers)
        resolved = self.resolved_weld_offsets() if any_world else None
        for params, gripper in zip(self._sim.per_env_params, self._per_env_grippers):
            weld = ",".join(f"{float(x):.6f}" for x in gripper.weld_direction)
            if gripper.weld_roll_rad:  # [D17] only rolled grasps extend the key (v2 snapshots still pair)
                weld += f"|roll={float(gripper.weld_roll_rad):.6f}"
            if gripper.weld_direction_frame != "apple":  # [D17] likewise for world-frame grasps, which
                # also pin the resolved apple-frame weld: a snapshot must not pair with another build's
                weld += f"|frame={gripper.weld_direction_frame}|off=" + ",".join(
                    f"{float(x):.6f}" for x in resolved[len(out)]
                )
            payload = (fruiting_params_to_json(params) + "|" + weld).encode()
            out.append(hashlib.sha256(payload).hexdigest()[:16])
        return out

    def save_world_snapshot(self, path: Path | str) -> None:
        """Save the settled episode baseline (+ hold target, invalid mask) for these worlds."""
        if self._hold_target_pose is None:
            raise RuntimeError("no hold target: build with hold settle enabled before saving")
        self._sim.save_episode_snapshot(
            path,
            metadata={
                "schema": "harvest_world_snapshot_v1",
                "num_envs": int(self.num_envs),
                "world_fingerprints": self._world_fingerprints(),
                "hold_target_pose": self._hold_target_pose.detach().cpu().tolist(),
                "invalid_env": self._invalid_env_mask.detach().cpu().tolist(),
            },
        )

    def load_world_snapshot(self, path: Path | str) -> None:
        """Restore a :meth:`save_world_snapshot` file built from these exact worlds."""
        from apple_pick_sim.coupled_fruiting.episode_state_snapshot import load_snapshot_npz

        _arrays, meta = load_snapshot_npz(path)
        if meta.get("world_fingerprints") != self._world_fingerprints():
            raise ValueError(f"snapshot {path} was saved for different worlds than this env")
        self._sim.load_episode_snapshot(path)
        self._hold_target_pose = torch.tensor(
            meta["hold_target_pose"], dtype=torch.float32, device=self.device
        )
        saved_invalid = torch.tensor(meta["invalid_env"], dtype=torch.bool, device=self.device)
        self._invalid_env_mask = saved_invalid | self._detect_invalid_envs()

    def resolved_weld_offsets(self) -> list[tuple[float, ...]]:
        """[D17] Per env, the apple-frame weld ``(px, py, pz, qx, qy, qz, qw)`` this build used."""
        offs = getattr(self._sim.scene, "per_world_proxy_offsets", None)
        if offs is None or len(offs) != self.num_envs or any(o is None for o in offs):
            raise RuntimeError("the build exposes no per-world proxy offsets")
        return [tuple(float(x) for x in o) for o in offs]

    def export_world_specs(self, *, prefix: str) -> list[Any]:
        """One :class:`WorldSpec` per env (plant, grasp, build-time DR) for a world set."""
        from apple_pick_gym.batched_envs.world_set import WorldSpec
        from apple_pick_sim.fruiting_system.params import fruiting_params_to_json

        sup, arm = self._last_support_dr_sample, self._arm_build_dr_sample
        if sup is None or arm is None:
            raise RuntimeError("support/arm build-time DR samples are not recorded")
        any_world = any(g.weld_direction_frame == "world" for g in self._per_env_grippers)
        resolved = self.resolved_weld_offsets() if any_world else None
        return [
            WorldSpec(
                world_id=f"{prefix}_e{i}",
                params_json=fruiting_params_to_json(params),
                weld_direction=tuple(float(x) for x in self._per_env_grippers[i].weld_direction),
                weld_roll_rad=float(self._per_env_grippers[i].weld_roll_rad or 0.0),
                weld_frame=self._per_env_grippers[i].weld_direction_frame,
                weld_offset=(
                    tuple(float(x) for x in resolved[i])
                    if self._per_env_grippers[i].weld_direction_frame == "world"
                    else None
                ),
                support_kp=float(sup.kp[i]),
                support_roll_kp=float(sup.roll_kp[i]),
                support_zeta=float(sup.zeta[i]),
                arm_link_mass_scale=float(arm.link_mass_scale[i]),
                arm_link_inertia_scale=float(arm.link_inertia_scale[i]),
                arm_ee_mass_scale=float(arm.ee_mass_scale[i]),
                arm_ee_inertia_scale=float(arm.ee_inertia_scale[i]),
            )
            for i, params in enumerate(self._sim.per_env_params)
        ]

    def _resample_joint_dynamics_dr(self) -> None:
        """Arm joint dynamics (armature/friction/damping) resample every reset."""
        from apple_pick_sim.robot.fr3_robot.arm_domain_randomization import (
            apply_joint_dynamics_dr,
            sample_arm_domain_randomization,
        )

        sample = sample_arm_domain_randomization(
            self._arm_dr_ranges, num_envs=self.num_envs, rng=self._dr_rng
        )
        layout = self._sim.scene.layout
        apply_joint_dynamics_dr(
            self._sim.scene.robot_model,
            self._sim.scene.mj_solver,
            sample,
            dofs_per_world=layout.joint_dof_count_per_world,
        )
        self._last_arm_dr_sample = sample

    def _harvest_observation_space(self) -> spaces.Dict:
        """Proprioception + F/T only -- no vision-tracked geometry.

        ``apple_pos``/``apple_quat``/``woody_part_start_pos``/``woody_part_end_pos``
        were part of the sys-ID observation contract (v3), which assumes vision
        tracking of the apple and junction geometry. The pick policy is
        deliberately scoped to rely on F/T (``ft_wrist``) and proprioception
        (``tcp_pos``/``tcp_quat``/``tcp_velocity``/``robot_joint_q``) only, so
        these four fields are exposed via ``info`` instead (see
        :meth:`_make_info`) -- available for logging, reward shaping, or a
        future vision-augmented variant, but never fed to the policy.
        """
        inf_box = lambda shape: spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32)
        return spaces.Dict(
            {
                "tcp_pos": inf_box((3,)),
                "tcp_quat": inf_box((4,)),
                "tcp_velocity": inf_box((6,)),
                "ft_wrist": inf_box((6,)),
                "robot_joint_q": inf_box((7,)),
                "last_action": inf_box((_ACTION_DIM,)),
                "step_frac": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                # [D17] start-relative, TCP-frame fields (harvest_obs._ACTOR_TOOL_FIELDS)
                "d_pos_tool": inf_box((3,)),
                "d_rot_tool": inf_box((3,)),
                "gravity_tool": inf_box((3,)),
                "twist_tool": inf_box((6,)),
                "ft_tool": inf_box((6,)),
                "target_offset_tool": inf_box((6,)),
            }
        )

    def _apple_quat_tensor(self) -> torch.Tensor:
        layout = self._sim.layout
        if layout is None:
            raise RuntimeError("batched scene missing layout")
        cable = self._sim.scene.cable
        bq = cable.state_0.body_q.numpy().reshape(-1, 7)
        quats = np.stack(
            [bq[int(layout.apple_body_indices[w]), 3:7] for w in range(self.num_envs)], axis=0
        )
        return torch.as_tensor(quats, dtype=torch.float32, device=self.device)

    def _gather_obs(self) -> dict[str, Any]:
        full = super()._gather_obs()
        bufs = self._sim.obs_bufs
        if bufs is None:
            raise RuntimeError("sim observation buffers not allocated")

        tcp_pose = wp.to_torch(bufs.tcp_pose).to(device=self.device, dtype=torch.float32)
        step_frac = torch.full(
            (self.num_envs, 1),
            float(self._step_count) / float(self._max_episode_steps),
            dtype=torch.float32,
            device=self.device,
        )

        tcp_q = tcp_pose[:, 3:7]  # xyzw
        if self._action_frame == "tool":
            # [D17] the sensor model (bias, drift, EMA, noise) runs in the sensor's own frame
            raw_tool = tool_frame_obs(
                tcp_pos=tcp_pose[:, :3], tcp_quat=tcp_q, tcp_velocity=full["tcp_velocity"], ft=full["ft_wrist"],
                start_pos=tcp_pose[:, :3], start_quat=tcp_q, target_pos=tcp_pose[:, :3], target_quat=tcp_q,
            )["ft_tool"]
            ft_tool = self._ft_sensor.step(raw_tool)
            sensor_ft = rotate_tool_wrench_to_world(ft_tool, tcp_q)
        else:
            sensor_ft = self._ft_sensor.step(full["ft_wrist"])
        self._last_tcp_pose_wxyz = torch.cat([tcp_pose[:, :3], _xyzw_to_wxyz(tcp_q)], dim=-1)
        if self._start_tcp_pose is None:  # first gather of the episode (reset)
            self._start_tcp_pose = tcp_pose.clone()
        tool = tool_frame_obs(
            tcp_pos=tcp_pose[:, :3],
            tcp_quat=tcp_q,
            tcp_velocity=full["tcp_velocity"],
            ft=sensor_ft,
            start_pos=self._start_tcp_pose[:, :3],
            start_quat=self._start_tcp_pose[:, 3:7],
            target_pos=self._target_pose[:, :3],
            target_quat=self._target_pose[:, [4, 5, 6, 3]],  # wxyz -> xyzw
        )
        if self._action_frame == "tool":
            tool["ft_tool"] = ft_tool  # exactly the sensor-frame reading (no round trip)

        # Proprioception + F/T only -- apple/junction geometry is NOT fed to
        # the policy (see _harvest_observation_space's docstring); it is
        # still available via info (see _make_info), derived from this same
        # `full` gather cached on self._last_full_obs.
        obs = {
            "tcp_pos": tcp_pose[:, :3],
            "tcp_quat": tcp_pose[:, 3:7],  # native (xyzw) -- matches the established v3 contract
            "tcp_velocity": full["tcp_velocity"],
            "ft_wrist": sensor_ft,
            "robot_joint_q": wp.to_torch(bufs.joint_q).to(device=self.device, dtype=torch.float32),
            "last_action": self._last_action.clone(),
            "step_frac": step_frac,
            **tool,
        }
        self._last_full_obs = full
        return obs

    def _woody_part_force(self) -> dict[str, torch.Tensor]:
        if self._last_full_obs is None:
            raise RuntimeError("call reset() or step() before _woody_part_force()")
        return {
            name: self._last_full_obs["woody_part_info"][name]["anchor_force"]
            for name in self._junction_names
        }

    def _make_info(self) -> dict[str, Any]:
        info = super()._make_info()
        info["obs_layout"] = "batched_vic_harvest"
        info["invalid_env"] = (
            self._invalid_env_mask.clone()
            if self._invalid_env_mask is not None
            else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        )
        woody_part_force = self._woody_part_force()
        info["woody_part_force"] = woody_part_force
        info["woody_part_torque_anchor"] = self._junction_torque_at_anchor(woody_part_force)
        # Raw readout: torque about the child body's COM (kept for logging/back-compat).
        info["target_junction_force"] = woody_part_force[self._target_junction_name]
        # What the detach envelope and progress reward read: the same wrench with the
        # torque shifted to the joint anchor (harvest_detach.junction_wrench_at_anchor).
        readout = junction_wrench_at_anchor(
            info["target_junction_force"],
            child_anchor=self._last_full_obs["woody_part_info"][self._target_junction_name]["anchors_pos"][:, 3:6],
            child_com=self._target_child_com_world(),
        )
        info["junction_readout_wrench"] = readout
        stem_root = self._stem_root_wrench() if self._reward_cfg.detach.wrench_source == "stem_elastic" else None
        info["target_junction_wrench"] = readout if stem_root is None else stem_root
        info["target_junction_axis"] = self._target_stem_axis()
        self._publish_detach_state(info)
        if self._collateral_baseline_norm is not None:
            info["collateral_baseline_norm"] = self._collateral_baseline_norm
        if self._collateral_baseline_force is not None:
            info["collateral_baseline_force"] = self._collateral_baseline_force
        if self._collateral_baseline_torque_norm is not None:
            info["collateral_baseline_torque_norm"] = self._collateral_baseline_torque_norm
        if self._start_tcp_pose is not None and self._last_tcp_pose_wxyz is not None:
            # [D17m] TCP travel since the start along the reset grip axis (+ = into the tree)
            info["tcp_advance_m"] = (
                (self._last_tcp_pose_wxyz[:, :3] - self._start_tcp_pose[:, :3]) * grip_axis(self._start_tcp_pose[:, 3:7])
            ).sum(-1)
        # Raw (privileged, un-sensor-filtered) ft_wrist for reward computation --
        # distinct from obs["ft_wrist"], which is what the policy actually
        # observes. Reward is train-time only, so this privilege is legitimate.
        info["ft_wrist"] = self._last_full_obs["ft_wrist"]
        # Vision-tracked geometry (sys-ID's v3 contract), NOT fed to the policy
        # (see _harvest_observation_space) -- kept here for logging, reward
        # shaping, or a future vision-augmented variant.
        full = self._last_full_obs
        info["apple_pos"] = full["apple_pos"]
        info["apple_quat"] = self._apple_quat_tensor()
        info["woody_part_start_pos"] = {
            name: full["woody_part_info"][name]["anchors_pos"][:, :3]
            for name in self._junction_names
        }
        info["woody_part_end_pos"] = {
            name: full["woody_part_info"][name]["anchors_pos"][:, 3:6]
            for name in self._junction_names
        }
        return info

    def _publish_detach_state(self, info: dict[str, Any]) -> None:
        """Evaluate the configured detach criterion into ``info`` ([D17]).

        Always publishes ``detach_index`` (success at ``>= 1``) and ``detach_utilization`` (what
        the progress reward reads). The bend-pull criterion also publishes the stem bending angle
        ``theta_b_deg`` (chord now vs at reset), the axial ``stem_tension`` from the D1 stem-root
        wrench, the ``detach_force`` it is compared against and the episode's ``detach_scale``.
        """
        det = self._reward_cfg.detach
        if det.criterion == "envelope":
            info["detach_index"] = detach_index(
                info["target_junction_wrench"], det, stem_axis=info["target_junction_axis"]
            )
            info["detach_utilization"] = torch.sqrt(info["detach_index"])
            return
        chord = info["target_junction_axis"]
        if chord is None:
            raise RuntimeError("the bend-pull detach criterion needs a stem_apple junction (stem chord)")
        n = self.num_envs
        rest = chord if self._rest_chord is None else self._rest_chord
        if self._rest_chord is not None and det.bend_frame == "spur":
            rest = carried_rest_chord(self._rest_chord, self._target_parent_quat())
            # [D17n] the world-frame angle too (spur rotation included), for the diagnostics
            info["theta_b_world_deg"] = chord_angle_deg(chord, self._rest_chord_world)
        scale = (
            torch.ones(n, dtype=torch.float32, device=self.device)
            if self._detach_scale is None
            else self._detach_scale
        )
        theta = chord_angle_deg(chord, rest)
        tension = stem_tension(info["target_junction_wrench"][:, :3], chord)
        f_d = bend_pull_detach_force(theta, scale, det)
        u = tension / f_d
        info["theta_b_deg"] = theta
        info["stem_tension"] = tension
        info["detach_force"] = f_d
        info["detach_scale"] = scale
        info["detach_index"] = u
        info["detach_utilization"] = u

    def _actions_tensor(self, action: Any) -> torch.Tensor:
        if not isinstance(action, torch.Tensor):
            action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        action = action.to(device=self.device, dtype=torch.float32)
        if action.ndim == 1:
            action = action.unsqueeze(0).expand(self.num_envs, _ACTION_DIM)
        if action.shape != (self.num_envs, _ACTION_DIM):
            raise ValueError(
                f"actions shape must be ({self.num_envs}, {_ACTION_DIM}), got {tuple(action.shape)}"
            )
        action = action.contiguous()
        # Frozen (already-succeeded) envs hold their target with their last gains
        # rather than taking a fresh action -- see harvest_episode.py's module
        # docstring for why this keeps LSTM hidden-state resets batch-uniform. The
        # pose delta is zeroed: replaying it would keep integrating the target away.
        action = self._freeze_mask.apply_to_delta_action(action, self._last_action, delta_dims=6)

        split = split_harvest_action(action, self._action_bounds)
        b = self._action_bounds
        delta = split.delta
        if self._action_frame == "tool" and self._last_tcp_pose_wxyz is not None:
            delta = tool_delta_to_world(delta, self._last_tcp_pose_wxyz[:, 3:7])  # [D17]
        self._target_pose = integrate_delta_pose(self._target_pose, delta)
        if self._last_tcp_pose_wxyz is not None and (
            b.max_target_pos_offset_m is not None or b.max_target_rot_offset_rad is not None
        ):
            self._target_pose = leash_target_pose(
                self._target_pose,
                self._last_tcp_pose_wxyz,
                max_pos_offset_m=b.max_target_pos_offset_m,
                max_rot_offset_rad=b.max_target_rot_offset_rad,
            )
        if b.max_commanded_force_n is not None and self._last_tcp_pose_wxyz is not None:
            # [D17n] after the leash, before the wall: bound the commanded spring force, not just its length
            self._target_pose = clamp_commanded_force(
                self._target_pose,
                self._last_tcp_pose_wxyz,
                split.linear_k,
                max_force_n=b.max_commanded_force_n,
                tool_frame=self._action_frame == "tool",
            )
        if b.max_advance_m is not None and self._start_tcp_pose is not None:
            # [D17m] after the leash, so the wall is the hard guarantee: never into the tree past the grasp
            self._target_pose = clamp_target_advance(
                self._target_pose,
                self._start_tcp_pose[:, :3],
                grip_axis(self._start_tcp_pose[:, 3:7]),
                max_advance_m=b.max_advance_m,
            )
        packed = pack_vic_pose_action(
            self._target_pose, split.linear_k, split.angular_k, split.zeta, kp_scale=self._realized_k_scale
        )

        cfg = self._sim.config
        validated = cfg.controller.validate_actions(
            packed, num_envs=self.num_envs, device=str(self.device), robot_step_mode=cfg.robot.step_mode
        )
        self._last_action = action.clone()
        return validated

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Restore the whole-batch snapshot, then reset all episode-scoped state
        BEFORE the single gather this returns.

        Deliberately does not call ``super().reset()`` (which restores AND
        gathers in one call): that would force a gather before the sensor
        model and arm DR are reset, then a second, redundant gather after --
        wasteful, and the first gather would read the *previous* episode's
        stale sensor bias/EMA state.
        """
        import gymnasium as gym

        gym.Env.reset(self, seed=seed)
        del options
        self._last_action = torch.zeros(
            (self.num_envs, _ACTION_DIM), dtype=torch.float32, device=self.device
        )
        self._sim.restore_episode_snapshot()
        self._step_count = 0

        # Refresh obs_bufs from the just-restored state BEFORE reading tcp_pose --
        # restore_episode_snapshot() does not itself update obs_bufs, so without
        # this call bufs.tcp_pose would still hold the PREVIOUS episode's stale
        # value. This is a cheap buffer refresh only (no dict built yet), kept
        # separate from the final self._gather_obs() below so the sensor model
        # reset (next) does not have to happen before this read.
        self._sim.gather_obs()
        bufs = self._sim.obs_bufs
        if self._hold_target_pose is not None:
            self._target_pose = self._hold_target_pose.clone()
        else:
            tcp_pose = wp.to_torch(bufs.tcp_pose).to(device=self.device, dtype=torch.float32)
            self._target_pose = torch.cat(
                [tcp_pose[:, :3], _xyzw_to_wxyz(tcp_pose[:, 3:7])], dim=-1
            )

        self._ft_sensor.reset()
        self._resample_joint_dynamics_dr()
        if self._realized_k_scale_range is not None:  # [D17] applied / commanded stiffness
            lo, hi = (float(v) for v in self._realized_k_scale_range)
            self._realized_k_scale = torch.as_tensor(
                self._dr_rng.uniform(lo, hi, size=(self.num_envs, 6)), dtype=torch.float32, device=self.device
            )
        self._success_tracker.reset()
        self._freeze_mask.reset()
        if self._invalid_env_mask is not None:
            self._freeze_mask.update(self._invalid_env_mask)
        self._pending_terminated = None

        self._start_tcp_pose = None  # [D17] re-recorded by the gather below
        obs = self._gather_obs()
        # [D17] the realized grasp axis (apple -> gripper): the TCP +z points at the apple centre,
        # and differs from the stored weld_direction by tens of degrees after the hold settle
        self._grasp_axis_rest = -_rotate_z_axis_xyzw(obs["tcp_quat"])
        # [D17] bend-pull: theta_b is measured from this episode's settled stem chord, and the
        # detach force is scaled per env (drawn here, before the first info is built)
        self._rest_chord = None
        if self._reward_cfg.detach.criterion == "bend_pull":
            self._rest_chord = self._target_stem_axis()
            self._rest_chord_world = self._rest_chord
            if self._reward_cfg.detach.bend_frame == "spur":
                # [D17n] keep the rest chord in the spur tip's frame; theta_b then reads stem bending only
                self._rest_chord = to_body_frame(self._rest_chord, self._target_parent_quat())
            self._detach_scale = detach_scales(
                self._reward_cfg.detach, self.num_envs, self._dr_rng, device=self.device
            )
        # Rest load on every non-target junction, so the collateral term counts only
        # load the policy adds (harvest_reward.compute_collateral_penalty).
        self._collateral_baseline_norm = None
        self._collateral_baseline_force = None
        self._collateral_baseline_torque_norm = None
        info = self._make_info()
        self._collateral_baseline_norm = {
            name: torch.linalg.norm(w[:, :3], dim=-1).clone()
            for name, w in info["woody_part_force"].items()
            if name != self._target_junction_name
        }
        # [D17m] rest force vectors, for collateral_mode="deviation"
        self._collateral_baseline_force = {
            name: w[:, :3].clone() for name, w in info["woody_part_force"].items() if name != self._target_junction_name
        }
        info["collateral_baseline_norm"] = self._collateral_baseline_norm
        info["collateral_baseline_force"] = self._collateral_baseline_force
        # [D17q] rest moment norms at the joint anchors, for the collateral torque term
        self._collateral_baseline_torque_norm = {
            name: torch.linalg.norm(t, dim=-1).clone() for name, t in info["woody_part_torque_anchor"].items()
        }
        info["collateral_baseline_torque_norm"] = self._collateral_baseline_torque_norm
        self._peak_collateral = None  # [D13] running peak collateral, reset per episode
        self._progress_prev = torch.clamp(info["detach_utilization"], min=0.0, max=1.0)
        return obs, info

    def privileged_fields(self) -> dict[str, torch.Tensor]:
        """Critic-only DR ground truth (``harvest_obs._PRIVILEGED_FIELDS`` order)."""
        from apple_pick_gym.batched_envs.harvest_privileged import build_privileged_fields

        return build_privileged_fields(
            self._sim.per_env_params,
            self._last_support_dr_sample,
            self._arm_build_dr_sample,
            self._last_arm_dr_sample,
            device=self.device,
            detach_scale=self._detach_scale,
            realized_k_scale=self._realized_k_scale,
        )

    def plant_geometry(self) -> dict[str, torch.Tensor]:
        """Critic-only rod/apple geometry and grasp weld axis (fixed for the run).

        [D17] ``weld_direction`` is the *realized* apple -> gripper axis at reset (``-z`` of the
        TCP), not the stored sampled direction, which the post-grasp settle rotates away from by
        up to ~70 deg. Before the first reset the stored direction is the only one available.
        """
        from apple_pick_gym.batched_envs.harvest_privileged import build_plant_geometry

        welds = (
            [g.weld_direction for g in self._per_env_grippers]
            if self._grasp_axis_rest is None
            else self._grasp_axis_rest.detach().cpu().tolist()
        )
        rolls = [float(g.weld_roll_rad or 0.0) for g in self._per_env_grippers]
        return build_plant_geometry(self._sim.per_env_params, welds, device=self.device, rolls=rolls)

    @property
    def obs_frame(self) -> str:
        """[D17] ``"tool"``: the actor reads the start-relative TCP-frame fields."""
        return self._action_frame

    def reseed_episode_rng(self, seed: int) -> None:
        """Reseed the per-reset DR stream (arm joint dynamics). Build-time DR is unaffected.

        The F/T sensor model draws from torch's global RNG; the trainer reseeds that too.
        """
        self._dr_rng = np.random.default_rng(int(seed))

    @property
    def action_bounds(self) -> HarvestActionBounds:
        return self._action_bounds

    @property
    def junction_names(self) -> list[str]:
        return list(self._junction_names)

    @property
    def target_junction_name(self) -> str:
        return self._target_junction_name

    @property
    def episode_config(self) -> EpisodeConfig:
        return self._episode_cfg

    @property
    def max_episode_steps(self) -> int:
        return int(self._max_episode_steps)

    @property
    def invalid_env_mask(self) -> torch.Tensor:
        if self._invalid_env_mask is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return self._invalid_env_mask

    def compute_reward(self, obs: dict[str, Any], info: dict[str, Any]) -> torch.Tensor:
        """Dense shaping + terminal bonus/penalty, masked to 0 for already-frozen envs.

        Delegates to :func:`harvest_outcome.evaluate_harvest_step` (shared with the RL
        surrogate env). Also updates the success streak and the freeze mask, and caches
        the resulting ``terminated`` (the freeze edge) for :meth:`compute_terminated` --
        the base env's ``step()`` always calls ``compute_reward`` first, so
        this ordering is safe and avoids double-incrementing the streak
        tracker by calling ``.update()`` from both methods.
        """
        outcome = evaluate_harvest_step(
            obs,
            info,
            reward_cfg=self._reward_cfg,
            episode_cfg=self._episode_cfg,
            tracker=self._success_tracker,
            freeze_mask=self._freeze_mask,
            target_junction_name=self._target_junction_name,
            progress_prev=self._progress_prev,
            peak_collateral_prev=self._peak_collateral,
        )
        self._progress_prev = outcome.progress
        self._peak_collateral = outcome.peak_collateral
        self._pending_terminated = outcome.terminated
        # Debug/logging surface (reward decomposition + termination reasons). Values are
        # this step's; "total" is the returned (freeze-masked) reward.
        info["reward_terms"] = outcome.reward_terms
        info["episode"] = outcome.episode
        reward = outcome.reward
        info["target_pose"] = self._target_pose.clone()
        return reward

    def compute_terminated(self, obs: dict[str, Any], info: dict[str, Any]) -> torch.Tensor:
        del obs, info
        if self._pending_terminated is None:
            return torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        return self._pending_terminated.unsqueeze(-1)
