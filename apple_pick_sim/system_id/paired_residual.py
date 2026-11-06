"""Paired per-frame force + bend residual for ``tcp_prescribed`` sys-ID.

Under ``replay_mode="tcp_prescribed"`` the sim TCP follows the recorded TCP motion, so
replay row ``k`` and recorded row ``k`` share the same plant input. The plant response
can then be scored frame by frame instead of as unpaired Sinkhorn bags, which would
let a sim hold be matched to a different real hold at a similar pose.

The plant response channels are scored: ft force (3), ft torque (3), absolute woody
junction positions (3 per junction) and woody bend angles (1 per junction). Each is
divided by a physical scale, passed through a Huber loss and weighted
(``force_weight`` / ``torque_weight`` / ``position_weight`` / ``bend_weight``). Bend is
noisy, so force gets the larger weight. The prescribed TCP channels are not scored.
Per-group RMSE in physical units are reported alongside as tuning metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from apple_pick_sim.system_id.mmd_features import (
    BEND_ANGLE_PHYS_SCALE,
    WOODY_START_PHYS_SCALE,
    _HOLD_PHASE,
    _MOVE_OUT_PHASE,
    _STATE_VECTOR_PREFIX_PHYS_SCALE,
    build_state_matrix,
)

FORCE_PHYS_SCALE = float(_STATE_VECTOR_PREFIX_PHYS_SCALE[0])
TORQUE_PHYS_SCALE = 0.04
"""Real |tau| is ~0.3 N m against ~3 N of force; 0.04 N m keeps torque at the same
relative scale as force (0.4 N). The STATE_VECTOR 1.0 N m divisor would hide it."""
POSITION_PHYS_SCALE = float(WOODY_START_PHYS_SCALE)
DEFAULT_TORQUE_WEIGHT = 0.1
"""Torque is a tiebreaker: its error mostly reflects grasp lever-arm geometry, which the
plant parameters should not be bent to fake (~6 % of the score at force weight 2)."""
PAIRED_HUBER_DELTA = 5.0
"""Huber knee in phys-scale units (2 N force, 0.25 rad bend): quadratic over the
fit range, linear only for glitch-sized residuals."""
DEFAULT_FORCE_WEIGHT = 2.0
"""Initial force:bend weight; real-hold noise variance (phys-scale units) is ~2x lower
for force than for the mean bend channel."""


@dataclass(frozen=True)
class PairedStateResidual:
    loss: float
    force_sq_sum_n2: float
    bend_sq_sum_rad2: float
    n_frames: int
    n_junctions: int
    torque_sq_sum_nm2: float = 0.0
    position_sq_sum_m2: float = 0.0

    @property
    def force_rmse_n(self) -> float:
        if self.n_frames == 0:
            return float("nan")
        return float(np.sqrt(self.force_sq_sum_n2 / self.n_frames))

    @property
    def bend_rmse_rad(self) -> float:
        if self.n_frames == 0 or self.n_junctions == 0:
            return float("nan")
        return float(np.sqrt(self.bend_sq_sum_rad2 / (self.n_frames * self.n_junctions)))

    @property
    def torque_rmse_nm(self) -> float:
        if self.n_frames == 0:
            return float("nan")
        return float(np.sqrt(self.torque_sq_sum_nm2 / self.n_frames))

    @property
    def position_rmse_m(self) -> float:
        """RMS per-junction 3D position error."""
        if self.n_frames == 0 or self.n_junctions == 0:
            return float("nan")
        return float(
            np.sqrt(self.position_sq_sum_m2 / (self.n_frames * self.n_junctions))
        )


@dataclass(frozen=True)
class PairedCandidateResult:
    candidate_index: int
    stiffnesses: dict[str, float]
    aggregate: float
    per_direction: dict[int, float]
    per_direction_n_frames: dict[int, int]
    per_direction_force_rmse_n: dict[int, float]
    per_direction_bend_rmse_rad: dict[int, float]
    force_rmse_n: float
    bend_rmse_rad: float
    missing_directions: tuple[int, ...]
    torque_rmse_nm: float = float("nan")
    position_rmse_m: float = float("nan")


def _huber(x: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(x)
    return np.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def paired_residual_from_states(
    real_state: np.ndarray,
    sim_state: np.ndarray,
    *,
    frame_mask: np.ndarray,
    n_junctions: int,
    force_weight: float = DEFAULT_FORCE_WEIGHT,
    bend_weight: float = 1.0,
    torque_weight: float = DEFAULT_TORQUE_WEIGHT,
    position_weight: float = 1.0,
) -> PairedStateResidual:
    """Mean weighted Huber loss over masked frames of two STATE_VECTOR matrices."""
    real = np.asarray(real_state, dtype=np.float64)
    sim = np.asarray(sim_state, dtype=np.float64)
    mask = np.asarray(frame_mask, dtype=bool).reshape(-1)
    if real.shape != sim.shape or real.ndim != 2:
        raise ValueError(
            f"paired residual needs equal frame-aligned states, got real={real.shape} "
            f"sim={sim.shape}"
        )
    if mask.shape[0] != real.shape[0]:
        raise ValueError(
            f"frame_mask has {mask.shape[0]} frames, states have {real.shape[0]}"
        )
    n_j = int(n_junctions)
    bend0 = len(_STATE_VECTOR_PREFIX_PHYS_SCALE) + 3 * n_j
    if real.shape[1] != bend0 + n_j:
        raise ValueError(
            f"state width {real.shape[1]} does not match n_junctions={n_j} "
            f"(expected {bend0 + n_j})"
        )
    diff = (sim - real)[mask]
    n = int(diff.shape[0])
    if n == 0:
        return PairedStateResidual(float("nan"), 0.0, 0.0, 0, n_j)
    woody0 = len(_STATE_VECTOR_PREFIX_PHYS_SCALE)
    force = diff[:, :3]
    torque = diff[:, 3:6]
    position = diff[:, woody0:bend0]
    bend = diff[:, bend0 : bend0 + n_j]
    per_frame = np.zeros(n, dtype=np.float64)
    for weight, residual, scale in (
        (force_weight, force, FORCE_PHYS_SCALE),
        (torque_weight, torque, TORQUE_PHYS_SCALE),
        (position_weight, position, POSITION_PHYS_SCALE),
        (bend_weight, bend, BEND_ANGLE_PHYS_SCALE),
    ):
        if float(weight) != 0.0:
            per_frame += float(weight) * np.sum(
                _huber(residual / scale, PAIRED_HUBER_DELTA), axis=1
            )
    return PairedStateResidual(
        loss=float(np.mean(per_frame)),
        force_sq_sum_n2=float(np.sum(force * force)),
        bend_sq_sum_rad2=float(np.sum(bend * bend)),
        n_frames=n,
        n_junctions=n_j,
        torque_sq_sum_nm2=float(np.sum(torque * torque)),
        position_sq_sum_m2=float(np.sum(position * position)),
    )


def paired_frame_mask(
    real: Mapping[str, Any],
    sim: Mapping[str, Any],
    *,
    full_trajectory: bool,
) -> np.ndarray:
    """Scored frames: hold (plus move_out when ``full_trajectory``), stable on both sides."""
    phase = np.asarray(real["phase"]).reshape(-1)
    sim_phase = np.asarray(sim["phase"]).reshape(-1)
    if sim_phase.shape != phase.shape:
        raise ValueError(
            f"paired scoring needs frame-aligned episodes: real has {phase.size} frames, "
            f"sim has {sim_phase.size}"
        )
    keep = phase == _HOLD_PHASE
    if full_trajectory:
        keep |= phase == _MOVE_OUT_PHASE
    for side in (real, sim):
        stable = side.get("stable")
        if stable is not None:
            keep &= np.asarray(stable, dtype=bool).reshape(-1)
    return keep


def score_candidate_paired(
    *,
    candidate_index: int,
    stiffnesses: dict[str, float],
    recorded_episodes: Sequence[Mapping[str, Any]],
    replay_observations: Sequence[Mapping[str, Any]],
    direction_indices: Sequence[int],
    full_trajectory: bool,
    force_weight: float = DEFAULT_FORCE_WEIGHT,
    bend_weight: float = 1.0,
    torque_weight: float = DEFAULT_TORQUE_WEIGHT,
    position_weight: float = 1.0,
) -> PairedCandidateResult:
    """Score one candidate's per-direction replays against the recorded episodes.

    ``aggregate`` is the frame-weighted mean loss over directions (the CMA fitness).
    A direction with no scorable frame is reported in ``missing_directions`` and makes
    the aggregate NaN, mirroring the Sinkhorn scorer's missing-bag contract.
    """
    per_direction: dict[int, float] = {}
    per_n: dict[int, int] = {}
    per_force: dict[int, float] = {}
    per_bend: dict[int, float] = {}
    missing: list[int] = []
    totals = [0.0, 0.0, 0.0, 0, 0.0, 0.0]  # loss*n, force_sq, bend_sq, n, torque_sq, pos_sq
    n_junctions = 0
    for recorded, replay, direction in zip(
        recorded_episodes, replay_observations, direction_indices, strict=True
    ):
        key = int(direction)
        mask = paired_frame_mask(recorded, replay, full_trajectory=full_trajectory)
        n_junctions = len([str(name) for name in recorded["junction_names"]])
        res = paired_residual_from_states(
            build_state_matrix(recorded, use_ft_lpf=not full_trajectory),
            build_state_matrix(replay),
            frame_mask=mask,
            n_junctions=n_junctions,
            force_weight=force_weight,
            bend_weight=bend_weight,
            torque_weight=torque_weight,
            position_weight=position_weight,
        )
        if res.n_frames == 0:
            missing.append(key)
            continue
        per_direction[key] = res.loss
        per_n[key] = res.n_frames
        per_force[key] = res.force_rmse_n
        per_bend[key] = res.bend_rmse_rad
        totals[0] += res.loss * res.n_frames
        totals[1] += res.force_sq_sum_n2
        totals[2] += res.bend_sq_sum_rad2
        totals[3] += res.n_frames
        totals[4] += res.torque_sq_sum_nm2
        totals[5] += res.position_sq_sum_m2
    n_total = int(totals[3])
    if missing or n_total == 0:
        aggregate = float("nan")
    else:
        aggregate = float(totals[0] / n_total)
    force_rmse = float(np.sqrt(totals[1] / n_total)) if n_total else float("nan")
    bend_rmse = (
        float(np.sqrt(totals[2] / (n_total * n_junctions)))
        if n_total and n_junctions
        else float("nan")
    )
    torque_rmse = float(np.sqrt(totals[4] / n_total)) if n_total else float("nan")
    position_rmse = (
        float(np.sqrt(totals[5] / (n_total * n_junctions)))
        if n_total and n_junctions
        else float("nan")
    )
    return PairedCandidateResult(
        candidate_index=int(candidate_index),
        stiffnesses=dict(stiffnesses),
        aggregate=aggregate,
        per_direction=per_direction,
        per_direction_n_frames=per_n,
        per_direction_force_rmse_n=per_force,
        per_direction_bend_rmse_rad=per_bend,
        force_rmse_n=force_rmse,
        bend_rmse_rad=bend_rmse,
        missing_directions=tuple(missing),
        torque_rmse_nm=torque_rmse,
        position_rmse_m=position_rmse,
    )
