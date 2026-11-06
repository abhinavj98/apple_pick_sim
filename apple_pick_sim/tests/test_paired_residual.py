from __future__ import annotations

import numpy as np
import pytest

from apple_pick_sim.system_id.mmd_features import (
    BEND_ANGLE_PHYS_SCALE,
    _STATE_VECTOR_PREFIX_PHYS_SCALE,
)
from apple_pick_sim.system_id.paired_residual import (
    FORCE_PHYS_SCALE,
    PAIRED_HUBER_DELTA,
    POSITION_PHYS_SCALE,
    TORQUE_PHYS_SCALE,
    paired_frame_mask,
    paired_residual_from_states,
    score_candidate_paired,
)

N_JUNCTIONS = 2
STATE_DIM = len(_STATE_VECTOR_PREFIX_PHYS_SCALE) + 4 * N_JUNCTIONS
BEND0 = len(_STATE_VECTOR_PREFIX_PHYS_SCALE) + 3 * N_JUNCTIONS
WOODY0 = len(_STATE_VECTOR_PREFIX_PHYS_SCALE)


def _states(n: int = 10, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, STATE_DIM))


def _episode(*, steps: int = 10, dir_idx: int = 1, force_shift: float = 0.0) -> dict:
    """(move_out, hold) x 2 then return; woody/apple fixed so bend stays 0."""
    phase = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2][:steps], dtype=np.int8)
    steps = int(phase.size)
    base = np.arange(steps, dtype=np.float32).reshape(steps, 1)
    ft = np.hstack([base + i for i in range(6)]).astype(np.float32)
    ft[:, :3] += float(force_shift)
    return {
        "ft_wrist": ft,
        "tcp_velocity": np.zeros((steps, 6), dtype=np.float32),
        "action": np.zeros((steps, 6), dtype=np.float32),
        "tcp_pos": np.zeros((steps, 3), dtype=np.float32),
        "tcp_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (steps, 1)),
        "apple_pos": np.tile(np.array([0.0, 0.0, -0.2], dtype=np.float32), (steps, 1)),
        "woody_part_start_pos": {
            "primary_spur": np.tile(np.array([0.0, 0.0, 0.0], dtype=np.float32), (steps, 1)),
            "spur_stem": np.tile(np.array([0.0, 0.0, -0.1], dtype=np.float32), (steps, 1)),
        },
        "excitation_direction": np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (steps, 1)),
        "phase": phase,
        "excitation_type": np.zeros(steps, dtype=np.int8),
        "dir_idx": np.full(steps, int(dir_idx), dtype=np.int32),
        "junction_names": ["primary_spur", "spur_stem"],
    }


def test_identical_states_score_zero():
    s = _states()
    mask = np.ones(s.shape[0], dtype=bool)
    out = paired_residual_from_states(
        s, s.copy(), frame_mask=mask, n_junctions=N_JUNCTIONS
    )
    assert out.loss == pytest.approx(0.0)
    assert out.force_rmse_n == pytest.approx(0.0)
    assert out.bend_rmse_rad == pytest.approx(0.0)
    assert out.n_frames == s.shape[0]


def test_force_offset_gives_expected_loss_and_rmse():
    real = _states()
    sim = real.copy()
    sim[:, 0] += 0.4  # one force axis off by one phys scale
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS, force_weight=3.0
    )
    assert FORCE_PHYS_SCALE == pytest.approx(0.4)
    # normalized residual 1.0 -> huber 0.5, weighted by 3
    assert out.loss == pytest.approx(3.0 * 0.5)
    assert out.force_rmse_n == pytest.approx(0.4)
    assert out.bend_rmse_rad == pytest.approx(0.0)


def test_bend_offset_scored_with_bend_weight_only():
    real = _states()
    sim = real.copy()
    sim[:, BEND0] += BEND_ANGLE_PHYS_SCALE
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS, force_weight=7.0, bend_weight=2.0
    )
    assert out.loss == pytest.approx(2.0 * 0.5)
    assert out.force_rmse_n == pytest.approx(0.0)
    # rmse over both junctions: sqrt(mean([0.05^2, 0]))
    assert out.bend_rmse_rad == pytest.approx(BEND_ANGLE_PHYS_SCALE / np.sqrt(2.0))


def test_tcp_channels_are_never_scored():
    real = _states()
    sim = real.copy()
    sim[:, 6:WOODY0] += 5.0  # tcp velocity, position, rotvec (prescribed)
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS)
    assert out.loss == pytest.approx(0.0)


def test_torque_scored_with_torque_weight_and_small_scale():
    real = _states()
    sim = real.copy()
    sim[:, 3] += TORQUE_PHYS_SCALE
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS, torque_weight=3.0
    )
    assert TORQUE_PHYS_SCALE == pytest.approx(0.04)
    assert out.loss == pytest.approx(3.0 * 0.5)
    assert out.torque_rmse_nm == pytest.approx(TORQUE_PHYS_SCALE)
    assert out.force_rmse_n == pytest.approx(0.0)


def test_absolute_woody_positions_scored_with_position_weight():
    real = _states()
    sim = real.copy()
    sim[:, WOODY0 + 3] += POSITION_PHYS_SCALE  # second junction, x
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS, position_weight=2.0
    )
    assert POSITION_PHYS_SCALE == pytest.approx(0.005)
    assert out.loss == pytest.approx(2.0 * 0.5)
    # per-junction 3D distance RMS: sqrt(mean([0, 0.005^2]))
    assert out.position_rmse_m == pytest.approx(POSITION_PHYS_SCALE / np.sqrt(2.0))


def test_zero_weights_drop_torque_and_positions():
    real = _states()
    sim = real.copy()
    sim[:, 3:6] += 1.0
    sim[:, WOODY0:BEND0] += 1.0
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS,
        torque_weight=0.0, position_weight=0.0,
    )
    assert out.loss == pytest.approx(0.0)
    assert out.torque_rmse_nm > 0.0


def test_large_residual_is_huber_linear():
    real = _states()
    sim = real.copy()
    big = 4.0 * PAIRED_HUBER_DELTA
    sim[:, 0] += big * FORCE_PHYS_SCALE
    mask = np.ones(real.shape[0], dtype=bool)
    out = paired_residual_from_states(
        real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS, force_weight=1.0
    )
    assert out.loss == pytest.approx(PAIRED_HUBER_DELTA * (big - 0.5 * PAIRED_HUBER_DELTA))
    # RMSE stays the plain physical metric
    assert out.force_rmse_n == pytest.approx(big * FORCE_PHYS_SCALE)


def test_masked_frames_are_dropped():
    real = _states()
    sim = real.copy()
    sim[0, 0] += 100.0
    mask = np.ones(real.shape[0], dtype=bool)
    mask[0] = False
    out = paired_residual_from_states(real, sim, frame_mask=mask, n_junctions=N_JUNCTIONS)
    assert out.loss == pytest.approx(0.0)
    assert out.n_frames == real.shape[0] - 1


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="frame"):
        paired_residual_from_states(
            _states(10), _states(9), frame_mask=np.ones(10, dtype=bool), n_junctions=N_JUNCTIONS
        )


def test_frame_mask_full_trajectory_keeps_move_out_and_hold():
    ep = _episode()
    mask = paired_frame_mask(ep, ep, full_trajectory=True)
    assert mask.tolist() == [True] * 8 + [False, False]
    hold_only = paired_frame_mask(ep, ep, full_trajectory=False)
    assert hold_only.tolist() == [False, False, True, True, False, False, True, True, False, False]


def test_frame_mask_unstable_on_either_side_drops_frame():
    real = _episode()
    sim = _episode()
    real["stable"] = np.ones(10, dtype=bool)
    sim["stable"] = np.ones(10, dtype=bool)
    real["stable"][2] = False
    sim["stable"][3] = False
    mask = paired_frame_mask(real, sim, full_trajectory=False)
    assert mask.tolist() == [False] * 6 + [True, True, False, False]


def test_score_candidate_paired_per_direction_and_aggregate():
    recorded = [_episode(dir_idx=1), _episode(dir_idx=2)]
    replay = [_episode(dir_idx=1), _episode(dir_idx=2, force_shift=0.4)]
    out = score_candidate_paired(
        candidate_index=3,
        stiffnesses={"e": 1.0},
        recorded_episodes=recorded,
        replay_observations=replay,
        direction_indices=(1, 2),
        full_trajectory=True,
        force_weight=1.0,
    )
    assert out.candidate_index == 3
    assert out.per_direction[1] == pytest.approx(0.0)
    # three force axes each off by one phys scale -> 3 * 0.5
    assert out.per_direction[2] == pytest.approx(1.5)
    assert out.aggregate == pytest.approx(0.75)
    assert out.per_direction_force_rmse_n[2] == pytest.approx(0.4 * np.sqrt(3.0))
    assert out.force_rmse_n == pytest.approx(0.4 * np.sqrt(1.5))
    assert out.torque_rmse_nm == pytest.approx(0.0)
    assert out.position_rmse_m == pytest.approx(0.0)
    assert out.missing_directions == ()


def test_score_candidate_paired_direction_without_frames_is_missing():
    recorded = [_episode(dir_idx=1)]
    replay = [_episode(dir_idx=1)]
    replay[0]["stable"] = np.zeros(10, dtype=bool)
    out = score_candidate_paired(
        candidate_index=0,
        stiffnesses={},
        recorded_episodes=recorded,
        replay_observations=replay,
        direction_indices=(1,),
        full_trajectory=True,
    )
    assert out.missing_directions == (1,)
    assert not np.isfinite(out.aggregate)


def test_score_candidate_paired_rejects_frame_count_mismatch():
    with pytest.raises(ValueError, match="frame"):
        score_candidate_paired(
            candidate_index=0,
            stiffnesses={},
            recorded_episodes=[_episode(steps=10)],
            replay_observations=[_episode(steps=8)],
            direction_indices=(1,),
            full_trajectory=True,
        )
