from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from apple_pick_sim.fruiting_system.params import load_ranges
from apple_pick_sim.system_id.mmd_features import CMA_WOODY_JUNCTIONS
from apple_pick_sim.system_id.real_to_batched_sysid import (
    SIM_JUNCTION_NAMES,
    SAG_BASE_Z_HEAVY_M,
    SAG_BASE_Z_LIGHT_M,
    build_episode_metadata_from_real,
    build_fruiting_params_from_real,
    flat_woody_to_dicts,
    raise_fruiting_base_pos_for_sag,
    range_midpoint,
    rod_directions_from_woody,
    split_pregrasp_and_trajectory,
    tag_poses_to_cma_woody,
)

VARIANCE = Path("apple_pick_sim/fixtures/fruiting_system_ranges_real_world_proxy_variance.json")


def test_raise_fruiting_base_pos_for_sag_light_vs_heavy():
    base = (0.1, 0.2, 0.5)
    light = raise_fruiting_base_pos_for_sag(base, apple_mass_kg=0.22)
    heavy = raise_fruiting_base_pos_for_sag(base, apple_mass_kg=0.29)
    np.testing.assert_allclose(light, (0.1, 0.2, 0.5 + SAG_BASE_Z_LIGHT_M), atol=1e-12)
    np.testing.assert_allclose(heavy, (0.1, 0.2, 0.5 + SAG_BASE_Z_HEAVY_M), atol=1e-12)
    assert SAG_BASE_Z_LIGHT_M == pytest.approx(0.001)
    assert SAG_BASE_Z_HEAVY_M == pytest.approx(0.001)


def test_tag_poses_to_cma_woody_maps_translations():
    branch = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    spur = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    apple = np.array([7.0, 8.0, 9.0], dtype=np.float32)
    starts, apple_pos = tag_poses_to_cma_woody(
        _identity_pose_4x4(branch.tolist()),
        _identity_pose_4x4(spur.tolist()),
        _identity_pose_4x4(apple.tolist()),
    )
    assert set(starts) == {"primary_spur", "spur_stem"}
    np.testing.assert_allclose(starts["primary_spur"], branch)
    np.testing.assert_allclose(starts["spur_stem"], spur)
    np.testing.assert_allclose(apple_pos, apple)


def test_flat_woody_to_dicts_order():
    start9 = np.arange(9, dtype=np.float32)
    end9 = np.arange(9, 18, dtype=np.float32)
    starts, ends = flat_woody_to_dicts(start9, end9)
    assert list(starts) == list(SIM_JUNCTION_NAMES)
    np.testing.assert_array_equal(starts["primary_spur"], start9[0:3])
    np.testing.assert_array_equal(ends["stem_apple"], end9[6:9])


def test_rod_directions_from_woody_unit():
    starts = {
        "primary_spur": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "spur_stem": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "stem_apple": np.array([1.0, 1.0, 0.0], dtype=np.float64),
    }
    ends = {
        "primary_spur": np.array([2.0, 0.0, 0.0], dtype=np.float64),
        "spur_stem": np.array([1.0, 3.0, 0.0], dtype=np.float64),
        "stem_apple": np.array([1.0, 1.0, 4.0], dtype=np.float64),
    }
    dirs = rod_directions_from_woody(starts, ends)
    np.testing.assert_allclose(dirs["primary"], (1.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(dirs["spur"], (0.0, 1.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(dirs["stem"], (0.0, 0.0, 1.0), atol=1e-6)


def test_rod_directions_zero_chord_raises():
    z = np.zeros(3, dtype=np.float64)
    with pytest.raises(ValueError, match="zero"):
        rod_directions_from_woody(
            {"primary_spur": z, "spur_stem": z, "stem_apple": z},
            {"primary_spur": z, "spur_stem": z, "stem_apple": z},
        )


def test_split_pregrasp_and_trajectory():
    step_idx = np.array([-1, 0, 1, 2], dtype=np.int32)
    pre_i, grasp_i = split_pregrasp_and_trajectory(step_idx)
    assert pre_i == 0 and grasp_i == 1


def test_split_missing_pregrasp_raises():
    with pytest.raises(ValueError, match="pre-grasp"):
        split_pregrasp_and_trajectory(np.array([0, 1, 2], dtype=np.int32))


def test_range_midpoint():
    assert range_midpoint({"min": 2.0, "max": 4.0}) == 3.0


def test_build_fruiting_params_uses_measured_geometry_and_fixture_materials():
    ranges = load_ranges(VARIANCE)
    directions = {
        "primary": (1.0, 0.0, 0.0),
        "spur": (0.0, 0.0, -1.0),
        "stem": (0.0, 0.0, -1.0),
    }
    rod_geometry = {
        "primary": {"length_m": 0.31, "radius_m": 0.021},
        "spur": {"length_m": 0.08, "radius_m": 0.009},
        "stem": {"length_m": 0.04, "radius_m": 0.0025},
    }
    params = build_fruiting_params_from_real(
        ranges_path=VARIANCE,
        rod_geometry=rod_geometry,
        directions=directions,
        apple_radius_m=0.055,
    )
    assert params.topology == "t_junction"
    assert params.spur_attach_fraction == 0.5
    assert params.secondary is None
    assert params.primary is not None and params.spur is not None and params.stem is not None
    assert params.primary.length == 0.31
    assert params.primary.radius == 0.021
    assert params.primary.num_segments == int(
        round(range_midpoint(ranges["primary"]["num_segments"]))
    )
    assert params.apple_radius == 0.055
    assert params.primary.density == range_midpoint(ranges["primary"]["density"])
    assert params.primary.flexural_modulus_pa == range_midpoint(
        ranges["primary"]["flexural_modulus_pa"]
    )
    assert params.spur_surface_offset is True


def test_build_fruiting_params_uses_beam_ea_over_l_for_stretch():
    """Real converter derives stretch from axial youngs_modulus_pa (beam EA/L)."""
    import math

    ranges = load_ranges(VARIANCE)
    directions = {
        "primary": (1.0, 0.0, 0.0),
        "spur": (0.0, 0.0, -1.0),
        "stem": (0.0, 0.0, -1.0),
    }
    rod_geometry = {
        "primary": {"length_m": 0.827, "radius_m": 0.0125, "density_kg_m3": 660.0},
        "spur": {"length_m": 0.12, "radius_m": 0.0025, "density_kg_m3": 1200.0},
        "stem": {"length_m": 0.005, "radius_m": 0.0005, "density_kg_m3": 1000.0},
    }
    params = build_fruiting_params_from_real(
        ranges_path=VARIANCE,
        rod_geometry=rod_geometry,
        directions=directions,
        apple_radius_m=0.04,
        apple_density_kg_m3=650.0,
        use_parts_density=True,
    )
    assert params.primary is not None and params.spur is not None and params.stem is not None
    for name, rod in (
        ("primary", params.primary),
        ("spur", params.spur),
        ("stem", params.stem),
    ):
        a = math.pi * float(rod.radius) ** 2
        l_seg = float(rod.length) / int(rod.num_segments)
        k_beam = float(rod.youngs_modulus_pa) * a / l_seg
        assert rod.stretch_stiffness == pytest.approx(k_beam, rel=1e-9)


def test_build_fruiting_params_honors_spur_attach_fraction_from_fixture(tmp_path: Path):
    import copy
    import json

    custom = copy.deepcopy(json.loads(VARIANCE.read_text()))
    # Canonical key matches sample_params / _spur_attach_fraction_from_ranges (top-level).
    custom["spur_attach_fraction"] = 0.4
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps(custom))
    params = build_fruiting_params_from_real(
        ranges_path=path,
        rod_geometry={
            "primary": {"length_m": 0.31, "radius_m": 0.021},
            "spur": {"length_m": 0.08, "radius_m": 0.009},
            "stem": {"length_m": 0.04, "radius_m": 0.0025},
        },
        directions={
            "primary": (1.0, 0.0, 0.0),
            "spur": (0.0, 0.0, -1.0),
            "stem": (0.0, 0.0, -1.0),
        },
        apple_radius_m=0.055,
    )
    assert params.spur_attach_fraction == pytest.approx(0.4)


def test_build_fruiting_params_honors_spur_surface_offset_fixture_flag(tmp_path: Path):
    import copy
    import json

    custom = copy.deepcopy(json.loads(VARIANCE.read_text()))
    custom["spur_surface_offset"] = False
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps(custom))
    params = build_fruiting_params_from_real(
        ranges_path=path,
        rod_geometry={
            "primary": {"length_m": 0.31, "radius_m": 0.021},
            "spur": {"length_m": 0.08, "radius_m": 0.009},
            "stem": {"length_m": 0.04, "radius_m": 0.0025},
        },
        directions={
            "primary": (1.0, 0.0, 0.0),
            "spur": (0.0, 0.0, -1.0),
            "stem": (0.0, 0.0, -1.0),
        },
        apple_radius_m=0.055,
    )
    assert params.spur_surface_offset is False


def _identity_pose_4x4(pos: list[float]) -> list[float]:
    x, y, z = pos
    return [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0]


_TAG_POSE_COLUMNS = ("branch_pose_4x4", "spur_pose_4x4", "apple_pose_4x4")


def _skip_unless_tag_poses(src: Path) -> None:
    names = set(pq.read_schema(src).names)
    missing = [c for c in _TAG_POSE_COLUMNS if c not in names]
    if missing:
        pytest.skip(f"{src} missing tag pose columns {missing}")

_WRENCH_EXPORT_KW = dict(
    action=[1.0, -2.0, -3.0, -0.5, 0.1, -0.2],
    action_semantics=(
        "per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz] "
        "computed from the current pose error and velocity"
    ),
    action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
    target_pose_4x4=_identity_pose_4x4([0.1, 0.2, 0.3]),
    controller_gains={
        "task_prop_gains": [100.0, 100.0, 100.0, 30.0, 30.0, 30.0],
        "task_deriv_gains": [17.5, 17.5, 17.5, 9.5, 9.5, 9.5],
    },
)


def _write_synthetic_real(
    path: Path,
    *,
    action: list[float] | None = None,
    action_semantics: str | None = None,
    action_order: list[str] | None = None,
    target_pose_4x4: list[float] | None = None,
    controller_gains: dict | None = None,
    camera_to_base_4x4: list[list[float]] | None = None,
    tcp_pose_4x4: list[float] | None = None,
    ft_wrist: list[float] | None = None,
    ft_wrist_raw: list[float] | None = None,
    skip_tcp_pose_4x4: bool = False,
    hold_index: int | None = None,
    hold_number: list[float] | None = None,
    hold_index_frames: list[int] | None = None,
    include_tag_poses: bool = True,
    tag_pose_columns: tuple[str, ...] | None = None,
    include_woody_part_columns: bool = False,
    packed_woody_start: list[float] | None = None,
    packed_woody_end: list[float] | None = None,
    n_rows: int = 2,
    dump_control_hz: float | None = None,
    direction_index: int | None = None,
    base_offset_xyz: list[float] | None = None,
    lengthened_base_offset_xyz: list[float] | None = None,
    phase_frames: list[int] | None = None,
    ft_wrist_frames: list[list[float]] | None = None,
    ft_wrist_raw_frames: list[list[float]] | None = None,
    tcp_velocity_frames: list[list[float]] | None = None,
    tcp_pos_frames: list[list[float]] | None = None,
    post_grasp_apple_offset_xyz: list[float] | None = None,
) -> None:
    """Minimal real-episode-shaped parquet for native pre/post → batched meta."""
    branch = [0.0, 1.0, 0.6]
    spur = [0.0, 1.0, 0.5]
    apple_pos = [0.0, 0.95, 0.38]
    tcp_pos = [0.0, 0.9, 0.4]
    snap_woody_start = branch + branch + spur
    snap_woody_end = spur + apple_pos + apple_pos
    woody_start = packed_woody_start if packed_woody_start is not None else snap_woody_start
    woody_end = packed_woody_end if packed_woody_end is not None else snap_woody_end
    joint = [0.1 * j for j in range(7)]
    base_row: dict = {
        "step_idx": 0,
        "joint_pos": joint,
        "tcp_pos": tcp_pos,
        "apple_pos": apple_pos,
        "excitation_direction": [0.0, -1.0, 0.0],
        "tcp_velocity": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ft_wrist": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    if include_woody_part_columns:
        base_row["woody_part_start_pos"] = list(woody_start)
        base_row["woody_part_end_pos"] = list(woody_end)
    if include_tag_poses:
        pose_cols = tag_pose_columns if tag_pose_columns is not None else _TAG_POSE_COLUMNS
        if "branch_pose_4x4" in pose_cols:
            base_row["branch_pose_4x4"] = _identity_pose_4x4(branch)
        if "spur_pose_4x4" in pose_cols:
            base_row["spur_pose_4x4"] = _identity_pose_4x4(spur)
        if "apple_pose_4x4" in pose_cols:
            base_row["apple_pose_4x4"] = _identity_pose_4x4(apple_pos)
    if action is not None:
        base_row["action"] = list(action)
    if target_pose_4x4 is not None:
        base_row["target_pose_4x4"] = list(target_pose_4x4)
    if tcp_pose_4x4 is not None:
        base_row["tcp_pose_4x4"] = list(tcp_pose_4x4)
    elif target_pose_4x4 is not None and not skip_tcp_pose_4x4:
        base_row["tcp_pose_4x4"] = _identity_pose_4x4(tcp_pos)
    if ft_wrist is not None:
        base_row["ft_wrist"] = list(ft_wrist)
    if ft_wrist_raw is not None:
        base_row["ft_wrist_raw"] = list(ft_wrist_raw)
    if hold_index is not None:
        base_row["hold_index"] = int(hold_index)
    if hold_number is not None:
        base_row["hold_number"] = list(hold_number)
    if ft_wrist_frames is not None:
        n_rows = len(ft_wrist_frames)
    if hold_index_frames is not None:
        n_rows = len(hold_index_frames)
    if tcp_pos_frames is not None:
        n_rows = len(tcp_pos_frames)
    if n_rows < 1:
        raise ValueError("n_rows must be positive")
    rows: list[dict] = []
    for i in range(n_rows):
        row = dict(base_row)
        row["step_idx"] = i
        if ft_wrist_frames is not None:
            row["ft_wrist"] = list(ft_wrist_frames[i])
        if ft_wrist_raw_frames is not None:
            row["ft_wrist_raw"] = list(ft_wrist_raw_frames[i])
        if tcp_velocity_frames is not None:
            row["tcp_velocity"] = list(tcp_velocity_frames[i])
        if tcp_pos_frames is not None:
            row["tcp_pos"] = list(tcp_pos_frames[i])
        if phase_frames is not None:
            row["phase"] = int(phase_frames[i])
        if hold_index_frames is not None:
            row["hold_index"] = int(hold_index_frames[i])
        rows.append(row)
    table = pa.Table.from_pylist(rows)
    snap = {
        "woody_part_start_pos": snap_woody_start,
        "woody_part_end_pos": snap_woody_end,
        "woody_bending_angles": [0.0, 0.0, 0.0],
        "apple_pos": apple_pos,
        "apple_pose_4x4": _identity_pose_4x4(apple_pos),
    }
    dump: dict = {
        "control_hz": 15.0 if dump_control_hz is None else float(dump_control_hz),
        "episode_id": "synthetic-real-ep",
    }
    if action_semantics is not None:
        dump["action_semantics"] = action_semantics
    if controller_gains is not None:
        dump["controller_gains"] = dict(controller_gains)
    dataset_metadata: dict = {
        "episode_id": "synthetic-real-ep",
        "topology": {
            "junction_names": ["Branch", "Spur", "Apple"],
            "shared_endpoints": True,
            "n_woody_parts": 3,
        },
        "pre_grasp_geometry": {
            "parts": {
                "primary": {
                    "length_m": 0.31,
                    "radius_m": 0.021,
                    "density_kg_m3": 750.0,
                },
                "spur": {
                    "length_m": 0.10,
                    "radius_m": 0.009,
                    "density_kg_m3": 750.0,
                },
                "stem": {
                    "length_m": 0.065,
                    "radius_m": 0.0025,
                    "density_kg_m3": 750.0,
                },
                "apple": {
                    "length_m": 0.11,
                    "radius_m": 0.055,
                    "density_kg_m3": 500.0,
                },
            },
            "rest_snapshot_during_run": snap,
        },
        "post_grasp_geometry": {
            "tcp_pos": tcp_pos,
            "tcp_pose_4x4": _identity_pose_4x4(tcp_pos),
            "snapshot": {
                "apple_pos": apple_pos,
                "apple_pose_4x4": _identity_pose_4x4(apple_pos),
            },
        },
        "dump": dump,
    }
    if action_order is not None:
        dataset_metadata["field_layout"] = {
            "action": {
                "dim": 6,
                "order": list(action_order),
                "description": action_semantics or "action",
            }
        }
    if direction_index is not None:
        dump["direction_index"] = int(direction_index)
    if base_offset_xyz is not None:
        off = np.asarray(base_offset_xyz, dtype=np.float64).reshape(3)
        snap_woody_start_arr = np.asarray(snap_woody_start, dtype=np.float64).reshape(9)
        snap_woody_start_arr[0:3] = snap_woody_start_arr[0:3] + off
        snap_woody_start = snap_woody_start_arr.tolist()
        snap["woody_part_start_pos"] = snap_woody_start
        dataset_metadata["pre_grasp_geometry"]["rest_snapshot_during_run"] = snap
    if lengthened_base_offset_xyz is not None:
        off = np.asarray(lengthened_base_offset_xyz, dtype=np.float64).reshape(3)
        len_start = np.asarray(snap["woody_part_start_pos"], dtype=np.float64).reshape(9).copy()
        len_end = np.asarray(snap["woody_part_end_pos"], dtype=np.float64).reshape(9).copy()
        len_start[0:3] = len_start[0:3] + off
        # Keep spur chord parallel: shift spur end and stem starts by the same T offset.
        len_end[0:3] = len_end[0:3] + off
        len_start[6:9] = len_start[6:9] + off
        len_apple = np.asarray(snap["apple_pos"], dtype=np.float64) + off
        dataset_metadata["pre_grasp_geometry"]["lengthened_snapshot"] = {
            "woody_part_start_pos": len_start.tolist(),
            "woody_part_end_pos": len_end.tolist(),
            "woody_bending_angles": [0.0, 0.0, 0.0],
            "apple_pos": len_apple.tolist(),
            "apple_pose_4x4": _identity_pose_4x4(len_apple.tolist()),
        }
    if post_grasp_apple_offset_xyz is not None:
        moved = (
            np.asarray(apple_pos, dtype=np.float64)
            + np.asarray(post_grasp_apple_offset_xyz, dtype=np.float64)
        ).tolist()
        dataset_metadata["post_grasp_geometry"]["snapshot"] = {
            "apple_pos": moved,
            "apple_pose_4x4": _identity_pose_4x4(moved),
        }
    if camera_to_base_4x4 is not None:
        dataset_metadata["camera_to_base_4x4_used"] = camera_to_base_4x4
    meta = {b"dataset_metadata": json.dumps(dataset_metadata).encode("utf-8")}
    pq.write_table(table.replace_schema_metadata(meta), path)


def test_camera_to_base_4x4_from_dataset_metadata_prefers_used():
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        camera_to_base_4x4_from_dataset_metadata,
    )

    used = [
        [1.0, 0.0, 0.0, 0.1],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.3],
        [0.0, 0.0, 0.0, 1.0],
    ]
    snap = [
        [1.0, 0.0, 0.0, 9.0],
        [0.0, 1.0, 0.0, 9.0],
        [0.0, 0.0, 1.0, 9.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    got = camera_to_base_4x4_from_dataset_metadata(
        {
            "camera_to_base_4x4_used": used,
            "pre_grasp_geometry": {
                "settled_snapshot": {"camera_to_base_4x4": snap},
            },
        }
    )
    assert got == used


def test_camera_to_base_4x4_from_dataset_metadata_falls_back_to_snapshot():
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        camera_to_base_4x4_from_dataset_metadata,
    )

    snap = [
        [1.0, 0.0, 0.0, 9.0],
        [0.0, 1.0, 0.0, 9.0],
        [0.0, 0.0, 1.0, 9.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    got = camera_to_base_4x4_from_dataset_metadata(
        {"pre_grasp_geometry": {"settled_snapshot": {"camera_to_base_4x4": snap}}}
    )
    assert got == snap


def test_build_episode_metadata_copies_camera_to_base_4x4(tmp_path: Path):
    path = tmp_path / "real.parquet"
    T = [
        [1.0, 0.0, 0.0, -0.3],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]
    _write_synthetic_real(path, camera_to_base_4x4=T)
    meta = build_episode_metadata_from_real(path, fixture_path=VARIANCE)
    assert meta["camera_to_base_4x4"] == T


def test_export_persists_camera_to_base_4x4_in_episode_parquet(tmp_path: Path):
    """EPISODE_METADATA_KEYS must allowlist camera_to_base_4x4 or save drops it."""
    from apple_pick_sim.system_id import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    path = tmp_path / "real.parquet"
    T = [
        [1.0, 0.0, 0.0, -0.3],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, 0.4],
        [0.0, 0.0, 0.0, 1.0],
    ]
    _write_synthetic_real(
        path,
        camera_to_base_4x4=T,
        action=[0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        action_semantics="EE twist",
        action_order=["vx", "vy", "vz", "wx", "wy", "wz"],
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        path, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    loaded = BatchedSysIdDataset(out).load_episode_metadata(0, 0)
    assert loaded.get("camera_to_base_4x4") == T


def test_build_episode_metadata_from_real(tmp_path: Path):
    path = tmp_path / "real.parquet"
    _write_synthetic_real(path)

    from apple_pick_sim.fruiting_system.params import fruiting_params_to_dict, params_fingerprint
    from apple_pick_sim.system_id.real_post_grasp_plan import post_grasp_plan_from_metadata
    from apple_pick_sim.system_id.real_pre_grasp_params import (
        fruiting_params_from_pre_grasp_parquet,
        load_dataset_metadata,
    )

    params, base_pos, diagnostics = fruiting_params_from_pre_grasp_parquet(
        path, fixture_path=VARIANCE
    )
    plan = post_grasp_plan_from_metadata(
        load_dataset_metadata(path),
        apple_radius_m=float(params.apple_radius),
        emit_warnings=False,
    )
    meta = build_episode_metadata_from_real(path, fixture_path=VARIANCE)

    assert meta["structure_idx"] == 0
    assert meta["direction_idx"] == 0
    assert meta["env_idx"] == 0
    assert meta["excitation_type"] == "quasi_static"
    assert meta["control_hz"] == 15.0
    assert meta["n_woody_parts"] == 2
    assert meta["junction_names"] == list(CMA_WOODY_JUNCTIONS)
    assert meta["episode_id"] == "synthetic-real-ep"
    assert meta["fixture_path"] == str(VARIANCE.resolve())
    assert meta["pull_direction"] == [0.0, -1.0, 0.0]
    assert meta["fruiting_system_params"] == fruiting_params_to_dict(params)
    assert meta["params_fingerprint"] == params_fingerprint(params)
    expected_base = raise_fruiting_base_pos_for_sag(
        base_pos, apple_mass_kg=float(diagnostics["apple_mass_kg"])
    )
    np.testing.assert_allclose(meta["fruiting_base_pos"], list(expected_base), atol=1e-9)
    assert meta["fruiting_base_pos"][2] == pytest.approx(base_pos[2] + SAG_BASE_Z_HEAVY_M)
    np.testing.assert_allclose(meta["initial_tcp_pos"], list(plan.tcp_pos), atol=1e-9)
    _assert_quat_close(meta["initial_tcp_quat"], plan.tcp_quat_xyzw)
    np.testing.assert_allclose(
        meta["initial_apple_pos"], list(plan.apple_pos_welded), atol=1e-9
    )
    _assert_quat_close(meta["initial_apple_quat"], plan.apple_quat_xyzw)
    assert meta["weld_reference_pos"] == meta["initial_apple_pos"]
    assert meta["weld_reference_quat"] == meta["initial_apple_quat"]
    np.testing.assert_allclose(
        meta["weld_direction"], list(plan.weld_direction), atol=1e-9
    )
    assert meta["apple_radius"] == pytest.approx(float(params.apple_radius))
    assert meta["rod_radii"] == {
        "primary": float(params.primary.radius),
        "spur": float(params.spur.radius),
        "stem": float(params.stem.radius),
    }
    assert meta["initial_robot_joint_q"] == [0.1 * j for j in range(7)]
    assert meta["fruiting_system_params"]["schema"] == "fruiting_system_params_v3"
    assert "flexural_modulus_pa" in meta["fruiting_system_params"]["primary"]
    assert "youngs_modulus_pa" in meta["fruiting_system_params"]["primary"]
    assert meta["fruiting_system_params"]["topology"] == "t_junction"


def test_build_episode_metadata_raises_lengthened_base_then_sag_lift(tmp_path: Path):
    """Native base from lengthened_snapshot; convert still applies mass-gated sag lift."""
    path = tmp_path / "real_lengthened.parquet"
    _write_synthetic_real(path, lengthened_base_offset_xyz=[0.0, 0.0, 0.016])

    from apple_pick_sim.system_id.real_pre_grasp_params import (
        fruiting_params_from_pre_grasp_parquet,
    )

    params, base_pos, diagnostics = fruiting_params_from_pre_grasp_parquet(
        path, fixture_path=VARIANCE
    )
    assert diagnostics["fruiting_base_pos_snapshot"] == "lengthened_snapshot"
    # Rest T is z=0.6; lengthened +16 mm before centerline (primary r=0.021 along −Z for hang).
    assert base_pos[2] == pytest.approx(0.6 + 0.016 + float(params.primary.radius), abs=1e-9)

    meta = build_episode_metadata_from_real(path, fixture_path=VARIANCE)
    expected = raise_fruiting_base_pos_for_sag(
        base_pos, apple_mass_kg=float(diagnostics["apple_mass_kg"])
    )
    np.testing.assert_allclose(meta["fruiting_base_pos"], list(expected), atol=1e-9)
    assert meta["fruiting_base_pos"][2] == pytest.approx(base_pos[2] + SAG_BASE_Z_HEAVY_M)


def test_scalar_hold_number_prefers_hold_index_over_onehot():
    from apple_pick_sim.system_id.real_to_batched_sysid import _scalar_hold_number

    assert _scalar_hold_number([0.0, 0.0, 1.0, 0.0], hold_index=2) == 2
    assert _scalar_hold_number([0.0, 1.0, 0.0, 0.0], hold_index=None) == 1
    assert _scalar_hold_number(None, hold_index=0) == 0
    assert _scalar_hold_number(None, hold_index=None) == -1


def test_export_hold_number_is_scalar(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "hold_scalar.parquet"
    _write_synthetic_real(
        src,
        hold_index=1,
        hold_number=[0.0, 1.0, 0.0, 0.0],
        action=[0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        action_semantics="EE twist",
        action_order=["vx", "vy", "vz", "wx", "wy", "wz"],
    )
    out = tmp_path / "batched_hold"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        inject_rest_hold=False,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    hn = arrays["hold_number"]
    assert hn.dtype == np.int32
    assert hn.shape == (2,)
    np.testing.assert_array_equal(hn, np.array([1, 1], dtype=np.int32))


def test_export_writes_two_woody_starts_and_no_ends(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )
    from apple_pick_sim.system_id.trajectory_store import woody_end_column, woody_start_column

    target = _identity_pose_4x4([0.1, 0.2, 0.3])
    kp = [100.0, 100.0, 100.0, 30.0, 30.0, 30.0]
    kd = [17.5, 17.5, 17.5, 9.5, 9.5, 9.5]
    src = tmp_path / "woody_export.parquet"
    _write_synthetic_real(
        src,
        action=[1.0, -2.0, -3.0, -0.5, 0.1, -0.2],
        action_semantics=(
            "per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz] "
            "computed from the current pose error and velocity"
        ),
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=target,
        controller_gains={"task_prop_gains": kp, "task_deriv_gains": kd},
    )
    out = tmp_path / "batched_woody"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    meta = ds.load_episode_metadata(0, 0)
    assert meta["junction_names"] == list(CMA_WOODY_JUNCTIONS)
    assert meta["n_woody_parts"] == 2

    table = ds.load_episode_frames(0, 0)
    col_names = set(table.column_names)
    assert woody_start_column("primary_spur") in col_names
    assert woody_start_column("spur_stem") in col_names
    assert woody_end_column("primary_spur") not in col_names
    assert woody_end_column("spur_stem") not in col_names
    assert woody_start_column("stem_apple") not in col_names
    assert woody_start_column("support") not in col_names

    arrays = ds.load_episode_obs_arrays(0, 0)
    assert set(arrays["woody_part_start_pos"]) == set(CMA_WOODY_JUNCTIONS)
    assert arrays["woody_part_end_pos"] == {}
    np.testing.assert_allclose(
        arrays["apple_pos"][0], [0.0, 0.95, 0.38], atol=1e-6
    )
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["primary_spur"][0], [0.0, 1.0, 0.6], atol=1e-6
    )
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["spur_stem"][0], [0.0, 1.0, 0.5], atol=1e-6
    )


def _export_wrench(tmp_path: Path, name: str, **extra):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / f"{name}.parquet"
    _write_synthetic_real(src, **_WRENCH_EXPORT_KW, **extra)
    out = tmp_path / f"{name}_out"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    return src, out


def test_export_tag_poses_without_woody_part_columns(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset

    _src, out = _export_wrench(tmp_path, "poses_only")
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["primary_spur"][0], [0.0, 1.0, 0.6], atol=1e-6
    )
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["spur_stem"][0], [0.0, 1.0, 0.5], atol=1e-6
    )
    np.testing.assert_allclose(arrays["apple_pos"][0], [0.0, 0.95, 0.38], atol=1e-6)


def test_export_ignores_woody_part_columns_when_tag_poses_present(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset

    _src, out = _export_wrench(
        tmp_path,
        "ignore_pack",
        include_woody_part_columns=True,
        packed_woody_start=[9.0] * 9,
        packed_woody_end=[8.0] * 9,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["primary_spur"][0], [0.0, 1.0, 0.6], atol=1e-6
    )
    np.testing.assert_allclose(
        arrays["woody_part_start_pos"]["spur_stem"][0], [0.0, 1.0, 0.5], atol=1e-6
    )
    np.testing.assert_allclose(arrays["apple_pos"][0], [0.0, 0.95, 0.38], atol=1e-6)


def test_export_missing_tag_poses_raises(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "no_poses.parquet"
    _write_synthetic_real(
        src,
        **_WRENCH_EXPORT_KW,
        include_tag_poses=False,
        include_woody_part_columns=True,
    )
    with pytest.raises(ValueError, match="branch_pose_4x4"):
        export_real_episode_to_batched_dataset(
            src, fixture_path=VARIANCE, output_dir=tmp_path / "out", overwrite=True
        )


def test_export_partial_tag_poses_raises(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "partial_poses.parquet"
    _write_synthetic_real(
        src,
        **_WRENCH_EXPORT_KW,
        tag_pose_columns=("spur_pose_4x4",),
    )
    with pytest.raises(ValueError, match="branch_pose_4x4"):
        export_real_episode_to_batched_dataset(
            src, fixture_path=VARIANCE, output_dir=tmp_path / "out", overwrite=True
        )


def test_export_s01_d01_spur_stem_differs_from_primary_spur(tmp_path: Path):
    """Real s01: skip unless tag poses exist; spur and branch translations must differ."""
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = Path("robot_replay/new_data/s01-d01.parquet")
    if not src.is_file():
        pytest.skip("missing robot_replay/new_data/s01-d01.parquet")
    _skip_unless_tag_poses(src)

    out = tmp_path / "batched_s01"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    primary = arrays["woody_part_start_pos"]["primary_spur"]
    spur = arrays["woody_part_start_pos"]["spur_stem"]
    assert float(np.max(np.linalg.norm(primary - spur, axis=1))) > 0.05


def test_export_real_to_batched_dataset_loads(tmp_path: Path):
    """Exported wrench-semantics dataset packs 19D vic_pose actions."""
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = Path("robot_replay/s02-d00.parquet")
    if not src.is_file():
        pytest.skip("missing robot_replay/s02-d00.parquet")
    _skip_unless_tag_poses(src)

    out = tmp_path / "batched_real"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    assert ds.manifest["schema_version"] == "batched_sysid_v1"
    assert len(ds.episode_entries()) == 1
    meta = ds.load_episode_metadata(0, 0)
    assert "fruiting_system_params" in meta
    assert isinstance(meta["fruiting_system_params"], str)
    assert meta["junction_names"] == list(CMA_WOODY_JUNCTIONS)
    assert meta.get("action_dim") == 19
    assert meta.get("action_layout") == "vic_pose_v1"
    from apple_pick_sim.system_id.batched_digital_twin_init import true_params_for_structure

    true_params = true_params_for_structure(ds, 0)
    assert true_params.apple_radius is not None
    arrays = ds.load_episode_obs_arrays(0, 0)
    assert arrays["action"].shape[1] == 19
    assert float(np.linalg.norm(arrays["action"][:, :3], axis=1).max()) > 0.0
    assert arrays["tcp_pos"].shape[1] == 3
    assert arrays["tcp_pos"].shape[0] == arrays["action"].shape[0]
    assert ds.manifest["collection"]["seed"] == 0
    assert ds.manifest["collection"].get("action_dim") == 19


def test_export_s00_packs_vic_pose_from_target_pose(tmp_path: Path):
    """Pose-wrench logs without a usable ``action`` column still export via target_pose_4x4."""
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = Path("robot_replay/s00-d00.parquet")
    if not src.is_file():
        pytest.skip("missing robot_replay/s00-d00.parquet")
    _skip_unless_tag_poses(src)

    out = tmp_path / "batched_s00_vic_pose"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    meta = ds.load_episode_metadata(0, 0)
    assert meta.get("action_layout") == "vic_pose_v1"
    assert meta.get("action_dim") == 19
    arrays = ds.load_episode_obs_arrays(0, 0)
    assert arrays["action"].shape[1] == 19
    assert float(np.linalg.norm(arrays["action"][:, :3], axis=1).max()) > 0.0


def test_detects_pose_control_wrench_action_semantics():
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        is_pose_control_wrench_semantics,
        real_action_semantics_label,
    )

    dm = {
        "dump": {
            "action_semantics": (
                "per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz] "
                "computed from the current pose error and velocity"
            )
        },
        "field_layout": {
            "action": {
                "order": ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
                "description": "per-frame pose-control wrench",
            }
        },
    }
    label = real_action_semantics_label(dm)
    assert label is not None
    assert "wrench" in label.lower()
    assert is_pose_control_wrench_semantics(dm) is True
    assert is_pose_control_wrench_semantics({"dump": {"action_semantics": "EE twist"}}) is False
    assert is_pose_control_wrench_semantics({}) is False


def test_real_pose_control_gains_reads_task_gains():
    from apple_pick_sim.system_id.real_to_batched_sysid import real_pose_control_gains

    kp, kd = real_pose_control_gains(
        {
            "dump": {
                "controller_gains": {
                    "task_prop_gains": [100.0, 100.0, 100.0, 30.0, 30.0, 30.0],
                    "task_deriv_gains": [17.5, 17.5, 17.5, 9.5, 9.5, 9.5],
                }
            }
        }
    )
    assert kp == [100.0, 100.0, 100.0, 30.0, 30.0, 30.0]
    assert kd == [17.5, 17.5, 17.5, 9.5, 9.5, 9.5]


def test_real_pose_control_gains_raises_when_missing():
    from apple_pick_sim.system_id.real_to_batched_sysid import real_pose_control_gains

    with pytest.raises(ValueError, match="controller_gains"):
        real_pose_control_gains({"dump": {}})


def test_real_pose_control_gains_raises_on_wrong_length():
    from apple_pick_sim.system_id.real_to_batched_sysid import real_pose_control_gains

    with pytest.raises(ValueError, match="task_prop_gains"):
        real_pose_control_gains(
            {
                "dump": {
                    "controller_gains": {
                        "task_prop_gains": [1.0, 2.0, 3.0],
                        "task_deriv_gains": [1.0] * 6,
                    }
                }
            }
        )


def test_export_packs_wrench_semantics_into_19d_vic_pose_action(tmp_path: Path):
    """Wrench-semantics real action is packed as 19D pose+gains, not copied as twist."""
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    target = _identity_pose_4x4([0.1, 0.2, 0.3])
    kp = [100.0, 100.0, 100.0, 30.0, 30.0, 30.0]
    kd = [17.5, 17.5, 17.5, 9.5, 9.5, 9.5]
    src = tmp_path / "wrench_real.parquet"
    _write_synthetic_real(
        src,
        action=[1.0, -2.0, -3.0, -0.5, 0.1, -0.2],
        action_semantics=(
            "per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz] "
            "computed from the current pose error and velocity"
        ),
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=target,
        controller_gains={"task_prop_gains": kp, "task_deriv_gains": kd},
    )
    out = tmp_path / "batched_wrench"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    meta = ds.load_episode_metadata(0, 0)
    assert meta.get("action_dim") == 19
    assert meta.get("action_layout") == "vic_pose_v1"
    assert meta.get("action_compatible_with_vic_twist") is False
    arrays = ds.load_episode_obs_arrays(0, 0)
    assert arrays["action"].shape == (2, 19)
    np.testing.assert_allclose(arrays["action"][0, 0:3], [0.1, 0.2, 0.3], atol=1e-5)
    # Action contract is wxyz; identity rotation → (1,0,0,0).
    np.testing.assert_allclose(arrays["action"][0, 3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(arrays["action"][0, 7:13], kp, atol=1e-5)
    np.testing.assert_allclose(arrays["action"][0, 13:19], kd, atol=1e-5)
    # Must not leave the raw wrench in the action column.
    assert not np.allclose(arrays["action"][0, :6], [1.0, -2.0, -3.0, -0.5, 0.1, -0.2])


def test_export_raises_when_target_pose_4x4_missing_for_wrench_semantics(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "wrench_no_pose.parquet"
    _write_synthetic_real(
        src,
        action=[1.0, -2.0, -3.0, -0.5, 0.1, -0.2],
        action_semantics="per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        controller_gains={
            "task_prop_gains": [100.0] * 6,
            "task_deriv_gains": [10.0] * 6,
        },
    )
    with pytest.raises(ValueError, match="target_pose_4x4"):
        export_real_episode_to_batched_dataset(
            src, fixture_path=VARIANCE, output_dir=tmp_path / "out", overwrite=True
        )


def test_export_raises_when_controller_gains_missing_for_wrench_semantics(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "wrench_no_gains.parquet"
    _write_synthetic_real(
        src,
        action=[1.0, -2.0, -3.0, -0.5, 0.1, -0.2],
        action_semantics="per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=_identity_pose_4x4([0.1, 0.2, 0.3]),
    )
    with pytest.raises(ValueError, match="controller_gains"):
        export_real_episode_to_batched_dataset(
            src, fixture_path=VARIANCE, output_dir=tmp_path / "out", overwrite=True
        )


def test_load_episode_obs_arrays_reads_19d_action_column(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import (
        BatchedEpisodeWriter,
        BatchedSysIdDataset,
        write_manifest,
    )

    ep = tmp_path / "episodes" / "s00_d00.parquet"
    writer = BatchedEpisodeWriter(episode_id="wide-action")
    action19 = np.arange(19, dtype=np.float32)
    obs = {
        "excitation_type": 0,
        "excitation_direction": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "tcp_velocity": np.zeros(6, dtype=np.float32),
        "ft_wrist": np.zeros(6, dtype=np.float32),
        "raw_ft_wrist": np.zeros(6, dtype=np.float32),
        "tcp_pos": np.zeros(3, dtype=np.float32),
        "apple_pos": np.zeros(3, dtype=np.float32),
        "tcp_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "apple_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot_joint_q": np.zeros(7, dtype=np.float32),
        "woody_part_start_pos": {
            "primary_spur": np.zeros(3, dtype=np.float32),
            "spur_stem": np.zeros(3, dtype=np.float32),
            "stem_apple": np.zeros(3, dtype=np.float32),
        },
        "woody_part_end_pos": {
            "primary_spur": np.ones(3, dtype=np.float32),
            "spur_stem": np.ones(3, dtype=np.float32),
            "stem_apple": np.ones(3, dtype=np.float32),
        },
        "woody_part_force": np.zeros(0, dtype=np.float32),
    }
    writer.record_step(
        step_idx=0,
        sim_time=0.0,
        phase="move_out",
        amplitude_m=0.0,
        action=action19,
        obs=obs,
    )
    writer.save(
        ep,
        {
            "schema_version": "batched_sysid_v1",
            "episode_id": "wide-action",
            "structure_idx": 0,
            "direction_idx": 0,
            "env_idx": 0,
            "junction_names": list(SIM_JUNCTION_NAMES),
            "n_woody_parts": 3,
            "action_dim": 19,
            "action_layout": "vic_pose_v1",
        },
    )
    write_manifest(
        tmp_path,
        command_argv=["test"],
        collection={"seed": 0, "num_structures": 1, "num_directions": 1},
        structures=[{"structure_idx": 0, "junction_names": list(SIM_JUNCTION_NAMES)}],
        episodes=[
            {
                "structure_idx": 0,
                "direction_idx": 0,
                "env_idx": 0,
                "filename": "episodes/s00_d00.parquet",
                "episode_id": "wide-action",
                "n_frames": 1,
                "excluded": False,
            }
        ],
        overwrite=True,
    )
    arrays = BatchedSysIdDataset(tmp_path).load_episode_obs_arrays(0, 0)
    assert arrays["action"].shape == (1, 19)
    np.testing.assert_allclose(arrays["action"][0], action19, atol=1e-6)


def test_world_wrench_from_ee_logged_rotates_force_and_torque():
    from apple_pick_sim.system_id.real_to_batched_sysid import world_wrench_from_ee_logged

    # 90° about Z: e1 -> e2
    pose = [
        0.0, -1.0, 0.0, 0.0,
        1.0,  0.0, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.0,  0.0, 0.0, 1.0,
    ]
    ft_ee = np.array([1.0, 0.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float32)
    got = world_wrench_from_ee_logged(ft_ee, pose)
    # R @ e1 = e2; R @ (2 e2) = -2 e1. Do not expect τ → e3.
    np.testing.assert_allclose(got[:3], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(got[3:], [-2.0, 0.0, 0.0], atol=1e-6)


def test_world_wrench_from_ee_logged_does_not_negate():
    from apple_pick_sim.system_id.real_to_batched_sysid import world_wrench_from_ee_logged

    pose = _identity_pose_4x4([0.1, 0.2, 0.3])
    ft_ee = np.array([1.0, -2.0, 3.0, 4.0, -5.0, 6.0], dtype=np.float32)
    got = world_wrench_from_ee_logged(ft_ee, pose)
    np.testing.assert_allclose(got, ft_ee, atol=1e-6)


def test_world_wrench_transport_cancels_base_origin_moment():
    from apple_pick_sim.system_id.real_to_batched_sysid import world_wrench_from_ee_logged

    p = np.array([0.0, 0.7, 0.0], dtype=np.float64)
    pose = _identity_pose_4x4(p.tolist())
    f = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t_about_base = np.cross(p, f)
    ft_ee = np.concatenate([f, t_about_base]).astype(np.float32)
    rotated = world_wrench_from_ee_logged(ft_ee, pose)
    np.testing.assert_allclose(rotated[3:], t_about_base, atol=1e-6)
    transported = world_wrench_from_ee_logged(
        ft_ee, pose, transport_torque_to_tcp=True
    )
    np.testing.assert_allclose(transported[:3], f, atol=1e-6)
    np.testing.assert_allclose(transported[3:], 0.0, atol=1e-6)


def test_export_rotates_ft_wrist_and_requires_tcp_pose(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    rotz90 = [
        0.0, -1.0, 0.0, 0.0,
        1.0,  0.0, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.0,  0.0, 0.0, 1.0,
    ]
    kp = [100.0] * 6
    kd = [10.0] * 6
    target = _identity_pose_4x4([0.1, 0.2, 0.3])
    ft_ee = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    pull = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    src = tmp_path / "rot_ft.parquet"
    _write_synthetic_real(
        src,
        action=[0.0] * 6,
        action_semantics="per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=target,
        controller_gains={"task_prop_gains": kp, "task_deriv_gains": kd},
        tcp_pose_4x4=rotz90,
        ft_wrist=ft_ee,
        ft_wrist_raw=[2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    ft_world = arrays["ft_wrist"][0]
    np.testing.assert_allclose(ft_world[:3], [0.0, 1.0, 0.0], atol=1e-5)
    assert not np.allclose(ft_world[:3], ft_ee[:3])
    F = ft_world[:3]
    cos_fp = float(np.dot(F, pull) / (np.linalg.norm(F) * np.linalg.norm(pull)))
    assert cos_fp < 0.0
    np.testing.assert_allclose(
        arrays["raw_ft_wrist"][0, :3], [0.0, 2.0, 0.0], atol=1e-5
    )

    src_no_tcp = tmp_path / "no_tcp.parquet"
    _write_synthetic_real(
        src_no_tcp,
        action=[0.0] * 6,
        action_semantics="per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=target,
        controller_gains={"task_prop_gains": kp, "task_deriv_gains": kd},
        ft_wrist=ft_ee,
        skip_tcp_pose_4x4=True,
    )
    with pytest.raises(ValueError, match="tcp_pose_4x4"):
        export_real_episode_to_batched_dataset(
            src_no_tcp, fixture_path=VARIANCE, output_dir=tmp_path / "out2", overwrite=True
        )


def test_export_transport_torque_to_tcp_zeroes_pure_lever_arm(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    p = [0.0, 0.7, 0.0]
    pose = _identity_pose_4x4(p)
    ft_ee = [1.0, 0.0, 0.0, 0.0, 0.0, -0.7]
    src = tmp_path / "lever.parquet"
    _write_synthetic_real(
        src,
        action=[0.0] * 6,
        action_semantics="per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        action_order=["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        target_pose_4x4=pose,
        controller_gains={"task_prop_gains": [100.0] * 6, "task_deriv_gains": [10.0] * 6},
        tcp_pose_4x4=pose,
        ft_wrist=ft_ee,
        ft_wrist_raw=ft_ee,
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        transport_torque_to_tcp=True,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    np.testing.assert_allclose(arrays["ft_wrist"][0, :3], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(arrays["ft_wrist"][0, 3:], 0.0, atol=1e-5)


def _assert_quat_close(got, expected, *, atol: float = 1e-9) -> None:
    g = np.asarray(got, dtype=np.float64).reshape(4)
    e = np.asarray(expected, dtype=np.float64).reshape(4)
    assert abs(float(np.dot(g, e))) >= 1.0 - atol


@pytest.mark.parametrize("parquet", [Path("robot_replay/s00-d00.parquet")])
def test_s00_d00_convert_matches_native_pre_post(parquet: Path):
    """Converted metadata must match settle-viewer native pre/post builders."""
    if not parquet.is_file():
        pytest.skip(f"missing {parquet}")

    from apple_pick_sim.fruiting_system.params import fruiting_params_to_dict, params_fingerprint
    from apple_pick_sim.system_id.real_post_grasp_plan import post_grasp_plan_from_metadata
    from apple_pick_sim.system_id.real_pre_grasp_params import (
        fruiting_params_from_pre_grasp_parquet,
        load_dataset_metadata,
    )

    params, base_pos, diagnostics = fruiting_params_from_pre_grasp_parquet(
        parquet, fixture_path=VARIANCE
    )
    dm = load_dataset_metadata(parquet)
    plan = post_grasp_plan_from_metadata(
        dm,
        apple_radius_m=float(params.apple_radius),
        emit_warnings=False,
    )

    meta = build_episode_metadata_from_real(parquet, fixture_path=VARIANCE)

    assert meta["fruiting_system_params"] == fruiting_params_to_dict(params)
    assert meta["params_fingerprint"] == params_fingerprint(params)
    expected_base = raise_fruiting_base_pos_for_sag(
        base_pos, apple_mass_kg=float(diagnostics["apple_mass_kg"])
    )
    np.testing.assert_allclose(meta["fruiting_base_pos"], list(expected_base), atol=1e-9)
    np.testing.assert_allclose(meta["initial_tcp_pos"], list(plan.tcp_pos), atol=1e-9)
    _assert_quat_close(meta["initial_tcp_quat"], plan.tcp_quat_xyzw)
    np.testing.assert_allclose(
        meta["initial_apple_pos"], list(plan.apple_pos_welded), atol=1e-9
    )
    _assert_quat_close(meta["initial_apple_quat"], plan.apple_quat_xyzw)
    np.testing.assert_allclose(
        meta["weld_reference_pos"], list(plan.apple_pos_welded), atol=1e-9
    )
    _assert_quat_close(meta["weld_reference_quat"], plan.apple_quat_xyzw)
    np.testing.assert_allclose(
        meta["weld_direction"], list(plan.weld_direction), atol=1e-9
    )
    assert meta["apple_radius"] == pytest.approx(float(params.apple_radius))
    assert meta["rod_radii"] == {
        "primary": float(params.primary.radius),
        "spur": float(params.spur.radius),
        "stem": float(params.stem.radius),
    }

    table = pq.read_table(parquet)
    joint = table.column("joint_pos")[0].as_py()
    np.testing.assert_allclose(meta["initial_robot_joint_q"], joint, atol=1e-9)
    assert isinstance(meta["control_hz"], float)
    assert meta["control_hz"] > 0.0
    assert str(meta["episode_id"]).strip() != ""


def test_decimation_window_size_1000_to_30():
    from apple_pick_sim.system_id.real_to_batched_sysid import decimation_window_size

    assert decimation_window_size(1000.0, 30.0) == 33
    assert decimation_window_size(15.0, 30.0) == 1


def test_last_sample_indices_take_window_end():
    from apple_pick_sim.system_id.real_to_batched_sysid import last_sample_indices

    np.testing.assert_array_equal(last_sample_indices(99, 33), [32, 65, 98])


def test_block_mean_downsample_length_and_values():
    from apple_pick_sim.system_id.real_to_batched_sysid import block_mean_downsample

    values = np.arange(330, dtype=np.float64).reshape(330, 1)
    got = block_mean_downsample(values, 33)
    assert got.shape == (10, 1)
    np.testing.assert_allclose(got[0, 0], np.mean(np.arange(33)))
    np.testing.assert_allclose(got[-1, 0], np.mean(np.arange(297, 330)))


def test_zero_phase_lowpass_does_not_delay_gaussian_peak():
    from apple_pick_sim.system_id.real_to_batched_sysid import zero_phase_lowpass

    t = np.arange(330, dtype=np.float64) / 1000.0
    mu = 0.165
    signal = np.exp(-0.5 * ((t - mu) / 0.01) ** 2)
    filtered = zero_phase_lowpass(
        signal.reshape(-1, 1), source_hz=1000.0, cutoff_hz=10.0, order=4
    ).reshape(-1)
    assert int(np.argmax(filtered)) == int(np.argmax(signal))


def test_zero_phase_lowpass_with_status_skips_cutoff_at_or_above_nyquist():
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        zero_phase_lowpass_with_status,
    )

    values = np.linspace(0.0, 1.0, 16, dtype=np.float64).reshape(-1, 1)
    filtered, status = zero_phase_lowpass_with_status(
        values, source_hz=15.0, cutoff_hz=10.0, order=4
    )
    np.testing.assert_allclose(filtered, values)
    assert status["applied"] is False
    assert status["skip_reason"] == "cutoff_at_or_above_nyquist"


def _khz_pose_wrench_kw() -> dict:
    return {
        "action": [0.0] * 6,
        "action_semantics": "per-frame pose-control wrench [Fx, Fy, Fz, Tx, Ty, Tz]",
        "action_order": ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        "target_pose_4x4": _identity_pose_4x4([0.1, 0.2, 0.3]),
        "controller_gains": {
            "task_prop_gains": [100.0] * 6,
            "task_deriv_gains": [10.0] * 6,
        },
        "dump_control_hz": 1000.0,
        "n_rows": 330,
        "tcp_pose_4x4": _identity_pose_4x4([0.0, 0.9, 0.4]),
    }


def test_export_does_not_retare_compiled_ft_wrist(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    tared = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    loaded_raw = [9.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    src = tmp_path / "tared.parquet"
    _write_synthetic_real(
        src,
        **_khz_pose_wrench_kw(),
        ft_wrist=tared,
        ft_wrist_raw=loaded_raw,
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    np.testing.assert_allclose(arrays["ft_wrist"][:, :3], [[3.0, 0.0, 0.0]] * 10, atol=0.05)
    np.testing.assert_allclose(arrays["ft_wrist_lpf"][:, :3], [[3.0, 0.0, 0.0]] * 10, atol=0.05)
    assert not np.allclose(arrays["ft_wrist"][:, :3], [[9.0, 0.0, 0.0]] * 10, atol=0.5)


def test_export_decimates_1000hz_to_30hz_and_stamps_filter(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "khz.parquet"
    _write_synthetic_real(src, **_khz_pose_wrench_kw(), ft_wrist=[3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    arrays = ds.load_episode_obs_arrays(0, 0)
    assert arrays["ft_wrist"].shape[0] == 10
    assert arrays["ft_wrist_lpf"].shape == arrays["ft_wrist"].shape
    assert arrays["action"].shape[0] == 10
    assert ds.manifest["collection"]["control_hz"] == pytest.approx(30.0)
    meta = ds.load_episode_metadata(0, 0)
    assert meta["control_hz"] == pytest.approx(30.0)
    assert meta["ft_filter"]["method"] == "butterworth_filtfilt"
    filt = ds.manifest["collection"]["ft_filter"]
    assert filt["method"] == "butterworth_filtfilt"
    assert filt["cutoff_hz"] == pytest.approx(10.0)
    assert filt["order"] == 4
    assert filt["source_hz"] == pytest.approx(1000.0)
    assert filt["target_hz"] == pytest.approx(30.0)
    assert filt["tare"] == "ema_minus_ema"
    assert filt["column"] == "ft_wrist_lpf"
    assert filt["applied"] is True


def test_export_block_mean_recovers_constant_force(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.4, size=(330, 1))
    frames = [[3.0 + float(noise[i, 0]), 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(330)]
    src = tmp_path / "noisy.parquet"
    _write_synthetic_real(src, **_khz_pose_wrench_kw(), ft_wrist_frames=frames)
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    assert arrays["ft_wrist"].shape[0] == 10
    np.testing.assert_allclose(np.median(arrays["ft_wrist"][:, 0]), 3.0, atol=0.08)
    np.testing.assert_allclose(np.median(arrays["ft_wrist_lpf"][:, 0]), 3.0, atol=0.08)


def test_export_zero_phase_pulse_stays_in_source_window(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        block_mean_downsample,
        export_real_episode_to_batched_dataset,
    )

    pulse = np.zeros((330, 6), dtype=np.float64)
    pulse[30:33, 0] = 1.0
    src = tmp_path / "pulse.parquet"
    _write_synthetic_real(
        src,
        **_khz_pose_wrench_kw(),
        ft_wrist_frames=pulse.tolist(),
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        inject_rest_hold=False,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    unfiltered = block_mean_downsample(pulse[:, :1], 33).reshape(-1)
    assert int(np.argmax(np.abs(arrays["ft_wrist"][:, 0]))) == int(np.argmax(unfiltered))
    np.testing.assert_allclose(arrays["ft_wrist"][:, 0], unfiltered, atol=1e-5)
    assert "ft_wrist_lpf" in arrays


def test_export_phase_uses_last_sample_of_window(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )
    from apple_pick_sim.system_id.trajectory_store import PHASE_TO_INT

    phases = [0] * 50 + [1] * 16
    src = tmp_path / "phase.parquet"
    kw = _khz_pose_wrench_kw()
    kw["n_rows"] = 66
    _write_synthetic_real(
        src,
        **kw,
        ft_wrist=[3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        phase_frames=phases,
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        inject_rest_hold=False,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    assert arrays["phase"].shape[0] == 2
    assert int(arrays["phase"][0]) == int(PHASE_TO_INT["move_out"])
    assert int(arrays["phase"][1]) == int(PHASE_TO_INT["hold"])


def test_export_injects_source_frame0_as_rest_hold(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )
    from apple_pick_sim.system_id.trajectory_store import PHASE_TO_INT

    n = 99
    phases = [0] * 33 + [1] * 33 + [1] * 33
    hold_indices = [0] * 66 + [1] * 33
    rest_ft = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    pull_ft = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ft_frames = [rest_ft if i == 0 else pull_ft for i in range(n)]
    rest_tcp = [0.0, 0.9, 0.4]
    later_tcp = [0.01, 0.91, 0.41]
    tcp_frames = [rest_tcp if i == 0 else later_tcp for i in range(n)]
    src = tmp_path / "rest_hold.parquet"
    kw = _khz_pose_wrench_kw()
    kw.pop("n_rows")
    _write_synthetic_real(
        src,
        **kw,
        phase_frames=phases,
        hold_index_frames=hold_indices,
        ft_wrist_frames=ft_frames,
        tcp_pos_frames=tcp_frames,
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    arrays = ds.load_episode_obs_arrays(0, 0)
    meta = ds.load_episode_metadata(0, 0)
    assert arrays["phase"].shape[0] == 3
    assert int(arrays["phase"][0]) == int(PHASE_TO_INT["hold"])
    assert int(arrays["hold_number"][0]) == 0
    assert int(arrays["hold_number"][1]) == 1
    assert int(arrays["hold_number"][2]) == 2
    np.testing.assert_allclose(arrays["tcp_pos"][0], rest_tcp, atol=1e-6)
    np.testing.assert_allclose(arrays["ft_wrist"][0, :3], rest_ft[:3], atol=1e-5)
    assert meta.get("rest_hold_injected") is True


def test_export_no_inject_rest_hold_keeps_frame0_move_out(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )
    from apple_pick_sim.system_id.trajectory_store import PHASE_TO_INT

    n = 66
    phases = [0] * 33 + [1] * 33
    hold_indices = [0] * n
    rest_ft = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    pull_ft = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ft_frames = [rest_ft if i == 0 else pull_ft for i in range(n)]
    src = tmp_path / "no_rest.parquet"
    kw = _khz_pose_wrench_kw()
    kw.pop("n_rows")
    _write_synthetic_real(
        src,
        **kw,
        phase_frames=phases,
        hold_index_frames=hold_indices,
        ft_wrist_frames=ft_frames,
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        inject_rest_hold=False,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    meta = BatchedSysIdDataset(out).load_episode_metadata(0, 0)
    assert int(arrays["phase"][0]) == int(PHASE_TO_INT["move_out"])
    assert int(arrays["hold_number"][0]) == 0
    # First window block-mean includes rest sample at source row 0.
    expected_fx = (0.5 + 3.0 * 32) / 33.0
    np.testing.assert_allclose(arrays["ft_wrist"][0, 0], expected_fx, atol=1e-5)
    assert meta.get("rest_hold_injected") is not True


def test_export_rotates_then_decimates_constant_ee_force(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    rotz90 = [
        0.0, -1.0, 0.0, 0.0,
        1.0,  0.0, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.0,  0.0, 0.0, 1.0,
    ]
    src = tmp_path / "rot_khz.parquet"
    kw = _khz_pose_wrench_kw()
    kw["tcp_pose_4x4"] = rotz90
    _write_synthetic_real(
        src,
        **kw,
        ft_wrist=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ft_wrist_raw=[2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    assert arrays["ft_wrist"].shape[0] == 10
    np.testing.assert_allclose(arrays["ft_wrist"][:, :3], [[0.0, 1.0, 0.0]] * 10, atol=0.05)
    np.testing.assert_allclose(arrays["ft_wrist_lpf"][:, :3], [[0.0, 1.0, 0.0]] * 10, atol=0.05)
    np.testing.assert_allclose(arrays["raw_ft_wrist"][:, :3], [[0.0, 2.0, 0.0]] * 10, atol=0.05)


def test_export_forwards_custom_ft_lpf_hz(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "lpf.parquet"
    _write_synthetic_real(src, **_khz_pose_wrench_kw(), ft_wrist=[3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        control_hz=30.0,
        ft_lpf_hz=8.0,
        ft_lpf_order=2,
    )
    filt = BatchedSysIdDataset(out).manifest["collection"]["ft_filter"]
    assert filt["cutoff_hz"] == pytest.approx(8.0)
    assert filt["order"] == 2
    assert filt["target_hz"] == pytest.approx(30.0)
    assert filt["column"] == "ft_wrist_lpf"


def test_convert_cli_defaults_control_hz_and_lpf():
    import importlib.util

    path = Path("robot_replay/convert_real_to_batched_sysid_metadata.py")
    spec = importlib.util.spec_from_file_location("convert_real_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(["--input", "x.parquet", "--dataset-out", "out"])
    assert args.control_hz == pytest.approx(30.0)
    assert args.ft_lpf_hz == pytest.approx(10.0)
    assert args.ft_lpf_order == 4
    assert args.transport_torque_to_tcp is False
    assert args.no_inject_rest_hold is False
    args_on = mod.build_parser().parse_args(
        ["--input", "x.parquet", "--dataset-out", "out", "--transport-torque-to-tcp"]
    )
    assert args_on.transport_torque_to_tcp is True
    args_no_rest = mod.build_parser().parse_args(
        ["--input", "x.parquet", "--dataset-out", "out", "--no-inject-rest-hold"]
    )
    assert args_no_rest.no_inject_rest_hold is True


def test_export_keeps_unfiltered_ft_wrist_and_writes_lpf_column(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        block_mean_downsample,
        export_real_episode_to_batched_dataset,
        zero_phase_lowpass,
    )

    n = 330
    t = np.arange(n, dtype=np.float64) / 1000.0
    force = 3.0 + 4.0 * np.sin(2.0 * np.pi * 80.0 * t)
    frames = [[float(force[i]), 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(n)]
    src = tmp_path / "lpf_col.parquet"
    _write_synthetic_real(src, **_khz_pose_wrench_kw(), ft_wrist_frames=frames)
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        inject_rest_hold=False,
    )
    arrays = BatchedSysIdDataset(out).load_episode_obs_arrays(0, 0)
    world = np.asarray(frames, dtype=np.float64)
    expected_unfiltered = block_mean_downsample(world, 33)
    expected_lpf = block_mean_downsample(
        zero_phase_lowpass(world, source_hz=1000.0, cutoff_hz=10.0, order=4),
        33,
    )
    np.testing.assert_allclose(arrays["ft_wrist"], expected_unfiltered, atol=1e-5)
    np.testing.assert_allclose(arrays["ft_wrist_lpf"], expected_lpf, atol=1e-5)
    assert not np.allclose(arrays["ft_wrist"], arrays["ft_wrist_lpf"], atol=0.05)


def test_export_15hz_source_stamps_nyquist_skip_and_copies_lpf(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    n = 16
    t = np.arange(n, dtype=np.float64) / 15.0
    force = 3.0 + 4.0 * np.sin(2.0 * np.pi * 5.0 * t)
    frames = [[float(force[i]), 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(n)]
    src = tmp_path / "already_15hz.parquet"
    kw = _khz_pose_wrench_kw()
    kw["dump_control_hz"] = 15.0
    kw.pop("n_rows")
    _write_synthetic_real(src, **kw, ft_wrist_frames=frames)
    out = tmp_path / "batched"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    arrays = ds.load_episode_obs_arrays(0, 0)
    np.testing.assert_allclose(arrays["ft_wrist"], arrays["ft_wrist_lpf"], atol=1e-5)
    filt = ds.manifest["collection"]["ft_filter"]
    assert filt["applied"] is False
    assert filt["skip_reason"] == "cutoff_at_or_above_nyquist"
    assert filt["source_hz"] == pytest.approx(15.0)
    assert filt["column"] == "ft_wrist_lpf"


def _folder_export_action_kw() -> dict:
    return {
        "action": [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        "action_semantics": "EE twist",
        "action_order": ["vx", "vy", "vz", "wx", "wy", "wz"],
    }


def _write_folder_parquet(
    path: Path,
    direction_idx: int,
    *,
    base_offset_xyz: list[float] | None = None,
    hold_index: int | None = None,
    dump_direction_index: int | None = None,
    dump_control_hz: float | None = None,
    n_rows: int = 330,
    post_grasp_apple_offset_xyz: list[float] | None = None,
) -> None:
    kw = _folder_export_action_kw()
    if post_grasp_apple_offset_xyz is not None:
        kw = {**kw, "post_grasp_apple_offset_xyz": post_grasp_apple_offset_xyz}
    if dump_control_hz is not None:
        kw = {**kw, "dump_control_hz": dump_control_hz, "n_rows": n_rows}
    _write_synthetic_real(
        path,
        **kw,
        direction_index=dump_direction_index if dump_direction_index is not None else direction_idx,
        base_offset_xyz=base_offset_xyz,
        hold_index=hold_index,
    )


def test_folder_convert_writes_one_structure_per_direction(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    _write_folder_parquet(src_dir / "s09-d00.parquet", 0)
    _write_folder_parquet(src_dir / "s09-d01.parquet", 1)
    out = tmp_path / "batched"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    collection = ds.manifest["collection"]
    assert collection["num_structures"] == 1
    assert collection["num_directions"] == 2
    assert (out / "episodes/s00_d00.parquet").is_file()
    assert (out / "episodes/s00_d01.parquet").is_file()
    for ep in ds.episode_entries():
        d = int(ep["direction_idx"])
        assert ep["env_idx"] == d
        assert ep["filename"] == f"episodes/s00_d{d:02d}.parquet"
        meta = ds.load_episode_metadata(0, d)
        assert meta["direction_idx"] == d
        assert meta["env_idx"] == d


def test_folder_convert_maps_sparse_direction_numbers(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09_sparse"
    src_dir.mkdir()
    _write_folder_parquet(src_dir / "s09-d03.parquet", 3)
    _write_folder_parquet(src_dir / "s09-d05.parquet", 5)
    out = tmp_path / "batched_sparse"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    assert ds.manifest["collection"]["num_directions"] == 6
    assert len(ds.episode_entries()) == 2
    assert (out / "episodes/s00_d03.parquet").is_file()
    assert (out / "episodes/s00_d05.parquet").is_file()
    for ep in ds.episode_entries():
        assert ep["excluded"] is False
        assert ep["direction_idx"] == ep["env_idx"]


def test_folder_convert_rejects_direction_index_mismatch(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09_mismatch"
    src_dir.mkdir()
    _write_folder_parquet(src_dir / "s09-d00.parquet", 0)
    _write_folder_parquet(
        src_dir / "s09-d01.parquet", 1, dump_direction_index=4
    )
    with pytest.raises(ValueError, match="direction_index"):
        export_real_tree_folder_to_batched_dataset(
            src_dir, fixture_path=VARIANCE, output_dir=tmp_path / "out", overwrite=True
        )


def test_folder_convert_rejects_duplicate_and_empty_inputs(tmp_path: Path):
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    _write_folder_parquet(dup_dir / "s09-d00.parquet", 0)
    _write_folder_parquet(dup_dir / "s09-d000.parquet", 0)
    with pytest.raises(ValueError):
        export_real_tree_folder_to_batched_dataset(
            dup_dir, fixture_path=VARIANCE, output_dir=tmp_path / "out_dup", overwrite=True
        )

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        export_real_tree_folder_to_batched_dataset(
            empty_dir, fixture_path=VARIANCE, output_dir=tmp_path / "out_empty", overwrite=True
        )


def test_folder_convert_ignores_uncompiled_siblings(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09_siblings"
    src_dir.mkdir()
    _write_folder_parquet(src_dir / "s09-d00.parquet", 0)
    _write_synthetic_real(src_dir / "s09-d00_robot.parquet", **_folder_export_action_kw())
    _write_synthetic_real(src_dir / "s09-d00_tracking.parquet", **_folder_export_action_kw())
    (src_dir / "frame.png").write_bytes(b"\x89PNG\r\n")
    out = tmp_path / "batched_one"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    assert len(ds.episode_entries()) == 1
    assert ds.episode_entries()[0]["direction_idx"] == 0


def test_folder_convert_rejects_base_pose_spread(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    spread_dir = tmp_path / "s09_spread"
    spread_dir.mkdir()
    _write_folder_parquet(spread_dir / "s09-d00.parquet", 0)
    _write_folder_parquet(
        spread_dir / "s09-d01.parquet", 1, base_offset_xyz=[0.02, 0.0, 0.0]
    )
    with pytest.raises(ValueError, match="tolerance"):
        export_real_tree_folder_to_batched_dataset(
            spread_dir,
            fixture_path=VARIANCE,
            output_dir=tmp_path / "out_spread",
            overwrite=True,
            base_pos_tolerance_m=5e-3,
        )

    ok_dir = tmp_path / "s09_ok"
    ok_dir.mkdir()
    _write_folder_parquet(ok_dir / "s09-d00.parquet", 0, base_offset_xyz=[-0.001, 0.0, 0.0])
    _write_folder_parquet(ok_dir / "s09-d01.parquet", 1, base_offset_xyz=[0.001, 0.0, 0.0])
    out = tmp_path / "batched_ok"
    export_real_tree_folder_to_batched_dataset(
        ok_dir,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        base_pos_tolerance_m=5e-3,
    )
    ds = BatchedSysIdDataset(out)
    meta0 = ds.load_episode_metadata(0, 0)
    meta1 = ds.load_episode_metadata(0, 1)
    np.testing.assert_allclose(meta0["fruiting_base_pos"], meta1["fruiting_base_pos"], atol=1e-9)
    assert meta0["params_fingerprint"] == meta1["params_fingerprint"]
    assert meta0["fruiting_system_params"] == meta1["fruiting_system_params"]
    mean_x = 0.5 * (float(meta0["fruiting_base_pos"][0]) + float(meta1["fruiting_base_pos"][0]))
    assert abs(float(meta0["fruiting_base_pos"][0]) - mean_x) <= 1e-9


def test_folder_convert_writes_n_holds_sim_config_and_topology_seed(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09_holds"
    src_dir.mkdir()
    _write_folder_parquet(src_dir / "s09-d00.parquet", 0, hold_index=0, dump_control_hz=1000.0)
    _write_folder_parquet(src_dir / "s09-d01.parquet", 1, hold_index=3, dump_control_hz=1000.0)
    out = tmp_path / "batched_holds"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    collection = ds.manifest["collection"]
    assert collection["n_holds"] == 5
    assert "joint_damping_ratio" in collection["sim_config"]
    assert collection["sim_config"]["controller"]["mode"] == "vic_pose"
    assert "topology_seed" in collection
    assert collection["control_hz"] == pytest.approx(30.0)
    max_frames = max(int(ep["n_frames"]) for ep in ds.episode_entries())
    assert collection["max_steps"] == max_frames
    arrays0 = ds.load_episode_obs_arrays(0, 0)
    arrays1 = ds.load_episode_obs_arrays(0, 1)
    assert int(arrays0["hold_number"][0]) == 0
    assert int(arrays1["hold_number"][0]) == 0
    assert int(np.max(arrays0["hold_number"])) == 1
    assert int(np.max(arrays1["hold_number"])) == 4
    assert ds.load_episode_metadata(0, 0).get("rest_hold_injected") is True


def test_single_file_convert_still_writes_s00_d00(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "single.parquet"
    _write_synthetic_real(src, **_folder_export_action_kw())
    out = tmp_path / "batched_single"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    assert (out / "episodes/s00_d00.parquet").is_file()
    assert len(ds.episode_entries()) == 1
    ep = ds.episode_entries()[0]
    assert ep["direction_idx"] == 0
    assert ep["filename"] == "episodes/s00_d00.parquet"
    assert ds.manifest["collection"].get("source_real_parquet")
    assert "source_real_parquets" not in ds.manifest["collection"]
    assert "topology_seed" not in ds.manifest["collection"]
    assert "n_holds" not in ds.manifest["collection"]
    assert "sim_config" not in ds.manifest["collection"]


def test_single_file_convert_ignores_dump_direction_index(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_episode_to_batched_dataset,
    )

    src = tmp_path / "s09-d05.parquet"
    _write_synthetic_real(
        src,
        **_folder_export_action_kw(),
        direction_index=5,
    )
    out = tmp_path / "batched_d05_single"
    export_real_episode_to_batched_dataset(
        src, fixture_path=VARIANCE, output_dir=out, overwrite=True
    )
    ds = BatchedSysIdDataset(out)
    assert (out / "episodes/s00_d00.parquet").is_file()
    meta = ds.load_episode_metadata(0, 0)
    assert meta["direction_idx"] == 0
    assert meta["env_idx"] == 0


def test_convert_cli_input_dir_does_not_require_input():
    import importlib.util

    path = Path("robot_replay/convert_real_to_batched_sysid_metadata.py")
    spec = importlib.util.spec_from_file_location("convert_real_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(
        ["--input-dir", "/tmp/s09", "--dataset-out", "/tmp/out"]
    )
    assert args.input_dir == Path("/tmp/s09")
    args_single = mod.build_parser().parse_args(
        ["--input", "x.parquet", "--dataset-out", "out"]
    )
    assert args_single.input == Path("x.parquet")
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(
            ["--input", "x.parquet", "--input-dir", "/tmp/s09", "--dataset-out", "out"]
        )


def _export_marker_outlier_tree(tmp_path: Path, *, apple_from_tcp: bool):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(
            src_dir / f"s09-d{d:02d}.parquet",
            d,
            # d01's apple marker is 10 mm off; the logged TCP is identical everywhere.
            post_grasp_apple_offset_xyz=[0.0, 0.01, 0.0] if d == 1 else None,
        )
    out = tmp_path / f"batched_{apple_from_tcp}"
    export_real_tree_folder_to_batched_dataset(
        src_dir,
        fixture_path=VARIANCE,
        output_dir=out,
        overwrite=True,
        apple_from_tcp=apple_from_tcp,
    )
    return BatchedSysIdDataset(out)


def test_folder_convert_apple_from_tcp_ignores_marker_outlier(tmp_path: Path):
    from apple_pick_sim.system_id.real_post_grasp_plan import taut_apple_radius_from_tcp
    from apple_pick_sim.system_id.real_to_batched_sysid import DEFAULT_APPLE_STANDOFF_M

    ds = _export_marker_outlier_tree(tmp_path, apple_from_tcp=True)
    c = DEFAULT_APPLE_STANDOFF_M
    # Synthetic tree: TCP (0, 0.9, 0.4) with identity quat (tool z = world z),
    # frame-0 spur tip (0, 1, 0.5), stem 0.065 m.
    r = taut_apple_radius_from_tcp(
        [0.0, 0.9, 0.4], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.5],
        stem_length_m=0.065, standoff_m=c,
    )
    for d in range(3):
        meta = ds.load_episode_metadata(0, d)
        np.testing.assert_allclose(meta["initial_apple_pos"], [0.0, 0.9, 0.4 + r + c], atol=1e-9)
        np.testing.assert_allclose(meta["weld_reference_pos"], meta["initial_apple_pos"])
        np.testing.assert_allclose(meta["initial_apple_quat"], [0.0, 0.0, 0.0, 1.0], atol=1e-9)
        assert meta["apple_radius"] == pytest.approx(r, abs=1e-12)
        params = json.loads(meta["fruiting_system_params"])
        assert params["apple_radius"] == pytest.approx(r, abs=1e-12)
    report = ds.manifest["collection"]["apple_from_tcp"]
    assert report["standoff_m"] == pytest.approx(c)
    assert report["apple_radius_m"] == pytest.approx(r, abs=1e-12)
    assert set(report["apple_radius_by_direction_mm"]) == {"0", "1", "2"}
    assert report["marker_vs_tcp_apple_mm"]["1"] > report["marker_vs_tcp_apple_mm"]["0"]


def test_folder_convert_without_apple_from_tcp_keeps_marker(tmp_path: Path):
    ds = _export_marker_outlier_tree(tmp_path, apple_from_tcp=False)
    meta = ds.load_episode_metadata(0, 1)
    np.testing.assert_allclose(meta["initial_apple_pos"], [0.0, 0.96, 0.38], atol=1e-9)
    assert "apple_from_tcp" not in ds.manifest["collection"]


def test_folder_convert_writes_rest_junction_pos(tmp_path: Path):
    ds = _export_marker_outlier_tree(tmp_path, apple_from_tcp=False)
    for d in range(3):
        meta = ds.load_episode_metadata(0, d)
        np.testing.assert_allclose(meta["rest_junction_pos"], [0.0, 1.0, 0.6], atol=1e-12)


def test_folder_convert_taut_tcp_preset(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_post_grasp_plan import taut_apple_radius_from_tcp
    from apple_pick_sim.system_id.real_pre_grasp_params import load_dataset_metadata
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        GRASP_TRANSPORT_TRANSLATE_ONLY,
        TAUT_TCP_APPLE_STANDOFF_M,
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(
            src_dir / f"s09-d{d:02d}.parquet",
            d,
            post_grasp_apple_offset_xyz=[0.0, 0.01, 0.0] if d == 1 else None,
        )
    out_taut = tmp_path / "taut"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out_taut, overwrite=True, taut_tcp=True
    )
    out_tcp = tmp_path / "tcp"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=out_tcp, overwrite=True, apple_from_tcp=True
    )
    ds = BatchedSysIdDataset(out_taut)
    ds_tcp = BatchedSysIdDataset(out_tcp)

    # Synthetic tree: TCP (0, 0.9, 0.4), identity quat (tool z = world z); during-run
    # T junction (0, 1, 0.6) and spur end (0, 1, 0.5), so the spur chord points -Z.
    parts = load_dataset_metadata(src_dir / "s09-d00.parquet")["pre_grasp_geometry"]["parts"]
    tip = np.array([0.0, 1.0, 0.6]) - float(parts["spur"]["length_m"]) * np.array([0.0, 0.0, 1.0])
    c = TAUT_TCP_APPLE_STANDOFF_M
    r = taut_apple_radius_from_tcp(
        [0.0, 0.9, 0.4], [0.0, 0.0, 0.0, 1.0], tip,
        stem_length_m=float(parts["stem"]["length_m"]) + float(parts["spur"]["radius_m"]),
        standoff_m=c,
    )

    report = ds.manifest["collection"]["apple_from_tcp"]
    assert ds.manifest["collection"]["geometry_mode"] == "taut_tcp"
    assert report["radius_reduce"] == "min"
    assert report["catalog_spur_tip"] is True
    assert report["standoff_m"] == pytest.approx(c)
    assert report["apple_radius_m"] == pytest.approx(r, abs=1e-12)
    assert 1e3 * r == pytest.approx(min(report["apple_radius_by_direction_mm"].values()))
    for d in range(3):
        meta = ds.load_episode_metadata(0, d)
        assert meta["grasp_transport"] == GRASP_TRANSPORT_TRANSLATE_ONLY
        np.testing.assert_allclose(meta["initial_apple_pos"], [0.0, 0.9, 0.4 + r + c], atol=1e-9)
        assert meta["apple_radius"] == pytest.approx(r, abs=1e-12)
        assert "grasp_transport" not in ds_tcp.load_episode_metadata(0, d)
    # Taut base is the during-run T junction without the sag lift: it differs from the
    # lengthened-snapshot base used by --apple-from-tcp.
    base_taut = np.asarray(ds.load_episode_metadata(0, 0)["fruiting_base_pos"])
    base_tcp = np.asarray(ds_tcp.load_episode_metadata(0, 0)["fruiting_base_pos"])
    assert not np.allclose(base_taut, base_tcp, atol=1e-6)


def test_folder_convert_taut_tcp_base_lift_raises_base_z(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(2):
        _write_folder_parquet(src_dir / f"s09-d{d:02d}.parquet", d)
    bases = {}
    for lift in (0.0, 0.007):
        out = tmp_path / f"taut_{lift}"
        export_real_tree_folder_to_batched_dataset(
            src_dir, fixture_path=VARIANCE, output_dir=out, overwrite=True,
            taut_tcp=True, base_lift_m=lift,
        )
        ds = BatchedSysIdDataset(out)
        bases[lift] = np.asarray(ds.load_episode_metadata(0, 0)["fruiting_base_pos"])
        assert ds.manifest["collection"]["apple_from_tcp"]["base_lift_m"] == pytest.approx(lift)
    np.testing.assert_allclose(bases[0.007] - bases[0.0], [0.0, 0.0, 0.007], atol=1e-12)
    with pytest.raises(ValueError, match="requires taut_tcp"):
        export_real_tree_folder_to_batched_dataset(
            src_dir, fixture_path=VARIANCE, output_dir=tmp_path / "x", overwrite=True,
            base_lift_m=0.007,
        )


def _leaning_snap_and_parts(*, manual: bool):
    junction = np.array([0.0, 1.0, 0.6])
    lean = np.array([0.02, 0.04, -0.09])  # marker chord leans ~25 deg off vertical
    snap = {
        "woody_part_start_pos": [*junction, *(junction + lean), *(junction + lean)],
        "woody_part_end_pos": [*(junction + lean), *(junction + lean), *(junction + lean + [0, 0, -0.05])],
        "apple_pos": list(junction + lean + [0, 0, -0.1]),
    }
    parts = {
        "spur": {"length_m": 0.08, "radius_m": 0.0025},
        "stem": {"length_m": 0.015, "radius_m": 0.0009},
    }
    if manual:
        parts["spur"]["manual_spur_angle_deg"] = 90.0
        parts["stem"]["manual_stem_angle_deg"] = 0.0
    return junction, lean, snap, parts


def test_build_spur_tip_follows_chord_without_catalog_angles():
    from apple_pick_sim.system_id.real_pre_grasp_params import build_spur_tip

    junction, lean, snap, parts = _leaning_snap_and_parts(manual=False)
    tip, source = build_spur_tip(snap, parts, primary_dir=(1.0, 0.0, 0.0))
    assert source == "woody_chords"
    np.testing.assert_allclose(tip, junction + 0.08 * lean / np.linalg.norm(lean), atol=1e-12)


def test_build_spur_tip_uses_catalog_angles_like_the_build():
    from apple_pick_sim.system_id.real_pre_grasp_params import (
        build_spur_tip,
        rod_directions_from_manual_catalog_angles,
    )

    junction, _lean, snap, parts = _leaning_snap_and_parts(manual=True)
    tip, source = build_spur_tip(snap, parts, primary_dir=(1.0, 0.0, 0.0))
    spur_dir, _ = rod_directions_from_manual_catalog_angles(
        (1.0, 0.0, 0.0), spur_angle_deg=90.0, stem_angle_deg=0.0
    )
    assert source == "manual_catalog_angles"
    np.testing.assert_allclose(spur_dir, [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(tip, junction + 0.08 * np.asarray(spur_dir), atol=1e-12)


def test_retaut_converted_dataset_resolves_radius_against_built_spur_tip(tmp_path: Path):
    import json as _json

    import pyarrow.parquet as _pq

    from apple_pick_sim.system_id.batched_trajectory_store import (
        BatchedSysIdDataset,
        episode_metadata_to_schema_metadata,
        schema_metadata_to_episode_metadata,
    )
    from apple_pick_sim.system_id.real_post_grasp_plan import (
        apple_pose_at_tcp,
        taut_apple_radius_from_tcp,
    )
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        TAUT_TCP_APPLE_STANDOFF_M,
        export_real_tree_folder_to_batched_dataset,
        retaut_converted_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(src_dir / f"s09-d{d:02d}.parquet", d)
    taut = tmp_path / "taut"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=taut, overwrite=True, taut_tcp=True
    )
    before = BatchedSysIdDataset(taut)
    f0 = before.load_episode_metadata(0, 0)["fruiting_system_params"]
    f0 = _json.loads(f0) if isinstance(f0, str) else f0
    mass = 4.0 / 3.0 * np.pi * f0["apple_radius"] ** 3 * f0["apple_density"]

    # Same geometry: re-solving against the built tip reproduces the converter radius.
    same = tmp_path / "same"
    report = retaut_converted_dataset(taut, same)
    assert report["apple_radius_m"] == pytest.approx(f0["apple_radius"], rel=1e-9)

    # Tilt the built spur in every episode: the re-solve must follow the built tip.
    tilted_dir = np.array([0.0, 0.3, -1.0]) / np.linalg.norm([0.0, 0.3, -1.0])
    for p in sorted((taut / "episodes").glob("*.parquet")):
        table = _pq.read_table(p)
        meta = schema_metadata_to_episode_metadata(table.schema.metadata)
        f = meta["fruiting_system_params"]
        as_str = isinstance(f, str)
        f = _json.loads(f) if as_str else f
        f["spur"]["direction"] = list(tilted_dir)
        meta["fruiting_system_params"] = _json.dumps(f) if as_str else f
        _pq.write_table(
            table.replace_schema_metadata(episode_metadata_to_schema_metadata(meta)), p
        )
    out = tmp_path / "retaut"
    report = retaut_converted_dataset(taut, out)
    ds = BatchedSysIdDataset(out)
    c = TAUT_TCP_APPLE_STANDOFF_M
    radii = []
    for d in range(3):
        meta = BatchedSysIdDataset(taut).load_episode_metadata(0, d)
        f = meta["fruiting_system_params"]
        f = _json.loads(f) if isinstance(f, str) else f
        tip = np.asarray(meta["rest_junction_pos"]) + f["spur"]["length"] * tilted_dir
        radii.append(
            taut_apple_radius_from_tcp(
                meta["initial_tcp_pos"], meta["initial_tcp_quat"], tip,
                stem_length_m=f["stem"]["length"] + f["spur"]["radius"], standoff_m=c,
            )
        )
    r = min(radii)
    assert report["apple_radius_m"] == pytest.approx(r, rel=1e-9)
    assert report["spur_tip_source"] == "built_spur"
    for d in range(3):
        meta = ds.load_episode_metadata(0, d)
        f = meta["fruiting_system_params"]
        f = _json.loads(f) if isinstance(f, str) else f
        assert meta["apple_radius"] == pytest.approx(r, rel=1e-9)
        assert f["apple_radius"] == pytest.approx(r, rel=1e-9)
        # weight is kept: mass = rho * 4/3 pi r^3
        assert 4.0 / 3.0 * np.pi * r**3 * f["apple_density"] == pytest.approx(mass, rel=1e-9)
        pos, _ = apple_pose_at_tcp(meta["initial_tcp_pos"], meta["initial_tcp_quat"], r, c)
        np.testing.assert_allclose(meta["initial_apple_pos"], pos, atol=1e-12)
        np.testing.assert_allclose(meta["weld_reference_pos"], pos, atol=1e-12)
    assert ds.manifest["collection"]["apple_from_tcp"]["apple_radius_m"] == pytest.approx(r)


def test_retaut_roll_spur_to_logged_reclocks_spur_and_stem_about_primary(tmp_path: Path):
    import json as _json

    import pyarrow as _pa
    import pyarrow.parquet as _pq

    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_post_grasp_plan import taut_apple_radius_from_tcp
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        TAUT_TCP_APPLE_STANDOFF_M,
        export_real_tree_folder_to_batched_dataset,
        retaut_converted_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(src_dir / f"s09-d{d:02d}.parquet", d)
    taut = tmp_path / "taut"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=taut, overwrite=True, taut_tcp=True
    )
    # Logged spur chords lean 10/12/14 deg about the primary (+x) toward +y, plus an
    # out-of-plane x lean a roll cannot remove. Frame 0 (injected rest hold) leans 40 deg.
    for d, deg in enumerate((10.0, 12.0, 14.0)):
        path = taut / "episodes" / f"s00_d{d:02d}.parquet"
        table = _pq.read_table(path)
        t_rows = np.asarray(table.column("woody_start__primary_spur").to_pylist())
        a = np.radians(deg)
        chord = 0.08 * np.array([0.01, np.sin(a), -np.cos(a)])
        tips = t_rows + chord
        a0 = np.radians(40.0)
        tips[0] = t_rows[0] + 0.08 * np.array([0.0, np.sin(a0), -np.cos(a0)])
        i = table.schema.get_field_index("woody_start__spur_stem")
        table = table.set_column(
            i, "woody_start__spur_stem", _pa.array(tips.tolist(), type=table.schema.field(i).type)
        )
        _pq.write_table(table, path)
    before = BatchedSysIdDataset(taut)
    f_before = before.load_episode_metadata(0, 0)["fruiting_system_params"]
    f_before = _json.loads(f_before) if isinstance(f_before, str) else f_before
    primary = np.asarray(f_before["primary"]["direction"], dtype=np.float64)
    np.testing.assert_allclose(primary, [1.0, 0.0, 0.0], atol=1e-12)

    out = tmp_path / "rolled"
    report = retaut_converted_dataset(taut, out, roll_spur_to_logged=True)
    assert report["spur_roll_about_primary_deg"] == pytest.approx(12.0, abs=1e-6)
    assert sorted(report["spur_roll_by_direction_deg"].values()) == pytest.approx(
        [10.0, 12.0, 14.0], abs=1e-6
    )
    rot = np.radians(12.0)
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rot), -np.sin(rot)], [0.0, np.sin(rot), np.cos(rot)]]
    )
    ds = BatchedSysIdDataset(out)
    radii = []
    for d in range(3):
        meta_before = before.load_episode_metadata(0, d)
        fb = meta_before["fruiting_system_params"]
        fb = _json.loads(fb) if isinstance(fb, str) else fb
        meta = ds.load_episode_metadata(0, d)
        f = meta["fruiting_system_params"]
        f = _json.loads(f) if isinstance(f, str) else f
        spur = rx @ np.asarray(fb["spur"]["direction"])
        np.testing.assert_allclose(f["spur"]["direction"], spur, atol=1e-9)
        np.testing.assert_allclose(
            f["stem"]["direction"], rx @ np.asarray(fb["stem"]["direction"]), atol=1e-9
        )
        np.testing.assert_allclose(f["primary"]["direction"], primary, atol=1e-12)
        tip = np.asarray(meta["rest_junction_pos"]) + f["spur"]["length"] * spur
        radii.append(
            taut_apple_radius_from_tcp(
                meta["initial_tcp_pos"], meta["initial_tcp_quat"], tip,
                stem_length_m=f["stem"]["length"] + f["spur"]["radius"],
                standoff_m=TAUT_TCP_APPLE_STANDOFF_M,
            )
        )
    assert report["apple_radius_m"] == pytest.approx(min(radii), rel=1e-9)
    assert ds.manifest["collection"]["apple_from_tcp"]["spur_roll_about_primary_deg"] == (
        pytest.approx(12.0, abs=1e-6)
    )
    # Default keeps the built directions.
    plain = retaut_converted_dataset(taut, tmp_path / "plain")
    assert "spur_roll_about_primary_deg" not in plain


def test_retaut_apple_from_logged_places_apple_on_marker_and_closes_per_episode(tmp_path: Path):
    import json as _json

    import pyarrow as _pa
    import pyarrow.parquet as _pq

    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        export_real_tree_folder_to_batched_dataset,
        retaut_converted_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(src_dir / f"s09-d{d:02d}.parquet", d)
    taut = tmp_path / "taut"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=taut, overwrite=True, taut_tcp=True
    )
    src = BatchedSysIdDataset(taut)
    logged: dict[int, np.ndarray] = {}
    for d in range(3):
        meta = src.load_episode_metadata(0, d)
        f = meta["fruiting_system_params"]
        f = _json.loads(f) if isinstance(f, str) else f
        tip = np.asarray(meta["rest_junction_pos"]) + f["spur"]["length"] * np.asarray(
            f["spur"]["direction"]
        )
        span = f["stem"]["length"] + f["spur"]["radius"]
        # Logged apple centre (frames 1-5) at span + 30/32/34 mm from the built tip;
        # frame 0 (injected rest hold) is far off and must be ignored.
        logged[d] = tip + np.array([0.01, 0.02, -1.0]) / np.linalg.norm([0.01, 0.02, -1.0]) * (
            span + 0.030 + 0.002 * d
        )
        path = taut / "episodes" / f"s00_d{d:02d}.parquet"
        table = _pq.read_table(path)
        rows = np.tile(logged[d], (table.num_rows, 1))
        rows[0] += 0.05
        i = table.schema.get_field_index("apple_pos")
        table = table.set_column(
            i, "apple_pos", _pa.array(rows.tolist(), type=table.schema.field(i).type)
        )
        _pq.write_table(table, path)
    f0 = src.load_episode_metadata(0, 0)["fruiting_system_params"]
    f0 = _json.loads(f0) if isinstance(f0, str) else f0
    mass = 4.0 / 3.0 * np.pi * f0["apple_radius"] ** 3 * f0["apple_density"]

    out = tmp_path / "logged"
    report = retaut_converted_dataset(taut, out, apple_from_logged=True)
    assert report["apple_source"] == "logged_marker"
    assert report["radius_reduce"] == "per_episode"
    ds = BatchedSysIdDataset(out)
    for d in range(3):
        meta = ds.load_episode_metadata(0, d)
        f = meta["fruiting_system_params"]
        f = _json.loads(f) if isinstance(f, str) else f
        np.testing.assert_allclose(meta["initial_apple_pos"], logged[d], atol=1e-9)
        np.testing.assert_allclose(meta["weld_reference_pos"], logged[d], atol=1e-9)
        assert meta["apple_radius"] == pytest.approx(0.030 + 0.002 * d, abs=1e-9)
        assert f["apple_radius"] == pytest.approx(0.030 + 0.002 * d, abs=1e-9)
        assert 4.0 / 3.0 * np.pi * f["apple_radius"] ** 3 * f["apple_density"] == pytest.approx(
            mass, rel=1e-9
        )
    assert report["apple_radius_by_direction_mm"] == pytest.approx(
        {"0": 30.0, "1": 32.0, "2": 34.0}, abs=1e-6
    )
    # The real static wrist Fz (frames 1-5 of ft_wrist) rides along for the lift closure.
    for d in range(3):
        table = _pq.read_table(taut / "episodes" / f"s00_d{d:02d}.parquet")
        ft = np.asarray(table.column("ft_wrist").to_pylist(), dtype=np.float64)
        meta = ds.load_episode_metadata(0, d)
        assert meta["static_ft_wrist_z"] == pytest.approx(float(ft[1:6, 2].mean()), abs=1e-9)


def test_retaut_converts_apple_from_tcp_dataset_to_taut(tmp_path: Path):
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        GRASP_TRANSPORT_TRANSLATE_ONLY,
        TAUT_TCP_APPLE_STANDOFF_M,
        export_real_tree_folder_to_batched_dataset,
        retaut_converted_dataset,
    )

    src_dir = tmp_path / "s09"
    src_dir.mkdir()
    for d in range(3):
        _write_folder_parquet(src_dir / f"s09-d{d:02d}.parquet", d)
    taut, tcp = tmp_path / "taut", tmp_path / "tcp"
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=taut, overwrite=True, taut_tcp=True
    )
    export_real_tree_folder_to_batched_dataset(
        src_dir, fixture_path=VARIANCE, output_dir=tcp, overwrite=True, apple_from_tcp=True
    )
    with pytest.raises(ValueError, match="translate-only"):
        retaut_converted_dataset(tcp, tmp_path / "refused")
    rep_taut = retaut_converted_dataset(taut, tmp_path / "a")
    rep_tcp = retaut_converted_dataset(tcp, tmp_path / "b", from_apple_from_tcp=True)
    assert rep_tcp["standoff_m"] == pytest.approx(TAUT_TCP_APPLE_STANDOFF_M)
    assert rep_tcp["apple_radius_m"] == pytest.approx(rep_taut["apple_radius_m"], rel=1e-9)
    assert rep_tcp["base_requires_anchor"] is True
    a, b = BatchedSysIdDataset(tmp_path / "a"), BatchedSysIdDataset(tmp_path / "b")
    assert b.manifest["collection"]["geometry_mode"] == "taut_tcp"
    for d in range(3):
        ma, mb = a.load_episode_metadata(0, d), b.load_episode_metadata(0, d)
        assert mb["grasp_transport"] == GRASP_TRANSPORT_TRANSLATE_ONLY
        np.testing.assert_allclose(mb["initial_apple_pos"], ma["initial_apple_pos"], atol=1e-12)
        assert mb["apple_radius"] == pytest.approx(ma["apple_radius"], rel=1e-9)
