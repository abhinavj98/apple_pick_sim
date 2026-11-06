"""Unit tests for shared real-replay env build helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apple_pick_sim.fruiting_system.params import load_ranges

_VARIANCE = Path(
    "apple_pick_sim/fixtures/fruiting_system_ranges_real_world_proxy_variance.json"
)


def test_dataset_declares_vic_pose_from_layout_or_dim():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        dataset_declares_vic_pose,
    )

    assert dataset_declares_vic_pose({"action_layout": "vic_pose_v1"}) is True
    assert dataset_declares_vic_pose({"action_dim": 19}) is True
    assert dataset_declares_vic_pose({"action_dim": 6}) is False


def test_check_action_semantics_refuses_wrench_as_twist_on_vic_pose():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        check_action_semantics,
    )

    with pytest.raises(SystemExit, match="legacy 6D"):
        check_action_semantics(
            controller_mode="vic",
            collection={"action_dim": 19, "action_layout": "vic_pose_v1"},
            episode_meta={},
            allow_wrench_as_twist=True,
        )


def test_allow_wrench_as_twist_rejects_pose_packed_dataset():
    """The escape hatch is legacy-6D only; 19D vic_pose datasets must fail fast."""
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        check_action_semantics,
    )

    collection = {"action_dim": 19, "action_layout": "vic_pose_v1"}
    with pytest.raises(SystemExit, match="legacy 6D"):
        check_action_semantics(
            controller_mode="vic",
            collection=collection,
            episode_meta={"action_compatible_with_vic_twist": False},
            allow_wrench_as_twist=True,
        )


def test_action_semantics_refuses_wrench_marked_dataset_under_vic():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        check_action_semantics,
    )

    with pytest.raises(SystemExit, match="vic_pose"):
        check_action_semantics(
            controller_mode="vic",
            collection={"action_dim": 6},
            episode_meta={"action_compatible_with_vic_twist": False},
            allow_wrench_as_twist=False,
        )


def test_action_semantics_allows_legacy_6d_hatch_and_vic_pose_mode():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        check_action_semantics,
    )

    check_action_semantics(
        controller_mode="vic",
        collection={"action_dim": 6},
        episode_meta={"action_compatible_with_vic_twist": False},
        allow_wrench_as_twist=True,
    )
    check_action_semantics(
        controller_mode="vic_pose",
        collection={"action_dim": 19, "action_layout": "vic_pose_v1"},
        episode_meta={"action_compatible_with_vic_twist": False},
        allow_wrench_as_twist=False,
    )


def test_make_real_replay_build_env_fn_honors_per_env_grippers(monkeypatch):
    """Factory must pass fused per_env_grippers into ApplePickBatchedSysIdEnv, not delete them."""
    from apple_pick_sim.fruiting_system.params import GripperProxyConfig

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        make_real_replay_build_env_fn,
    )

    captured = {}

    class _FakeEnv:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._sim = SimpleNamespace(scene=SimpleNamespace(cable=None, layout=None))

    monkeypatch.setattr(
        "apple_pick_gym.batched_envs.real_batched_replay_build.ApplePickBatchedSysIdEnv",
        _FakeEnv,
    )
    g0 = GripperProxyConfig(weld_direction=(1.0, 0.0, 0.0))
    g1 = GripperProxyConfig(weld_direction=(0.0, 1.0, 0.0))
    meta = {
        "control_hz": 15.0,
        "fruiting_base_pos": [0.0, 0.5, 0.95],
        "initial_robot_joint_q": [0.0] * 7,
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        bootstrap_joint_q=(0.0,) * 7,
        controller_mode="vic_pose",
        control_hz=15.0,
    )
    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4, per_env_grippers=[g0, g1])
    grippers = captured["per_env_grippers"]
    assert len(grippers) == 2
    # Default dynamic_apple overlays flags but keeps per-env weld fields.
    assert grippers[0].weld_direction == (1.0, 0.0, 0.0)
    assert grippers[1].weld_direction == (0.0, 1.0, 0.0)
    assert grippers[0].dynamic_apple is True and grippers[0].fix_to_apple is True
    assert grippers[1].dynamic_apple is True and grippers[1].fix_to_apple is True


def test_make_real_replay_build_env_fn_no_dynamic_apple_preserves_gripper_flags(
    monkeypatch,
):
    from apple_pick_sim.fruiting_system.params import GripperProxyConfig

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        make_real_replay_build_env_fn,
    )

    captured = {}

    class _FakeEnv:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._sim = SimpleNamespace(scene=SimpleNamespace(cable=None, layout=None))

    monkeypatch.setattr(
        "apple_pick_gym.batched_envs.real_batched_replay_build.ApplePickBatchedSysIdEnv",
        _FakeEnv,
    )
    g0 = GripperProxyConfig()
    g1 = GripperProxyConfig()
    meta = {
        "control_hz": 15.0,
        "fruiting_base_pos": [0.0, 0.5, 0.95],
        "initial_robot_joint_q": [0.0] * 7,
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        bootstrap_joint_q=(0.0,) * 7,
        controller_mode="vic_pose",
        control_hz=15.0,
        dynamic_apple=False,
    )
    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4, per_env_grippers=[g0, g1])
    assert captured["per_env_grippers"] == [g0, g1]


def test_make_real_replay_build_env_fn_applies_post_grasp_with_layout(monkeypatch):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    cable = object()
    layout = object()
    apply_calls: list[dict] = []
    call_order: list[str] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            sim_config = kwargs.get("sim_config")
            assert sim_config is not None
            assert sim_config.scene.post_grasp_settle_substeps == 0
            call_order.append("construct")
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=cable, layout=layout),
                config=sim_config,
                per_env_params=(None, None),
                capture_episode_snapshot=lambda: call_order.append("snapshot"),
            )

    def _apply_se3(actual_cable, meta, **kwargs):
        call_order.append("se3")
        apply_calls.append({"cable": actual_cable, "meta": meta, **kwargs})

    def _post_settle(scene, *, config, per_env_params, substeps=None, viewer=None):
        call_order.append("post_grasp_settle")
        assert substeps == 2000
        return [], []

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "apply_logged_post_grasp_se3_to_cable", _apply_se3)
    monkeypatch.setattr(build, "apply_post_grasp_vbd_settle", _post_settle)
    meta = {
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        controller_mode="vic_pose",
        post_grasp_settle_substeps=2000,
    )

    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4)

    assert apply_calls == [{"cable": cable, "meta": meta, "layout": layout}]
    assert call_order == ["construct", "se3", "post_grasp_settle", "snapshot"]


def test_make_real_replay_build_env_fn_threads_support_kp_into_sim_config(monkeypatch):
    """Candidate support_kp_per_env must land on FruitingSystemConfig before construct."""
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    captured: dict = {}

    class _FakeEnv:
        def __init__(self, **kwargs):
            captured["sim_config"] = kwargs["sim_config"]
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=None, layout=None),
                config=kwargs["sim_config"],
                per_env_params=(None, None),
                capture_episode_snapshot=lambda: None,
            )

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    meta = {
        "control_hz": 15.0,
        "fruiting_base_pos": [0.0, 0.5, 0.95],
        "initial_robot_joint_q": [0.0] * 7,
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        bootstrap_joint_q=(0.0,) * 7,
        controller_mode="vic_pose",
        control_hz=15.0,
    )
    assert getattr(fn, "wants_support_kp_per_env", False) is True
    fn(
        num_envs=2,
        per_env_params=[None, None],
        max_episode_steps=4,
        support_kp_per_env=[1.4e3, 2.0e3],
    )
    assert captured["sim_config"].fruiting_system.support_kp_per_env == (1.4e3, 2.0e3)


def test_make_real_replay_build_env_fn_applies_support_kp_before_post_grasp_settle(
    monkeypatch,
):
    """Welded-scene support kp must be candidate values before post-grasp settle."""
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    cable = object()
    layout = SimpleNamespace(num_envs=2, joints_per_world=7)
    call_order: list[str] = []
    apply_kwargs: list[dict] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            call_order.append("construct")
            sim_config = kwargs["sim_config"]
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=cable, layout=layout),
                config=sim_config,
                per_env_params=(
                    SimpleNamespace(primary=SimpleNamespace(length=0.8)),
                    SimpleNamespace(primary=SimpleNamespace(length=0.8)),
                ),
                layout=layout,
                capture_episode_snapshot=lambda: call_order.append("snapshot"),
            )

    def _apply_se3(*_a, **_k):
        call_order.append("se3")

    def _apply_support(scene, support_kp_per_env, **kwargs):
        call_order.append("support_kp")
        apply_kwargs.append(
            {
                "scene": scene,
                "support_kp_per_env": tuple(support_kp_per_env),
                **kwargs,
            }
        )

    def _post_settle(*_a, **_k):
        call_order.append("post_grasp_settle")
        return [], []

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "apply_logged_post_grasp_se3_to_cable", _apply_se3)
    monkeypatch.setattr(build, "apply_per_env_support_joint_penalties", _apply_support)
    monkeypatch.setattr(build, "apply_post_grasp_vbd_settle", _post_settle)
    meta = {
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        controller_mode="vic_pose",
        post_grasp_settle_substeps=100,
    )
    fn(
        num_envs=2,
        per_env_params=[None, None],
        max_episode_steps=4,
        support_kp_per_env=[500.0, 5000.0],
    )
    assert call_order == [
        "construct",
        "se3",
        "support_kp",
        "post_grasp_settle",
        "snapshot",
    ]
    assert apply_kwargs[0]["support_kp_per_env"] == (500.0, 5000.0)


def test_make_real_replay_build_env_fn_applies_support_zeta_per_env_before_settle(
    monkeypatch,
):
    """Per-candidate support ζ must reach joint/roll re-apply before snapshot."""
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    cable = object()
    layout = SimpleNamespace(num_envs=2, joints_per_world=7)
    apply_kwargs: list[dict] = []
    roll_kwargs: list[dict] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            sim_config = kwargs["sim_config"]
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=cable, layout=layout),
                config=sim_config,
                per_env_params=(
                    SimpleNamespace(primary=SimpleNamespace(length=0.8)),
                    SimpleNamespace(primary=SimpleNamespace(length=0.8)),
                ),
                layout=layout,
                capture_episode_snapshot=lambda: None,
            )

    def _apply_support(scene, support_kp_per_env, **kwargs):
        apply_kwargs.append({"support_kp_per_env": tuple(support_kp_per_env), **kwargs})

    def _apply_roll(scene, support_roll_kp_per_env, **kwargs):
        roll_kwargs.append(
            {"support_roll_kp_per_env": tuple(support_roll_kp_per_env), **kwargs}
        )

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(
        build, "apply_logged_post_grasp_se3_to_cable", lambda *_a, **_k: None
    )
    monkeypatch.setattr(build, "apply_per_env_support_joint_penalties", _apply_support)
    monkeypatch.setattr(build, "apply_per_env_support_roll_penalties", _apply_roll)
    monkeypatch.setattr(
        build, "apply_post_grasp_vbd_settle", lambda *_a, **_k: ([], [])
    )
    meta = {
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        controller_mode="vic_pose",
        post_grasp_settle_substeps=100,
    )
    assert getattr(fn, "wants_support_zeta_per_env", False) is True
    fn(
        num_envs=2,
        per_env_params=[None, None],
        max_episode_steps=4,
        support_kp_per_env=[500.0, 5000.0],
        support_roll_kp_per_env=[0.5, 1.5],
        support_zeta_per_env=[0.2, 0.9],
    )
    assert apply_kwargs[0]["zeta_per_env"] == (0.2, 0.9)
    assert roll_kwargs[0]["zeta_per_env"] == (0.2, 0.9)


def test_make_real_replay_build_env_fn_recaptures_snapshot_after_post_grasp_se3(
    monkeypatch,
):
    """Fused replay reset() restores the post-SE(3) post-settle snapshot.

    Construct snapshots the pre-grasp weld. Factory applies logged SE(3),
    runs post-grasp VBD settle, then recaptures so restore keeps the relaxed
    grasp pose, not the construct-time pre-grasp weld.
    """
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    logged_pos = [0.11, 0.22, 0.33]
    settled_pos = [0.12, 0.23, 0.34]
    pre_grasp_pos = [9.0, 9.0, 9.0]

    class _FakeSim:
        def __init__(self):
            from apple_pick_gym.batched_envs.real_batched_replay_build import (
                real_replay_sim_config,
            )

            self.apple_pos = list(pre_grasp_pos)
            self._snapshot = None
            self.scene = SimpleNamespace(cable=object(), layout=object())
            self.config = real_replay_sim_config(
                num_envs=1,
                topology_seed=0,
                fruiting_base_pos=(0.0, 0.5, 0.95),
                ranges=load_ranges(_VARIANCE),
                post_grasp_settle_substeps=0,
            )
            self.per_env_params = (None,)

        def capture_episode_snapshot(self):
            self._snapshot = list(self.apple_pos)

        def restore_episode_snapshot(self):
            self.apple_pos = list(self._snapshot)

    class _FakeEnv:
        last = None

        def __init__(self, **kwargs):
            sim_config = kwargs.get("sim_config")
            assert sim_config is not None
            assert sim_config.scene.post_grasp_settle_substeps == 0
            self._sim = _FakeSim()
            self._sim.capture_episode_snapshot()
            type(self).last = self

    def _apply(_cable, _meta, **_kwargs):
        env = _FakeEnv.last
        assert env is not None
        env._sim.apple_pos = list(logged_pos)

    def _post_settle(scene, *, config, per_env_params, substeps=None, viewer=None):
        env = _FakeEnv.last
        assert env is not None
        env._sim.apple_pos = list(settled_pos)

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "apply_logged_post_grasp_se3_to_cable", _apply)
    monkeypatch.setattr(build, "apply_post_grasp_vbd_settle", _post_settle)
    meta = {
        "initial_apple_pos": logged_pos,
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.11, 0.15, 0.33],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        controller_mode="vic_pose",
    )
    env = fn(num_envs=1, per_env_params=[None], max_episode_steps=4)
    env._sim.restore_episode_snapshot()
    assert env._sim.apple_pos == settled_pos


def test_bootstrap_joint_q_from_episode_metadata():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        bootstrap_joint_q_from_episode_metadata,
    )

    meta = {"initial_robot_joint_q": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}
    q = bootstrap_joint_q_from_episode_metadata(meta)
    assert q == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    with pytest.raises(ValueError, match="initial_robot_joint_q"):
        bootstrap_joint_q_from_episode_metadata({})


def test_control_hz_from_episode_metadata_prefers_episode_then_collection():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        control_hz_from_episode_metadata,
    )

    assert control_hz_from_episode_metadata({"control_hz": 15.0}) == pytest.approx(15.0)
    assert control_hz_from_episode_metadata(
        {}, collection={"control_hz": 12.5}
    ) == pytest.approx(12.5)
    assert control_hz_from_episode_metadata(
        {"control_hz": 15.0}, collection={"control_hz": 12.5}
    ) == pytest.approx(15.0)
    with pytest.raises(ValueError, match="control_hz"):
        control_hz_from_episode_metadata({})
    with pytest.raises(ValueError, match="control_hz"):
        control_hz_from_episode_metadata({"control_hz": 0.0})


def test_fruiting_base_pos_from_episode_metadata():
    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        fruiting_base_pos_from_episode_metadata,
    )

    meta = {"fruiting_base_pos": [0.1, 0.2, 0.3]}
    assert fruiting_base_pos_from_episode_metadata(meta) == (0.1, 0.2, 0.3)
    with pytest.raises(ValueError, match="fruiting_base_pos"):
        fruiting_base_pos_from_episode_metadata({})


def test_real_replay_sim_config_applies_vic_pose_and_control_hz():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    q = (0.1, 0.2, 0.3, -1.0, 0.0, 1.5, -0.5)
    cfg = real_replay_sim_config(
        num_envs=1,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
        bootstrap_joint_q=q,
        controller_mode="vic_pose",
        control_hz=15.0,
    )
    assert cfg.controller.mode == "vic_pose"
    assert cfg.controller.action_dim == 19
    assert cfg.controller.sep_ori is True
    assert cfg.controller.kd_null == pytest.approx(15.0)
    assert cfg.controller.kp_null == pytest.approx(10.0)
    assert cfg.robot.per_env_ik is False
    assert cfg.robot.bootstrap_joint_q == q
    assert cfg.scene.fruiting_base_pos == (0.117, 0.787, 0.577)
    assert cfg.scene.post_grasp_settle_substeps == 2000
    assert cfg.runtime.control_hz == pytest.approx(15.0)
    assert cfg.robot.reuse_replicated_mujoco is False
    assert cfg.robot.gripper.dynamic_apple is True
    assert cfg.fruiting_system.tcp_harvest_source == "weld"


def test_real_replay_sim_config_dynamic_apple_default_enables_weld_harvest():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    cfg = real_replay_sim_config(
        num_envs=1,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
    )
    assert cfg.robot.gripper.dynamic_apple is True
    assert cfg.fruiting_system.tcp_harvest_source == "weld"


def test_real_replay_sim_config_no_dynamic_apple_uses_stem_harvest():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    cfg = real_replay_sim_config(
        num_envs=1,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
        dynamic_apple=False,
    )
    assert cfg.robot.gripper.dynamic_apple is False
    assert cfg.fruiting_system.tcp_harvest_source == "stem"


def test_real_replay_sim_config_vic_keeps_coupled_lambda_and_default_kd_null():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    cfg = real_replay_sim_config(
        num_envs=1,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
        bootstrap_joint_q=(0.1, 0.2, 0.3, -1.0, 0.0, 1.5, -0.5),
        controller_mode="vic",
        control_hz=15.0,
    )
    assert cfg.controller.mode == "vic"
    assert cfg.controller.sep_ori is False
    assert cfg.controller.kd_null == pytest.approx(6.3246)
    assert cfg.controller.kp_null == pytest.approx(10.0)


def test_real_replay_sim_config_enable_self_collisions():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    cfg = real_replay_sim_config(
        num_envs=1,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
        enable_self_collisions=True,
    )
    assert cfg.scene.enable_self_collisions is True


def test_real_replay_sim_config_can_enable_replicated_mujoco_reuse():
    if not _VARIANCE.is_file():
        pytest.skip(f"missing {_VARIANCE}")

    from apple_pick_gym.batched_envs.real_batched_replay_build import (
        real_replay_sim_config,
    )

    ranges = load_ranges(_VARIANCE)
    cfg = real_replay_sim_config(
        num_envs=2,
        topology_seed=0,
        fruiting_base_pos=(0.117, 0.787, 0.577),
        ranges=ranges,
        reuse_replicated_mujoco=True,
    )
    assert cfg.robot.reuse_replicated_mujoco is True


@pytest.mark.parametrize(("mode", "anchored"), [("tcp_pose", True), ("vic_pose", False)])
def test_make_real_replay_build_env_fn_anchors_junction_only_for_tcp_pose(
    monkeypatch, mode, anchored
):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    call_order: list[str] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=object(), layout=object()),
                config=kwargs["sim_config"],
                per_env_params=(None, None),
                capture_episode_snapshot=lambda: call_order.append("snapshot"),
            )

    def _anchor(env, metas):
        call_order.append("anchor")
        assert len(metas) == 2
        return np.zeros((2, 3))

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "anchor_settled_junction_to_rest", _anchor)
    monkeypatch.setattr(
        build, "apply_logged_post_grasp_se3_to_cable", lambda *a, **k: call_order.append("se3")
    )
    monkeypatch.setattr(
        build,
        "apply_post_grasp_vbd_settle",
        lambda *a, **k: call_order.append("post_grasp_settle"),
    )
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta={
            "rest_junction_pos": [0.0, 0.5, 0.9],
            "initial_apple_pos": [0.1, 0.2, 0.3],
            "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
            "initial_tcp_pos": [0.1, 0.15, 0.3],
            "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
        },
        controller_mode=mode,
    )

    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4)

    expected = ["se3", "post_grasp_settle", "snapshot"]
    assert call_order == (["anchor", *expected] if anchored else expected)


@pytest.mark.parametrize("anchor_taut", [True, False])
def test_taut_build_anchors_junction_before_apple_transport_only_when_enabled(
    monkeypatch, anchor_taut
):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        GRASP_TRANSPORT_TRANSLATE_ONLY,
    )

    call_order: list[str] = []
    seen_z_only: list[bool] = []
    seen_lift: list[float] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(cable=object(), layout=object()),
                config=kwargs["sim_config"],
                per_env_params=(None, None),
                capture_episode_snapshot=lambda: call_order.append("snapshot"),
            )

    def _anchor(env, metas, *, z_only=False, lift_m=0.0):
        call_order.append("anchor")
        seen_z_only.append(z_only)
        seen_lift.append(lift_m)
        return np.full((2, 3), 0.007)

    def _transport(scene, metas):
        call_order.append("transport")
        return np.zeros(2)

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "anchor_settled_junction_to_rest", _anchor)
    monkeypatch.setattr(build, "translate_apple_to_logged_grasp", _transport)
    monkeypatch.setattr(
        build, "apply_logged_post_grasp_se3_to_cable", lambda *a, **k: call_order.append("se3")
    )
    monkeypatch.setattr(
        build,
        "apply_post_grasp_vbd_settle",
        lambda *a, **k: call_order.append("post_grasp_settle"),
    )
    monkeypatch.setattr(
        build, "_report_junction_offset_from_logged", lambda *a, **k: call_order.append("report")
    )
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta={
            "rest_junction_pos": [0.0, 0.5, 0.9],
            "initial_apple_pos": [0.1, 0.2, 0.3],
            "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
            "initial_tcp_pos": [0.1, 0.15, 0.3],
            "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
            "grasp_transport": GRASP_TRANSPORT_TRANSLATE_ONLY,
        },
        controller_mode="tcp_pose",
        anchor_taut_junction=anchor_taut,
        anchor_taut_z_only=anchor_taut,
        anchor_taut_lift_m=0.006,
    )
    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4)
    assert seen_z_only == ([True] if anchor_taut else [])
    assert seen_lift == ([0.006] if anchor_taut else [])

    tail = ["transport", "post_grasp_settle", "report", "snapshot"]
    assert call_order == (["anchor", *tail] if anchor_taut else tail)
    if anchor_taut:
        assert fn.last_taut_junction_shift_m == pytest.approx(np.full((2, 3), 0.007))


@pytest.mark.parametrize("z_only", [False, True])
def test_anchor_settled_junction_to_rest_z_only_keeps_xy(monkeypatch, z_only):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    settled = np.array([[[0.10, 0.50, 0.90], [0.0, 0.0, 0.0]], [[0.20, 0.60, 0.80], [0.0, 0.0, 0.0]]])
    applied: list[np.ndarray] = []
    env = SimpleNamespace(
        junction_names=["primary_spur", "spur_stem"],
        _sim=SimpleNamespace(
            scene=SimpleNamespace(
                cable=object(),
                layout=SimpleNamespace(num_envs=2, world_origin=lambda w: (float(w), 0.0, 0.0)),
            ),
            gather_obs=lambda: {
                "woody_parent_pos": SimpleNamespace(numpy=lambda: settled.reshape(2, 6))
            },
        ),
    )
    monkeypatch.setattr(build, "translate_fruiting_worlds", lambda cable, s: applied.append(s))
    metas = [{"rest_junction_pos": [0.103, 0.495, 0.88]}, {"rest_junction_pos": [-0.79, 0.61, 0.81]}]

    shifts = build.anchor_settled_junction_to_rest(env, metas, z_only=z_only)

    full = np.array([[0.003, -0.005, -0.02], [0.01, 0.01, 0.01]])
    expected = full * np.array([0.0, 0.0, 1.0]) if z_only else full
    np.testing.assert_allclose(shifts, expected, atol=1e-9)
    np.testing.assert_allclose(applied[0], expected, atol=1e-9)

    lifted = build.anchor_settled_junction_to_rest(env, metas, z_only=z_only, lift_m=0.006)
    np.testing.assert_allclose(lifted, expected + np.array([0.0, 0.0, 0.006]), atol=1e-9)


class _LinearPlant:
    """Static wrist Fz = f0 + k * (plant lift) per world; records each translate."""

    def __init__(self, f0, k):
        self.f0 = np.asarray(f0, dtype=np.float64)
        self.k = np.asarray(k, dtype=np.float64)
        self.lift = np.zeros_like(self.f0)
        self.settles = 0
        self.shifts: list[np.ndarray] = []

    def read_fz(self):
        return self.f0 + self.k * self.lift

    def translate(self, shifts):
        shifts = np.asarray(shifts, dtype=np.float64)
        np.testing.assert_allclose(shifts[:, 0:2], 0.0)
        self.shifts.append(shifts)
        self.lift = self.lift + shifts[:, 2]

    def settle(self):
        self.settles += 1


@pytest.mark.parametrize("mode", ["weight", "force"])
def test_close_taut_lift_solves_per_candidate_lift_from_probe_slope(mode):
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    # Two candidates x two directions; candidate B is half as stiff.
    plant = _LinearPlant(f0=[-2.0, -2.2, -2.0, -2.4], k=[450.0, 430.0, 220.0, 200.0])
    mass = np.full(4, 0.22)
    static_fz = np.array([0.2, 0.0, 0.3, -0.1])
    report = close_taut_lift(
        mode=mode,
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=["A", "A", "B", "B"],
        apple_mass_kg=mass,
        real_static_fz=static_fz if mode == "force" else None,
        probe_m=0.003,
        max_lift_m=0.025,
    )
    if mode == "weight":
        per_world = 0.22 * 9.81 / plant.k
    else:
        per_world = (static_fz - plant.f0) / plant.k
    expect = np.array([np.median(per_world[0:2])] * 2 + [np.median(per_world[2:4])] * 2)
    np.testing.assert_allclose(report["lift_m"], expect, rtol=1e-9)
    np.testing.assert_allclose(plant.lift, expect, rtol=1e-9)
    np.testing.assert_allclose(report["slope_n_per_m"], plant.k, rtol=1e-9)
    np.testing.assert_allclose(report["fz_before_n"], plant.f0)
    np.testing.assert_allclose(report["fz_after_n"], plant.f0 + plant.k * expect, rtol=1e-9)
    assert plant.settles == 2
    assert report["clamped"] == [False] * 4


def test_close_taut_lift_clamps_and_flags_out_of_range_lifts():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    plant = _LinearPlant(f0=[-2.0, -2.0], k=[150.0, -10.0])
    report = close_taut_lift(
        mode="weight",
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=[0, 1],
        apple_mass_kg=np.full(2, 0.5),
        probe_m=0.003,
        max_lift_m=0.025,
    )
    # Soft plant wants 33 mm -> clamped to 25 mm; a non-positive slope keeps lift 0.
    np.testing.assert_allclose(report["lift_m"], [0.025, 0.0])
    assert report["clamped"] == [True, True]
    np.testing.assert_allclose(plant.lift, [0.025, 0.0])


def test_close_taut_lift_min_lift_allows_lowering_the_plant():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    # One group per world (per-direction closure): world 1 sits above its real Fz.
    plant = _LinearPlant(f0=[-2.0, 1.0, -2.0], k=[400.0, 400.0, 400.0])
    static_fz = np.array([0.0, -1.0, 20.0])
    report = close_taut_lift(
        mode="force",
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=[0, 1, 2],
        apple_mass_kg=np.full(3, 0.22),
        real_static_fz=static_fz,
        probe_m=0.003,
        max_lift_m=0.025,
        min_lift_m=-0.025,
    )
    np.testing.assert_allclose(report["lift_m"], [0.005, -0.005, 0.025], rtol=1e-9)
    np.testing.assert_allclose(plant.lift, [0.005, -0.005, 0.025], rtol=1e-9)
    assert report["clamped"] == [False, False, True]


class _QuadPlant(_LinearPlant):
    """Static wrist Fz = f0 + k * L + c * L**2: the plant stiffens as it is lifted."""

    def __init__(self, f0, k, c):
        super().__init__(f0, k)
        self.c = np.asarray(c, dtype=np.float64)

    def read_fz(self):
        return self.f0 + self.k * self.lift + self.c * self.lift**2


def test_close_taut_lift_per_world_solves_each_direction_exactly():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    plant = _LinearPlant(f0=[-2.0, 1.0, -2.4], k=[400.0, 400.0, 300.0])
    static_fz = np.array([0.0, -1.0, 0.6])
    report = close_taut_lift(
        mode="force",
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=["A", "A", "A"],
        apple_mass_kg=np.full(3, 0.22),
        real_static_fz=static_fz,
        min_lift_m=-0.025,
        per_world=True,
    )
    np.testing.assert_allclose(report["lift_m"], [0.005, -0.005, 0.010], rtol=1e-9)
    np.testing.assert_allclose(report["fz_after_n"], static_fz, atol=1e-9)
    np.testing.assert_allclose(report["residual_n"], 0.0, atol=1e-9)
    assert report["fallback"] == [False, False, False]
    # Linear plant: the first move lands on target, so no refinement settle is needed.
    assert plant.settles == 2


def test_close_taut_lift_per_world_falls_back_to_candidate_median_on_bad_slope():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    # Candidate A: world 1's probe is dead (no Fz response); worlds 0 and 2 respond.
    # Candidate B: no world responds, so there is nothing to fall back on (lift 0).
    plant = _LinearPlant(f0=[-2.0, -2.0, -2.0, -1.0, -1.0], k=[400.0, 0.0, 200.0, -5.0, 1.0])
    static_fz = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    report = close_taut_lift(
        mode="force",
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=["A", "A", "A", "B", "B"],
        apple_mass_kg=np.full(5, 0.22),
        real_static_fz=static_fz,
        min_lift_m=-0.025,
        per_world=True,
    )
    # Own lifts 5 mm and 10 mm; world 1 takes their median (7.5 mm).
    np.testing.assert_allclose(report["lift_m"], [0.005, 0.0075, 0.010, 0.0, 0.0], atol=1e-12)
    assert report["fallback"] == [False, True, False, True, True]
    assert report["clamped"] == [False, True, False, True, True]
    np.testing.assert_allclose(plant.lift, report["lift_m"], atol=1e-12)


def test_close_taut_lift_refines_a_stiffening_plant_onto_target():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    # Convex Fz(L) like the s03 baseline: extrapolating the 3 mm probe secant misses a
    # far target; secant refinement must close the gap.
    def run(refine_steps):
        plant = _QuadPlant(f0=[-2.7, -3.5], k=[700.0, 300.0], c=[1.2e5, 2.0e4])
        report = close_taut_lift(
            mode="force",
            read_fz=plant.read_fz,
            translate=plant.translate,
            settle=plant.settle,
            group_keys=[0, 1],
            apple_mass_kg=np.full(2, 0.22),
            real_static_fz=np.array([2.0, 2.0]),
            min_lift_m=-0.025,
            per_world=True,
            refine_steps=refine_steps,
        )
        np.testing.assert_allclose(plant.lift, report["lift_m"], atol=1e-12)
        return report, plant

    one, plant_one = run(0)
    two, plant_two = run(2)
    assert np.all(np.abs(one["residual_n"]) > 0.3)
    assert plant_one.settles == 2
    assert np.all(np.abs(two["residual_n"]) < 0.15)
    np.testing.assert_allclose(two["residual_n"], two["fz_after_n"] - 2.0)
    assert plant_two.settles == 4


def test_close_taut_lift_shared_mode_refines_with_the_group_median_step():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    plant = _QuadPlant(f0=[-2.0, -2.2], k=[400.0, 380.0], c=[4.0e4, 4.0e4])
    report = close_taut_lift(
        mode="weight",
        read_fz=plant.read_fz,
        translate=plant.translate,
        settle=plant.settle,
        group_keys=["A", "A"],
        apple_mass_kg=np.full(2, 0.22),
        refine_steps=2,
    )
    # One candidate keeps one lift, and its mean added Fz is ~ m g.
    assert report["lift_m"][0] == report["lift_m"][1]
    added = report["fz_after_n"] - report["fz_before_n"]
    assert abs(float(np.mean(added)) - 0.22 * 9.81) < 0.05


def test_close_taut_lift_force_mode_requires_real_static_fz():
    from apple_pick_gym.batched_envs.real_batched_replay_build import close_taut_lift

    plant = _LinearPlant(f0=[-2.0], k=[400.0])
    with pytest.raises(ValueError, match="real_static_fz"):
        close_taut_lift(
            mode="force", read_fz=plant.read_fz, translate=plant.translate,
            settle=plant.settle, group_keys=[0], apple_mass_kg=np.full(1, 0.22),
        )


@pytest.mark.parametrize("lift_mode", ["force", "force_direction"])
def test_lift_closure_groups_worlds_by_candidate_in_both_modes(monkeypatch, lift_mode):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build

    params = SimpleNamespace(apple_radius=0.03, apple_density=2000.0)
    env = SimpleNamespace(
        _sim=SimpleNamespace(
            scene=SimpleNamespace(
                cable=object(),
                layout=SimpleNamespace(apple_body_indices=(), proxy_body_indices=()),
            ),
            per_env_params=(params,) * 4,
        )
    )
    seen: dict = {}

    def _closure(**kwargs):
        seen.update(kwargs)
        n = len(kwargs["group_keys"])
        return {"lift_m": np.zeros(n), "slope_n_per_m": np.zeros(n),
                "fz_before_n": np.zeros(n), "fz_after_n": np.zeros(n),
                "target_fz_n": np.zeros(n),
                "clamped": [False] * n, "mode": kwargs["mode"]}

    monkeypatch.setattr(build, "close_taut_lift", _closure)
    build._run_taut_lift_closure(
        env,
        [{"static_ft_wrist_z": 0.2}] * 4,
        mode=lift_mode,
        settle=lambda: None,
        support_kp=[300.0, 300.0, 120.0, 120.0],
        support_roll_kp=[1.0, 1.0, 0.5, 0.5],
        support_zeta=None,
    )
    keys = list(seen["group_keys"])
    # Two candidates x two directions: the per-direction mode still knows which
    # worlds share a candidate (its bad-probe fallback pools over them).
    assert keys[0] == keys[1] and keys[2] == keys[3] and keys[0] != keys[2]
    assert seen["per_world"] is (lift_mode == "force_direction")


@pytest.mark.parametrize("lift_mode", ["force", "force_direction"])
def test_taut_build_runs_lift_closure_after_post_grasp_settle(monkeypatch, lift_mode):
    from apple_pick_gym.batched_envs import real_batched_replay_build as build
    from apple_pick_sim.system_id.real_to_batched_sysid import (
        GRASP_TRANSPORT_TRANSLATE_ONLY,
    )

    call_order: list[str] = []
    seen: dict = {}
    params = SimpleNamespace(apple_radius=0.03, apple_density=2000.0)

    class _FakeEnv:
        def __init__(self, **kwargs):
            self._sim = SimpleNamespace(
                scene=SimpleNamespace(
                    cable=object(),
                    layout=SimpleNamespace(apple_body_indices=(3, 9), proxy_body_indices=(4, 10)),
                ),
                config=kwargs["sim_config"],
                per_env_params=(params, params),
                capture_episode_snapshot=lambda: call_order.append("snapshot"),
            )

    def _closure(**kwargs):
        call_order.append("closure")
        seen.update(kwargs)
        return {"lift_m": np.full(2, 0.005), "slope_n_per_m": np.full(2, 400.0),
                "fz_before_n": np.full(2, -2.0), "fz_after_n": np.zeros(2),
                "target_fz_n": np.zeros(2),
                "per_world_lift_m": np.full(2, 0.005), "clamped": [False, False],
                "mode": kwargs["mode"]}

    monkeypatch.setattr(build, "ApplePickBatchedSysIdEnv", _FakeEnv)
    monkeypatch.setattr(build, "anchor_settled_junction_to_rest", lambda *a, **k: np.zeros((2, 3)))
    monkeypatch.setattr(build, "translate_apple_to_logged_grasp", lambda *a: np.zeros(2))
    monkeypatch.setattr(build, "close_taut_lift", _closure)
    monkeypatch.setattr(
        build,
        "apply_post_grasp_vbd_settle",
        lambda *a, **k: call_order.append("post_grasp_settle"),
    )
    monkeypatch.setattr(
        build, "_report_junction_offset_from_logged", lambda *a, **k: call_order.append("report")
    )
    meta = {
        "rest_junction_pos": [0.0, 0.5, 0.9],
        "initial_apple_pos": [0.1, 0.2, 0.3],
        "initial_apple_quat": [0.0, 0.0, 0.0, 1.0],
        "initial_tcp_pos": [0.1, 0.15, 0.3],
        "initial_tcp_quat": [0.0, 0.0, 0.0, 1.0],
        "grasp_transport": GRASP_TRANSPORT_TRANSLATE_ONLY,
        "static_ft_wrist_z": 0.25,
    }
    fn = build.make_real_replay_build_env_fn(
        ranges_path=_VARIANCE,
        ranges=load_ranges(_VARIANCE),
        topology_seed=0,
        fruiting_base_pos=(0.0, 0.5, 0.95),
        episode_meta=meta,
        controller_mode="tcp_pose",
        anchor_taut_junction=True,
        anchor_taut_z_only=True,
        anchor_taut_lift_mode=lift_mode,
    )
    fn(num_envs=2, per_env_params=[None, None], max_episode_steps=4)

    assert call_order == ["post_grasp_settle", "closure", "report", "snapshot"]
    assert seen["mode"] == "force"
    np.testing.assert_allclose(seen["real_static_fz"], [0.25, 0.25])
    mass = 4.0 / 3.0 * np.pi * 0.03**3 * 2000.0
    np.testing.assert_allclose(seen["apple_mass_kg"], [mass, mass])
    assert len(seen["group_keys"]) == 2
    assert fn.last_taut_lift_closure["mode"] == "force"
    if lift_mode == "force_direction":
        # Per direction: every world its own lift, and the plant may be lowered.
        assert seen["per_world"] is True
        assert seen["min_lift_m"] == -seen["max_lift_m"] < 0.0
    else:
        assert seen.get("per_world", False) is False
        assert seen.get("min_lift_m", 0.0) == 0.0
