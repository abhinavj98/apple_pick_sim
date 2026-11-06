"""Evaluate a trained checkpoint or a baseline on a harvest env for K episodes.

The learned policy runs deterministically (the Gaussian mean) with its LSTM state carried
through each episode and reset at episode ends. Baselines: ``zero``, ``random``,
``scripted_pull``, ``scripted_twist_pull`` (:mod:`apple_pick_gym.rl.baselines`).

Examples::

    uv run python -m apple_pick_gym.rl.eval_vic_harvest --checkpoint runs/vic_harvest/exp1/checkpoints/ckpt_000100000 \\
        --episodes 3 --out runs/vic_harvest/exp1/eval_train.json
    uv run python -m apple_pick_gym.rl.eval_vic_harvest --baseline scripted_pull --episodes 3 --out baselines/pull.json

Writes ``metrics.json``: success / safety rate over valid envs, return, steps to success,
peak detach index / target / collateral / wrist force, reward-term sums, impedance usage
(per episode and averaged), and the peak forces / torques over successful valid envs only
(``*_success_mean``). Next to it, ``<out>.per_env.npz`` holds every episode's per-env records
(``ep<k>/<field>``, env i = world i of the world set) for paired comparisons on the same worlds. Env settings come from the checkpoint's config (or the
defaults for a baseline) and can be overridden with the same flags as training.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from apple_pick_gym.rl.baselines import BASELINES
from apple_pick_gym.rl.config import TrainConfig


class RecurrentPolicyRunner:
    """Deterministic rollout of a skrl agent's LSTM policy with its own hidden state."""

    name = "checkpoint"

    def __init__(self, agent) -> None:
        self.agent = agent
        agent.enable_models_training_mode(False)
        spec = agent.policy.get_specification()["rnn"]
        self._sizes = spec["sizes"]
        self._rnn = None

    def reset(self, wrapper) -> None:
        self._rnn = [torch.zeros(s, device=wrapper.device) for s in self._sizes]

    @torch.no_grad()
    def act(self, wrapper, obs, state) -> torch.Tensor:
        a = self.agent
        inputs = {
            "observations": a._observation_preprocessor(obs),
            "states": a._state_preprocessor(state),
            "rnn": self._rnn,
        }
        _, out = a.policy.act(inputs, role="policy")
        self._rnn = out["rnn"]
        return out["mean_actions"].clamp(-1.0, 1.0)

    def on_step(self, done: torch.Tensor) -> None:
        idx = done.flatten().nonzero(as_tuple=True)[0]
        if idx.numel():
            for h in self._rnn:
                h[:, idx] = 0.0


_TRACE_KEYS = ("stem_tension", "detach_index", "detach_force", "theta_b_deg", "tcp_advance_m", "target_junction_wrench", "ft_wrist")


def _record_trace(trace: dict[str, list], info: dict) -> None:
    """Append this step's per-env series (CPU copies) to ``trace``; ``frozen`` is the freeze mask before the step."""
    for k in _TRACE_KEYS:
        v = info.get(k)
        if v is not None:
            trace.setdefault(k, []).append(v.detach().float().cpu().numpy())
    for name, wr in (info.get("woody_part_force") or {}).items():  # per-junction force norm (N), as the peak_force_* metrics
        trace.setdefault(f"force_{name}", []).append(torch.linalg.norm(wr[:, :3].detach().float(), dim=-1).cpu().numpy())
    for name, tq in (info.get("woody_part_torque_anchor") or {}).items():  # per-junction moment norm (N*m) at the joint anchor
        trace.setdefault(f"torque_{name}", []).append(torch.linalg.norm(tq.detach().float(), dim=-1).cpu().numpy())
    ep = info["episode"]
    trace.setdefault("frozen", []).append(ep["frozen"].cpu().numpy())
    trace.setdefault("success_this_step", []).append(ep["success_this_step"].cpu().numpy())


def evaluate(wrapper, policy, *, episodes: int, trace: dict | None = None) -> dict:
    """Roll ``policy`` for ``episodes`` full (synchronized) episodes; aggregate the wrapper's stats."""
    obs, _ = wrapper.reset()
    state = wrapper.state()
    policy.reset(wrapper)
    per_episode, per_env = [], []
    while len(per_episode) < episodes:
        actions = policy.act(wrapper, obs, state)
        obs, _r, terminated, truncated, info = wrapper.step(actions)
        state = wrapper.state()
        if trace is not None and not len(per_episode) >= 1:  # first episode only
            _record_trace(trace, info)
        if hasattr(policy, "on_step"):
            policy.on_step(terminated | truncated)
        log = info.get("log", {})
        if "Episode / success rate" in log:
            per_episode.append({k: float(v) for k, v in log.items() if k.startswith("Episode /")})
            per_env.append({k: v.cpu().numpy() for k, v in info.get("episode_per_env", {}).items()})
            if not hasattr(policy, "on_step"):  # the recurrent runner resets its state in on_step
                policy.reset(wrapper)
    keys = {
        "success_rate": "Episode / success rate",
        "safety_rate": "Episode / safety rate",
        "invalid_fraction": "Episode / invalid fraction",
        "blowup_fraction": "Episode / blowup fraction",
        "return_mean": "Episode / return (mean)",
        "steps_to_success_mean": "Episode / steps to success (mean)",
        "peak_detach_index_mean": "Episode / peak detach index (mean)",
        "peak_target_force_n_mean": "Episode / peak target force N (mean)",
        "peak_collateral_n_mean": "Episode / peak collateral N (mean)",
        "peak_collateral_n_success_mean": "Episode / peak collateral N, successful (mean)",
        "peak_wrist_force_n_mean": "Episode / peak wrist force N (mean)",
        "reward_progress_sum": "Episode / reward progress (sum)",
        "reward_pullout_sum": "Episode / reward pullout (sum)",
        "reward_wrist_sum": "Episode / reward wrist (sum)",
        "reward_collateral_sum": "Episode / reward collateral (sum)",
        "reward_slack_sum": "Episode / reward slack (sum)",
        "reward_terminal_sum": "Episode / reward terminal (sum)",
        "k_lin_mean": "Episode / K_lin used (mean)",
        "k_ang_mean": "Episode / K_ang used (mean)",
        "zeta_mean": "Episode / zeta used (mean)",
        "peak_tcp_speed_mps_mean": "Episode / peak TCP speed m/s (mean)",
        "mean_tcp_speed_mps_mean": "Episode / mean TCP speed m/s (mean)",
        # [D17] the safety trip is off in v2: report peaks over the old 40 N cap; bend-pull state
        "peak_wrist_force_over_40n_frac": "Episode / peak wrist force > 40 N (frac)",
        "peak_target_force_over_40n_frac": "Episode / peak target force > 40 N (frac)",
        "peak_theta_b_deg_mean": "Episode / peak theta_b deg (mean)",
        # [D17m] peak TCP advance into the tree along the reset grip axis (mm)
        "peak_tcp_advance_mm_mean": "Episode / peak TCP advance into tree mm (mean)",
    }
    out = {k: float(np.mean([e[v] for e in per_episode])) for k, v in keys.items()}
    out["peak_tcp_advance_mm_max"] = float(np.max([e["Episode / peak TCP advance into tree mm (max)"] for e in per_episode]))
    # [D6] success-conditioned collateral: weight each batch episode by its successful valid envs
    out["peak_collateral_n_success_mean"] = success_weighted(per_episode, keys["peak_collateral_n_success_mean"])
    # distribution over successes (per batch episode; exact for --episodes 1, else win-weighted mean)
    for suffix, name in (
        ("(median)", "median"), ("(p10)", "p10"), ("(p90)", "p90"),
        ("< 15 N (frac)", "frac_below_15n"), ("< 22 N (frac)", "frac_below_22n"),
    ):
        key = f"Episode / peak collateral N, successful {suffix}"
        if key in per_episode[0]:
            out[f"peak_collateral_n_success_{name}"] = success_weighted(per_episode, key)
    for k in per_episode[0]:
        if k.startswith("Episode / peak force ") and k.endswith(" N (mean)"):
            name = k[len("Episode / peak force ") : -len(" N (mean)")]
            out[f"peak_force_{name}_n_mean"] = float(np.mean([e[k] for e in per_episode]))
        if k.startswith("Episode / peak torque ") and k.endswith(" N*m (mean)"):
            name = k[len("Episode / peak torque ") : -len(" N*m (mean)")]
            out[f"peak_torque_{name}_nm_mean"] = float(np.mean([e[k] for e in per_episode]))
    for label, key in (
        ("force N", "detach_force_n_mean"),
        ("torque N*m", "detach_torque_nm_mean"),
        ("torsion N*m", "detach_torsion_nm_mean"),
        ("bending N*m", "detach_bending_nm_mean"),
        ("force share", "detach_force_share_mean"),
        ("torque share", "detach_torque_share_mean"),
        ("theta_b deg", "detach_theta_b_deg_mean"),  # [D17]
        ("stem tension N", "detach_stem_tension_n_mean"),
        ("motion total mm", "detach_motion_total_mm_mean"),
        ("motion out along grip mm", "detach_motion_grip_out_mm_mean"),
        ("motion down mm", "detach_motion_down_mm_mean"),
        ("motion sideways mm", "detach_motion_sideways_mm_mean"),
        ("twist about grip deg", "detach_twist_deg_mean"),
        ("tilt deg", "detach_tilt_deg_mean"),
        ("K_lin tool x", "detach_k_lin_tool_x_mean"),
        ("K_lin tool y", "detach_k_lin_tool_y_mean"),
        ("K_lin tool z grip", "detach_k_lin_tool_z_mean"),
    ):
        vals = [e[f"Episode / detach {label} (mean)"] for e in per_episode if np.isfinite(e.get(f"Episode / detach {label} (mean)", np.nan))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    for cap in ("target force", "target torque", "wrist force", "wrist torque"):
        out[f"safety_{cap.replace(' ', '_')}_frac"] = float(np.mean([e.get(f"Episode / safety {cap} (frac)", 0.0) for e in per_episode]))
    for label, key in (
        ("safety trip target force N (median)", "safety_trip_target_force_n_median"),
        ("safety trip prev target force N (median)", "safety_trip_prev_target_force_n_median"),
        ("safety trip target force jump > 5x (frac of trips)", "safety_trip_jump_5x_frac"),
    ):
        vals = [e[f"Episode / {label}"] for e in per_episode if np.isfinite(e.get(f"Episode / {label}", np.nan))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    out["peak_wrist_torque_nm_mean"] = float(np.mean([e["Episode / peak wrist torque N*m (mean)"] for e in per_episode]))
    out["peak_target_torque_nm_mean"] = float(np.mean([e["Episode / peak target torque N*m (mean)"] for e in per_episode]))
    out.update(success_conditioned(per_env))
    out["episodes"] = per_episode
    out["per_env"] = per_env  # popped by main into the .per_env.npz
    return out


def success_conditioned(per_env: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """[D17q] Peak loads over successful valid envs only (pooled over episodes), so a policy that fails or times
    out more is not flattered by its low-force failures: ``<field>_success_mean`` / ``_success_p90``."""
    if not per_env or "success" not in per_env[0]:
        return {}
    won = np.concatenate([e["success"] & ~e["invalid"] for e in per_env])
    out = {"n_success": int(won.sum())}
    for k in per_env[0]:
        if not k.startswith("peak_"):
            continue
        v = np.concatenate([e[k] for e in per_env])[won].astype(np.float64)
        out[f"{k}_success_mean"] = float(v.mean()) if v.size else float("nan")
        out[f"{k}_success_p90"] = float(np.quantile(v, 0.9)) if v.size else float("nan")
    return out


def success_weighted(per_episode: list[dict[str, float]], key: str) -> float:
    """Mean of a success-conditioned per-episode stat, weighted by each episode's valid wins (NaN if none)."""
    won = [(e["Episode / success rate"] * (1.0 - e["Episode / invalid fraction"]), e[key]) for e in per_episode]
    won = [(w, c) for w, c in won if w > 0.0 and np.isfinite(c)]
    return float(sum(w * c for w, c in won) / sum(w for w, _ in won)) if won else float("nan")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="checkpoint directory (ckpt_<timestep>)")
    src.add_argument("--baseline", choices=tuple(BASELINES))
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--out", required=True, help="metrics JSON path")
    p.add_argument("--trace", action="store_true", help="also write <out>.trace.npz: per-step series (T, N[, 6]) of the first episode")
    p.add_argument("--config", help="TrainConfig JSON for a baseline's env (default: TrainConfig defaults)")
    p.add_argument("--env", choices=("sim", "surrogate"))
    p.add_argument("--world-set")
    p.add_argument("--snapshot", help="'none' to hold-settle")
    p.add_argument("--fast-snapshot-build", choices=("on", "off"),
                   help="seed the build from the snapshot and skip the settles it overwrites")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--max-episode-steps", type=int)
    p.add_argument("--device")
    p.add_argument("--seed", type=int, default=12345, help="eval DR seed (differs from training by default)")
    # [D17m] score a policy (e.g. a v2b checkpoint) under another task's wall / collateral
    p.add_argument("--max-advance-m", help="no-advance wall along the grip axis (m), or 'none' to turn it off")
    p.add_argument("--collateral-mode", choices=("relu_norm", "deviation", "signed_norm"))
    # [D17q] score a policy under the primary_spur force + torque collateral
    p.add_argument("--collateral-exclude", nargs="*", help="junctions left out of the collateral sum")
    p.add_argument("--collateral-torque-n-per-nm", type=float, help="weight (N per N*m) of junction moments in collateral")
    # [D17n] score a policy (e.g. a v2c checkpoint) under v2d's detach rules and force clamp
    p.add_argument("--detach-criterion", choices=("envelope", "bend_pull"))
    p.add_argument("--bend-frame", choices=("world", "spur"))
    p.add_argument("--bend-theta-max-deg", type=float, help="bend_pull: F_d held flat past this angle (deg)")
    p.add_argument("--success-streak", type=int, help="consecutive steps at detach index >= 1 for success")
    p.add_argument("--detach-scale", type=float, nargs=2, metavar=("LO", "HI"), help="bend_pull: F_d scale range")
    p.add_argument("--max-commanded-force-n", help="commanded-force clamp (N), or 'none' to turn it off")
    return p


def build_eval(args) -> tuple[TrainConfig, Any, Any, str]:
    """``(cfg, wrapper, policy, label)`` for parsed eval args (a checkpoint or a baseline)."""
    from apple_pick_gym.rl.baselines import BASELINES, RandomPolicy
    from apple_pick_gym.rl.checkpoint import load_checkpoint
    from apple_pick_gym.rl.skrl_wrapper import HarvestSkrlWrapper
    from apple_pick_gym.rl.trainer import build_agent, build_env

    if args.checkpoint:
        meta = json.loads((Path(args.checkpoint) / "meta.json").read_text())
        cfg = TrainConfig.from_dict(meta["config"])
    else:
        cfg = TrainConfig.load_json(args.config) if args.config else TrainConfig()
    env_over = {
        "kind": args.env,
        "world_set": args.world_set,
        "num_envs": args.num_envs,
        "max_episode_steps": args.max_episode_steps,
        "device": args.device,
    }
    env_over = {k: v for k, v in env_over.items() if v is not None}
    if args.max_advance_m is not None:
        env_over["max_advance_m"] = None if args.max_advance_m.lower() == "none" else float(args.max_advance_m)
    if args.collateral_mode is not None:
        env_over["collateral_mode"] = args.collateral_mode
    if args.collateral_exclude is not None:
        env_over["collateral_exclude"] = tuple(args.collateral_exclude)
    if args.collateral_torque_n_per_nm is not None:
        env_over["collateral_torque_n_per_nm"] = args.collateral_torque_n_per_nm
    for arg, key in (
        ("detach_criterion", "detach_criterion"),
        ("bend_frame", "bend_frame"),
        ("bend_theta_max_deg", "bend_pull_theta_max_deg"),
        ("success_streak", "success_streak_steps"),
    ):
        if getattr(args, arg) is not None:
            env_over[key] = getattr(args, arg)
    if args.detach_scale is not None:
        env_over["detach_scale_range"] = tuple(args.detach_scale)
    if args.max_commanded_force_n is not None:
        f = args.max_commanded_force_n
        env_over["max_commanded_force_n"] = None if f.lower() == "none" else float(f)
    if args.snapshot is not None:
        env_over["snapshot"] = None if args.snapshot == "none" else args.snapshot
    if args.fast_snapshot_build is not None:
        env_over["fast_snapshot_build"] = args.fast_snapshot_build == "on"
    cfg = dataclasses.replace(cfg, env=dataclasses.replace(cfg.env, **env_over), seed=args.seed)

    torch.manual_seed(args.seed)
    wrapper = HarvestSkrlWrapper(build_env(cfg.env, seed=args.seed))
    try:
        if args.checkpoint:
            agent = build_agent(wrapper, cfg, run_dir=Path(args.out).parent / "_eval_agent")
            load_checkpoint(args.checkpoint, agent, wrapper, cfg)
            return cfg, wrapper, RecurrentPolicyRunner(agent), f"checkpoint:{args.checkpoint}"
        policy = RandomPolicy(seed=args.seed) if args.baseline == "random" else BASELINES[args.baseline]()
        return cfg, wrapper, policy, f"baseline:{args.baseline}"
    except Exception:
        wrapper.close()
        raise


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg, wrapper, policy, label = build_eval(args)
    try:
        trace: dict | None = {} if args.trace else None
        metrics = evaluate(wrapper, policy, episodes=args.episodes, trace=trace)
    finally:
        wrapper.close()
    per_env = metrics.pop("per_env")
    metrics["policy"] = label
    metrics["env"] = dataclasses.asdict(cfg.env)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=2) + "\n")
    if trace:
        np.savez_compressed(Path(args.out).with_suffix(".trace.npz"), **{k: np.stack(v) for k, v in trace.items()})
    if per_env:
        np.savez_compressed(
            Path(args.out).with_suffix(".per_env.npz"),
            world_set=np.array(str(cfg.env.world_set)),
            **{f"ep{i}/{k}": v for i, e in enumerate(per_env) for k, v in e.items()},
        )
    print(
        f"{label}: success {metrics['success_rate']:.3f}, safety {metrics['safety_rate']:.3f}, "
        f"return {metrics['return_mean']:.2f}, peak collateral {metrics['peak_collateral_n_mean']:.2f} N -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
