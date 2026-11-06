"""Pool sys-ID fits into one joint material ellipsoid and add it to an RL harvest ranges fixture.

Every fitted ``cma_s*_val03_seed*/cmaes_report.json`` contributes a final mean ``mu_i`` and the CMA
covariance ``C_i`` at that mean. The pooled distribution follows the law of total covariance,

    mu    = mean_i(mu_i)
    Sigma = mean_i(C_i) + cov_i(mu_i)          (ddof=0, all fits weighted equally)

over the nine sampled material knobs (the CMA ``e_pa`` order without the trailing primary density),
in log10 coordinates for the stiffness knobs and linear for the zetas. The region is the ellipsoid
``(x - mu)^T Sigma^-1 (x - mu) <= R^2`` with ``R = sqrt(chi2_0.95(9)) = 4.113`` (``--radius`` overrides),
sampled uniformly and clipped to the CMA search box (see ``batched_envs/material_ellipsoid_dr.py``).

    uv run python apple_pick_gym/batched_examples/make_rl_harvest_ellipsoid_dr.py \\
        --fits-root ../apple_pick_sim-tcp-prescribed/tmp/real_prescribed/tcpapple_f1_forcedir \\
        --base-fixture apple_pick_sim/fixtures/fruiting_system_ranges_rl_harvest_true_f1.json \\
        --out apple_pick_sim/fixtures/fruiting_system_ranges_rl_harvest_true_f1_ellipsoid.json

Prints the share of the CMA search box the sampled region covers and each knob's extremes.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from apple_pick_sim.fruiting_system.params import MATERIAL_ELLIPSOID_KNOBS

_N = len(MATERIAL_ELLIPSOID_KNOBS)
_SCALE = ["log"] * 6 + ["lin"] * 3  # kp, four moduli, roll_kp are searched in log10; zetas are linear


@dataclasses.dataclass(frozen=True)
class Fit:
    """One CMA run: physical-unit final mean (10 CMA knobs), covariance at it, and the search bounds."""

    name: str
    means: np.ndarray
    cov: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def load_fits(root: str | Path) -> list[Fit]:
    """All ``fitted`` structure-0 reports under ``root/cma_s*_val03_seed*``, sorted by directory name."""
    fits = []
    for d in sorted(glob.glob(str(Path(root) / "cma_s*_val03_seed*"))):
        rp = Path(d) / "cmaes_report.json"
        if not rp.exists():
            continue
        s = json.loads(rp.read_text())["structures"]["0"]
        if s.get("status") != "fitted":
            continue
        fits.append(
            Fit(
                name=Path(d).name,
                means=np.asarray(s["final_mean"]["e_pa"], dtype=float),
                cov=np.asarray(s["covariance"]["effective_unbounded_covariance"], dtype=float),
                lower=np.asarray(s["bounds"]["log10_lower"], dtype=float),
                upper=np.asarray(s["bounds"]["log10_upper"], dtype=float),
            )
        )
    return fits


def _to_sampling_coords(means: np.ndarray) -> np.ndarray:
    x = np.asarray(means, dtype=float)[:_N].copy()
    x[:6] = np.log10(x[:6])
    return x


def estimate_material_ellipsoid(fits: list[Fit], *, radius: float | None = None) -> dict:
    """The ``sim_build.material_ellipsoid`` block pooled from ``fits`` (law of total covariance)."""
    if len(fits) < 2:
        raise ValueError(f"need at least 2 fitted runs to pool a covariance, got {len(fits)}")
    for f in fits[1:]:
        if not (np.allclose(f.lower, fits[0].lower) and np.allclose(f.upper, fits[0].upper)):
            raise ValueError(f"search bounds of {f.name} differ from {fits[0].name}; fits are not poolable")
    x = np.array([_to_sampling_coords(f.means) for f in fits])
    mean = x.mean(axis=0)
    cov = np.cov(x.T, ddof=0) + np.mean([f.cov[:_N, :_N] for f in fits], axis=0)
    cov = 0.5 * (cov + cov.T)
    if radius is None:
        radius = math.sqrt(float(stats.chi2.ppf(0.95, _N)))
    return {
        "knobs": list(MATERIAL_ELLIPSOID_KNOBS),
        "scale": list(_SCALE),
        "mean": mean.tolist(),
        "covariance": cov.tolist(),
        "radius": float(radius),
        "lower": fits[0].lower[:_N].tolist(),
        "upper": fits[0].upper[:_N].tolist(),
    }


def coverage_report(block: dict, *, n_draws: int = 1_000_000, seed: int = 0) -> dict:
    """How much of the search box the sampled region covers, and each knob's extremes in % of range.

    ``sampled_over_box`` is the volume of (ellipsoid intersect box) over the box volume, in sampling
    coordinates, over the knobs inside the ellipsoid. ``inside_box`` is the share of the ellipsoid
    that lies in the box. Extremes are of the accepted draws.
    """
    from apple_pick_sim.fruiting_system.params import parse_material_ellipsoid
    from apple_pick_gym.batched_envs.material_ellipsoid_dr import sample_material_ellipsoid

    me = parse_material_ellipsoid(block)
    idx = list(me.ellipsoid_knobs)
    lo, hi = np.asarray(me.lower), np.asarray(me.upper)
    cov = np.asarray(me.covariance)[np.ix_(idx, idx)]
    d = len(idx)
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_draws, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = np.asarray(me.mean)[idx] + (z * (me.radius * rng.random(n_draws) ** (1.0 / d))[:, None]) @ chol.T
    inside = float(np.all((y >= lo[idx]) & (y <= hi[idx]), axis=1).mean())
    v_ell = math.pi ** (d / 2) / math.gamma(d / 2 + 1) * me.radius**d * math.sqrt(float(np.linalg.det(cov)))
    ell_over_box = v_ell / float(np.prod((hi - lo)[idx]))

    s = sample_material_ellipsoid(me, num_envs=min(n_draws, 200_000), rng=np.random.default_rng(seed + 1))
    per_knob = {}
    for j, name in enumerate(MATERIAL_ELLIPSOID_KNOBS):
        v = np.asarray(getattr(s, name), dtype=float)
        v = np.log10(v) if me.scale[j] == "log" else v
        pct = 100.0 * (v - lo[j]) / (hi[j] - lo[j])
        per_knob[name] = {
            "min_pct": float(pct.min()),
            "p5_pct": float(np.percentile(pct, 5)),
            "p95_pct": float(np.percentile(pct, 95)),
            "max_pct": float(pct.max()),
        }
    return {
        "radius": me.radius,
        "ellipsoid_over_box": ell_over_box,
        "inside_box": inside,
        "sampled_over_box": ell_over_box * inside,
        "per_knob": per_knob,
    }


def write_fixture(base_fixture: dict, block: dict, *, provenance: str) -> dict:
    """``base_fixture`` plus ``sim_build.material_ellipsoid`` (the base is not modified)."""
    out = copy.deepcopy(base_fixture)
    out.setdefault("sim_build", {})["material_ellipsoid"] = {**block, "provenance": provenance}
    out["_comment"] = (
        f"{base_fixture.get('_comment', '')} [material ellipsoid] sim_build.material_ellipsoid draws the nine "
        f"sys-ID material knobs jointly, uniform in the pooled ellipsoid (R = {block['radius']:.3f}) clipped to the CMA "
        f"search box; it overrides the per-knob spur / stem moduli and zeta ranges and sim_build.support_dr. "
        f"{provenance}"
    ).strip()
    return out


def _print_report(rep: dict) -> None:
    print(f"R = {rep['radius']:.3f}")
    print(f"ellipsoid volume / search box volume : {rep['ellipsoid_over_box']:.3f}")
    print(f"share of the ellipsoid inside the box: {rep['inside_box']:.3f}")
    print(f"sampled region / search box volume   : {rep['sampled_over_box']:.4f}")
    print(f"{'knob':14s} {'min':>6s} {'p5':>6s} {'p95':>6s} {'max':>6s}   (% of search range)")
    for name, v in rep["per_knob"].items():
        print(f"{name:14s} {v['min_pct']:6.0f} {v['p5_pct']:6.0f} {v['p95_pct']:6.0f} {v['max_pct']:6.0f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fits-root", required=True, help="Directory holding cma_s*_val03_seed*/cmaes_report.json.")
    p.add_argument("--base-fixture", required=True, help="Ranges fixture to extend (geometry, args, vic gains).")
    p.add_argument("--radius", type=float, default=None, help="Ellipsoid radius R; default sqrt(chi2_0.95(9)).")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fits = load_fits(a.fits_root)
    block = estimate_material_ellipsoid(fits, radius=a.radius)
    rep = coverage_report(block)
    _print_report(rep)
    base = json.loads(Path(a.base_fixture).read_text())
    prov = (
        f"Pooled from {len(fits)} CMA fits under {Path(a.fits_root).name} (mu = mean of final means, "
        f"Sigma = mean CMA covariance + covariance of the final means); sampled region covers "
        f"{100 * rep['sampled_over_box']:.1f}% of the search box."
    )
    Path(a.out).write_text(json.dumps(write_fixture(base, block, provenance=prov), indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
