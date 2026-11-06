"""make_rl_harvest_ellipsoid_dr: pooled sys-ID ellipsoid (law of total covariance) and its box coverage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from apple_pick_gym.batched_examples.make_rl_harvest_ellipsoid_dr import (
    coverage_report,
    estimate_material_ellipsoid,
    load_fits,
    write_fixture,
)
from apple_pick_sim.fruiting_system.params import MATERIAL_ELLIPSOID_KNOBS, parse_sim_build

_LOWER = [2.477, 5, 5, 5, 5, -0.301, 0, 0, 0, 2.602]
_UPPER = [3.602, 10, 10, 10, 10, 0.301, 1, 1, 1, 3.204]


def _write_fit(root: Path, name: str, e_pa: list[float], cov_diag: list[float], status: str = "fitted") -> None:
    d = root / name
    d.mkdir(parents=True)
    n = len(e_pa)
    report = {
        "structures": {
            "0": {
                "status": status,
                "final_mean": {"e_pa": e_pa},
                "covariance": {"effective_unbounded_covariance": np.diag(cov_diag).tolist()},
                "bounds": {"log10_lower": _LOWER, "log10_upper": _UPPER},
            }
        }
    }
    assert n == 10
    (d / "cmaes_report.json").write_text(json.dumps(report))


def _e_pa(log_part: list[float], lin_part: list[float]) -> list[float]:
    return [10.0**x for x in log_part] + lin_part + [800.0]


def _make_root(tmp_path: Path, n_plants: int = 4, n_seeds: int = 3) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "fits"
    for p in range(n_plants):
        centre = np.array([2.7, 7.5, 9.0, 8.5, 8.5, 0.0]) + rng.normal(0, 0.1, 6)
        for s in range(n_seeds):
            log_part = (centre + rng.normal(0, 0.05, 6)).tolist()
            lin_part = (0.5 + rng.normal(0, 0.03, 3)).tolist()
            _write_fit(root, f"cma_s{p + 2:02d}_val03_seed{56 + s}", _e_pa(log_part, lin_part),
                       [0.04, 0.09, 0.09, 0.09, 0.09, 0.09, 0.01, 0.01, 0.01, 1.0])
    return root


def test_load_fits_skips_unfitted_and_returns_physical_means(tmp_path):
    root = _make_root(tmp_path, n_plants=2, n_seeds=2)
    _write_fit(root, "cma_s09_val03_seed56", _e_pa([2.7, 7.5, 9, 8.5, 8.5, 0], [0.5, 0.5, 0.5]), [1] * 10, status="failed")
    fits = load_fits(root)
    assert len(fits) == 4
    assert fits[0].means.shape == (10,)
    assert fits[0].cov.shape == (10, 10)


def test_estimate_matches_law_of_total_covariance(tmp_path):
    fits = load_fits(_make_root(tmp_path))
    block = estimate_material_ellipsoid(fits)
    # sampling coordinates: log10 for the first six knobs, linear for the zetas, density dropped
    x = np.array([np.r_[np.log10(f.means[:6]), f.means[6:9]] for f in fits])
    expect_mean = x.mean(0)
    expect_cov = np.cov(x.T, ddof=0) + np.mean([f.cov[:9, :9] for f in fits], axis=0)
    np.testing.assert_allclose(block["mean"], expect_mean)
    np.testing.assert_allclose(block["covariance"], expect_cov, atol=1e-12)
    assert block["knobs"] == list(MATERIAL_ELLIPSOID_KNOBS)
    assert block["scale"] == ["log"] * 6 + ["lin"] * 3
    assert block["lower"] == pytest.approx(_LOWER[:9]) and block["upper"] == pytest.approx(_UPPER[:9])


def test_default_radius_is_chi2_95_for_nine_dims(tmp_path):
    block = estimate_material_ellipsoid(load_fits(_make_root(tmp_path)))
    assert block["radius"] == pytest.approx(4.1130, abs=1e-3)
    block2 = estimate_material_ellipsoid(load_fits(_make_root(tmp_path / "b")), radius=3.0)
    assert block2["radius"] == 3.0


def test_estimate_rejects_inconsistent_bounds(tmp_path):
    root = _make_root(tmp_path, n_plants=2, n_seeds=2)
    rp = root / "cma_s03_val03_seed57" / "cmaes_report.json"
    r = json.loads(rp.read_text())
    r["structures"]["0"]["bounds"]["log10_upper"][1] = 9.0
    rp.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="bounds"):
        estimate_material_ellipsoid(load_fits(root))


def test_coverage_report_volume_fractions(tmp_path):
    block = estimate_material_ellipsoid(load_fits(_make_root(tmp_path)))
    rep = coverage_report(block, n_draws=200_000, seed=0)
    assert 0.0 < rep["inside_box"] <= 1.0
    assert rep["sampled_over_box"] == pytest.approx(rep["ellipsoid_over_box"] * rep["inside_box"], rel=1e-9)
    assert set(rep["per_knob"]) == set(MATERIAL_ELLIPSOID_KNOBS)
    for v in rep["per_knob"].values():
        assert 0.0 <= v["min_pct"] <= v["p5_pct"] <= v["p95_pct"] <= v["max_pct"] <= 100.0


def test_coverage_report_matches_closed_form_for_unclipped_ellipsoid():
    """Box much larger than the ellipsoid: sampled/box == ellipsoid volume / box volume."""
    n = 9
    block = {
        "knobs": list(MATERIAL_ELLIPSOID_KNOBS),
        "scale": ["lin"] * n,
        "mean": [0.0] * n,
        "covariance": np.eye(n).tolist(),
        "radius": 2.0,
        "lower": [-10.0] * n,
        "upper": [10.0] * n,
    }
    rep = coverage_report(block, n_draws=100_000, seed=0)
    vell = math.pi ** (n / 2) / math.gamma(n / 2 + 1) * 2.0**n
    assert rep["inside_box"] == pytest.approx(1.0)
    assert rep["sampled_over_box"] == pytest.approx(vell / 20.0**n, rel=1e-6)


def test_write_fixture_adds_block_and_keeps_base(tmp_path):
    base = {
        "_comment": "base",
        "sim_build": {"vic_gains": {"linear_k": 1, "linear_d": 1, "angular_k": 1, "angular_d": 1}},
        "spur": {"length": {"min": 0.1, "max": 0.2}},
    }
    block = estimate_material_ellipsoid(load_fits(_make_root(tmp_path)))
    out = write_fixture(base, block, provenance="27 fits")
    assert out["spur"] == base["spur"]
    assert out["sim_build"]["vic_gains"] == base["sim_build"]["vic_gains"]
    assert out["sim_build"]["material_ellipsoid"]["provenance"] == "27 fits"
    assert "base" in out["_comment"] and "ellipsoid" in out["_comment"]
    assert parse_sim_build(json.loads(json.dumps(out))).material_ellipsoid is not None
    assert "material_ellipsoid" not in base["sim_build"]
