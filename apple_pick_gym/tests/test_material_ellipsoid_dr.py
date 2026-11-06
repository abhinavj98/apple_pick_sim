"""Joint material DR: uniform sampling inside a pooled sys-ID ellipsoid, clipped to the CMA search box.

Covers the ``sim_build.material_ellipsoid`` schema block, the sampler, and the override of the
spur / stem rod materials. CPU only (no newton / CUDA).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from apple_pick_gym.batched_envs.material_ellipsoid_dr import (
    apply_material_ellipsoid_to_params,
    material_ellipsoid_worlds,
    sample_material_ellipsoid,
)
from apple_pick_sim.fruiting_system import load_ranges, sample_heterogeneous_params_list
from apple_pick_sim.fruiting_system.params import (
    MATERIAL_ELLIPSOID_KNOBS,
    parse_sim_build,
    rod_params_from_material,
)

_F1 = Path(__file__).resolve().parents[2] / "apple_pick_sim" / "fixtures" / "fruiting_system_ranges_rl_harvest_true_f1.json"

_SCALES = ["log", "log", "log", "log", "log", "log", "lin", "lin", "lin"]


def _block(*, wide: bool = False, ellipsoid_knobs=None, radius: float = 4.113) -> dict:
    """A well-conditioned 9-D block; ``wide`` makes the box large enough that clipping never fires."""
    mean = [2.6, 7.4, 9.0, 8.5, 8.4, 0.0, 0.5, 0.5, 0.5]
    sd = np.array([0.3, 0.7, 0.7, 0.7, 0.7, 0.4, 0.25, 0.25, 0.25])
    rng = np.random.default_rng(3)
    a = rng.standard_normal((9, 9))
    corr = a @ a.T
    d = np.sqrt(np.diag(corr))
    corr = corr / d[:, None] / d[None, :]
    cov = corr * sd[:, None] * sd[None, :]
    lo = [2.477, 5, 5, 5, 5, -0.301, 0, 0, 0]
    hi = [3.602, 10, 10, 10, 10, 0.301, 1, 1, 1]
    if wide:
        lo = [m - 50 * s for m, s in zip(mean, sd)]
        hi = [m + 50 * s for m, s in zip(mean, sd)]
    out = {
        "knobs": list(MATERIAL_ELLIPSOID_KNOBS),
        "scale": list(_SCALES),
        "mean": mean,
        "covariance": cov.tolist(),
        "radius": radius,
        "lower": lo,
        "upper": hi,
    }
    if ellipsoid_knobs is not None:
        out["ellipsoid_knobs"] = list(ellipsoid_knobs)
    return out


def _parse(block: dict):
    ranges = {"sim_build": {"vic_gains": {"linear_k": 1, "linear_d": 1, "angular_k": 1, "angular_d": 1},
                            "material_ellipsoid": block}}
    return parse_sim_build(ranges).material_ellipsoid


# --------------------------------------------------------------------------- schema


def test_schema_parses_and_roundtrips_fields():
    me = _parse(_block())
    assert me.knobs == MATERIAL_ELLIPSOID_KNOBS
    assert me.radius == pytest.approx(4.113)
    assert me.ellipsoid_knobs == tuple(range(9))
    assert np.asarray(me.covariance).shape == (9, 9)


def test_schema_absent_block_is_none():
    ranges = {"sim_build": {"vic_gains": {"linear_k": 1, "linear_d": 1, "angular_k": 1, "angular_d": 1}}}
    assert parse_sim_build(ranges).material_ellipsoid is None


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda b: b.__setitem__("radius", 0.0), "radius"),
        (lambda b: b.__setitem__("covariance", (-np.eye(9)).tolist()), "positive"),
        (lambda b: b["mean"].__setitem__(1, 11.0), "inside"),
        (lambda b: b["lower"].__setitem__(0, 9.0), "lower"),
        (lambda b: b["scale"].__setitem__(0, "exp"), "scale"),
        (lambda b: b.__setitem__("knobs", ["a"] * 9), "knobs"),
        (lambda b: b.__setitem__("ellipsoid_knobs", [1, 1]), "ellipsoid_knobs"),
        (lambda b: b.__setitem__("ellipsoid_knobs", [9]), "ellipsoid_knobs"),
        (lambda b: b.__setitem__("bogus", 1), "unknown"),
    ],
)
def test_schema_rejects_bad_blocks(mutate, match):
    b = _block()
    mutate(b)
    with pytest.raises(ValueError, match=match):
        _parse(b)


# --------------------------------------------------------------------------- sampler


def _maha(me, x_log: np.ndarray) -> np.ndarray:
    cov = np.asarray(me.covariance)
    d = x_log - np.asarray(me.mean)
    return np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d))


def _to_sampling_coords(me, s) -> np.ndarray:
    cols = []
    for name, scale in zip(me.knobs, me.scale):
        v = np.asarray(getattr(s, name), dtype=np.float64)
        cols.append(np.log10(v) if scale == "log" else v)
    return np.stack(cols, axis=1)


def test_draws_lie_in_ellipsoid_and_box():
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=3000, rng=np.random.default_rng(0))
    x = _to_sampling_coords(me, s)
    assert x.shape == (3000, 9)
    assert (_maha(me, x) <= me.radius + 1e-9).all()
    assert (x >= np.asarray(me.lower) - 1e-9).all() and (x <= np.asarray(me.upper) + 1e-9).all()


def test_log_knobs_are_returned_in_physical_units():
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=500, rng=np.random.default_rng(0))
    assert (s.kp >= 10 ** 2.477 - 1e-6).all() and (s.kp <= 10 ** 3.602 + 1e-6).all()
    assert (s.spur_e_flex >= 1e5).all() and (s.spur_e_flex <= 1e10).all()
    assert (s.joint_zeta >= 0).all() and (s.joint_zeta <= 1).all()


def test_uniform_inside_ellipsoid_radial_cdf_and_covariance():
    """Without clipping the draw is uniform in the ellipsoid: P(r <= tR) = t^d, cov = R^2/(d+2) Sigma."""
    me = _parse(_block(wide=True))
    n = 60000
    s = sample_material_ellipsoid(me, num_envs=n, rng=np.random.default_rng(1))
    x = _to_sampling_coords(me, s)
    r = _maha(me, x) / me.radius
    for t in (0.5, 0.8, 0.95):
        assert (r <= t).mean() == pytest.approx(t ** 9, abs=0.01)
    cov = np.cov(x.T)
    expect = me.radius ** 2 / 11.0 * np.asarray(me.covariance)
    np.testing.assert_allclose(np.diag(cov), np.diag(expect), rtol=0.06)
    np.testing.assert_allclose(x.mean(0), me.mean, atol=0.02)


def test_same_seed_same_draws_different_seed_differs():
    me = _parse(_block())
    a = sample_material_ellipsoid(me, num_envs=64, rng=np.random.default_rng(5))
    b = sample_material_ellipsoid(me, num_envs=64, rng=np.random.default_rng(5))
    c = sample_material_ellipsoid(me, num_envs=64, rng=np.random.default_rng(6))
    np.testing.assert_array_equal(a.spur_e_flex, b.spur_e_flex)
    assert not np.allclose(a.spur_e_flex, c.spur_e_flex)


def test_ellipsoid_subset_leaves_other_knobs_uniform_over_box():
    me = _parse(_block(ellipsoid_knobs=[1, 3]))
    n = 40000
    s = sample_material_ellipsoid(me, num_envs=n, rng=np.random.default_rng(2))
    x = _to_sampling_coords(me, s)
    lo, hi = np.asarray(me.lower), np.asarray(me.upper)
    for j in (0, 2, 4, 5, 6, 7, 8):
        u = (x[:, j] - lo[j]) / (hi[j] - lo[j])
        assert u.mean() == pytest.approx(0.5, abs=0.01)
        assert u.std() == pytest.approx(1 / math.sqrt(12), abs=0.01)
    sub = np.asarray(me.covariance)[np.ix_([1, 3], [1, 3])]
    d = x[:, [1, 3]] - np.asarray(me.mean)[[1, 3]]
    m = np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(sub), d))
    assert (m <= me.radius + 1e-9).all()


def test_unreachable_box_raises_instead_of_looping():
    """A box a hair wide along one knob leaves ~1e-4 of the ellipsoid inside it."""
    b = _block()
    b["lower"][1], b["upper"][1] = 7.4 - 1e-4, 7.4 + 1e-4
    me = _parse(b)
    with pytest.raises(RuntimeError, match="acceptance"):
        sample_material_ellipsoid(me, num_envs=100, rng=np.random.default_rng(0))


def _fixed_block(**fixed) -> dict:
    b = _block()
    b["fixed"] = dict(fixed)
    return b


def test_fixed_knobs_are_exact_constants_and_draws_stay_in_full_ellipsoid():
    me = _parse(_fixed_block(spur_e_axial=1e9, stem_e_axial=1e9))
    s = sample_material_ellipsoid(me, num_envs=4000, rng=np.random.default_rng(0))
    assert (s.spur_e_axial == 1e9).all() and (s.stem_e_axial == 1e9).all()
    x = _to_sampling_coords(me, s)
    assert (_maha(me, x) <= me.radius + 1e-9).all()
    lo, hi = np.asarray(me.lower), np.asarray(me.upper)
    assert ((x >= lo - 1e-12) & (x <= hi + 1e-12)).all()


def test_fixed_slice_mean_matches_conditional_mean():
    b = _fixed_block(spur_e_axial=10**8.8)
    b["lower"] = [m - 50 for m in b["mean"]]
    b["upper"] = [m + 50 for m in b["mean"]]
    me = _parse(b)
    s = sample_material_ellipsoid(me, num_envs=60000, rng=np.random.default_rng(1))
    x = _to_sampling_coords(me, s)
    mu, cov = np.asarray(me.mean), np.asarray(me.covariance)
    f, r = [3], [j for j in range(9) if j != 3]
    cond = mu[r] + cov[np.ix_(r, f)] @ np.linalg.solve(cov[np.ix_(f, f)], np.array([8.8 - mu[3]]))
    # uniform in a symmetric ellipsoid slice: mean is the slice centre
    np.testing.assert_allclose(x[:, r].mean(0), cond, atol=0.02)


def test_fixed_outside_ellipsoid_is_rejected_at_parse():
    # axial mean is 9.0 / 8.5 with sd 0.7; 5.0 is >5 sd away on a 4.113 radius
    with pytest.raises(ValueError, match="fixed"):
        _parse(_fixed_block(spur_e_axial=1e5))


@pytest.mark.parametrize("fixed", [{"nope": 1.0}, {"spur_e_axial": 1e12}, {"spur_zeta": 2.0}])
def test_fixed_rejects_unknown_or_out_of_box(fixed):
    with pytest.raises(ValueError, match="fixed"):
        _parse(_fixed_block(**fixed))


def test_fixed_empty_means_unchanged_behaviour():
    a = sample_material_ellipsoid(_parse(_block()), num_envs=50, rng=np.random.default_rng(5))
    b0 = _block()
    b0["fixed"] = {}
    b = sample_material_ellipsoid(_parse(b0), num_envs=50, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a.spur_e_flex, b.spur_e_flex)


# --------------------------------------------------------------------------- params override


@pytest.fixture(scope="module")
def f1_params():
    ranges = load_ranges(_F1)
    return sample_heterogeneous_params_list(ranges, topology_seed=11, num_envs=6)


def test_override_sets_spur_stem_material_and_keeps_derived_consistent(f1_params):
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=len(f1_params), rng=np.random.default_rng(0))
    out = apply_material_ellipsoid_to_params(f1_params, s)
    assert len(out) == len(f1_params)
    for i, (old, new) in enumerate(zip(f1_params, out)):
        for seg, ef, ea, z in (
            ("spur", s.spur_e_flex, s.spur_e_axial, s.spur_zeta),
            ("stem", s.stem_e_flex, s.stem_e_axial, s.stem_zeta),
        ):
            r, o = getattr(new, seg), getattr(old, seg)
            assert r.flexural_modulus_pa == pytest.approx(ef[i])
            assert r.youngs_modulus_pa == pytest.approx(ea[i])
            assert r.damping_ratio == pytest.approx(z[i])
            ref = rod_params_from_material(
                ef[i], ea[i], z[i], o.length, o.radius, o.density, o.num_segments, o.direction,
                preload_chord_m=o.preload_chord_m, axial_preload_n=o.axial_preload_n,
            )
            assert r.bend_stiffness == pytest.approx(ref.bend_stiffness)
            assert r.stretch_stiffness == pytest.approx(ref.stretch_stiffness)
            assert r.bend_damping == pytest.approx(ref.bend_damping)
            assert r.radius == o.radius and r.density == o.density and r.direction == o.direction
        assert new.apple_radius == old.apple_radius
        assert new.primary == old.primary


def test_override_does_not_mutate_inputs(f1_params):
    before = copy.deepcopy(f1_params)
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=len(f1_params), rng=np.random.default_rng(0))
    apply_material_ellipsoid_to_params(f1_params, s)
    assert f1_params == before


def test_override_length_mismatch_raises(f1_params):
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=len(f1_params) + 1, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="envs"):
        apply_material_ellipsoid_to_params(f1_params, s)


def test_support_sample_matches_ellipsoid_draw():
    me = _parse(_block())
    s = sample_material_ellipsoid(me, num_envs=32, rng=np.random.default_rng(0))
    sup = s.to_support_sample()
    np.testing.assert_allclose(sup.kp, s.kp, rtol=1e-6)
    np.testing.assert_allclose(sup.roll_kp, s.roll_kp, rtol=1e-6)
    np.testing.assert_allclose(sup.zeta, s.joint_zeta, rtol=1e-6)
    assert sup.kp.dtype == np.float32


def test_worlds_helper_returns_none_without_block():
    ranges = {"sim_build": {"vic_gains": {"linear_k": 1, "linear_d": 1, "angular_k": 1, "angular_d": 1}}}
    assert material_ellipsoid_worlds(ranges, num_envs=2, topology_seed=0, rng=np.random.default_rng(0)) is None


# --------------------------------------------------------------------------- shipped fixture

_F1_ELLIPSOID = _F1.with_name("fruiting_system_ranges_rl_harvest_true_f1_ellipsoid.json")


def test_shipped_ellipsoid_fixture_end_to_end():
    ranges = load_ranges(_F1_ELLIPSOID)
    sim_build = parse_sim_build(ranges)
    assert sim_build.material_ellipsoid is not None and sim_build.support_dr is not None
    params, sample = material_ellipsoid_worlds(ranges, num_envs=200, topology_seed=7, rng=np.random.default_rng(0))
    assert len(params) == 200
    me = sim_build.material_ellipsoid
    for i in (0, 99, 199):
        assert params[i].spur.flexural_modulus_pa == pytest.approx(sample.spur_e_flex[i])
        assert params[i].stem.youngs_modulus_pa == pytest.approx(sample.stem_e_axial[i])
    assert (sample.kp >= 10 ** me.lower[0] - 1e-6).all() and (sample.kp <= 10 ** me.upper[0] + 1e-6).all()
    assert (sample.joint_zeta >= 0).all() and (sample.joint_zeta <= 1).all()
    # geometry still comes from the per-knob ranges, untouched by the ellipsoid
    lengths = np.array([p.spur.length for p in params])
    r = ranges["spur"]["length"]
    assert (lengths >= r["min"] - 1e-9).all() and (lengths <= r["max"] + 1e-9).all()


def test_f1_fixture_has_no_ellipsoid_block():
    assert parse_sim_build(load_ranges(_F1)).material_ellipsoid is None


# --------------------------------------------------------------------------- box baseline fixture

_F1_BOX = _F1.with_name("fruiting_system_ranges_rl_harvest_true_f1_box.json")


def test_box_fixture_spans_exactly_the_ellipsoid_search_box_and_keeps_geometry():
    ell, box = load_ranges(_F1_ELLIPSOID), load_ranges(_F1_BOX)
    me = parse_sim_build(ell).material_ellipsoid
    assert parse_sim_build(box).material_ellipsoid is None
    sd = parse_sim_build(box).support_dr
    lo, hi = np.asarray(me.lower), np.asarray(me.upper)
    assert (sd.kp.min, sd.kp.max) == pytest.approx((10 ** lo[0], 10 ** hi[0]))
    assert (sd.roll_kp.min, sd.roll_kp.max) == pytest.approx((10 ** lo[5], 10 ** hi[5]))
    assert (sd.zeta.min, sd.zeta.max) == pytest.approx((lo[8], hi[8]))
    for seg, (ef, ea, z) in (("spur", (1, 3, 6)), ("stem", (2, 4, 7))):
        for key, j in (("flexural_modulus_pa", ef), ("youngs_modulus_pa", ea)):
            r = box[seg][key]
            assert (r["min"], r["max"]) == pytest.approx((10 ** lo[j], 10 ** hi[j])) and r["scale"] == "log"
        assert (box[seg]["damping_ratio"]["min"], box[seg]["damping_ratio"]["max"]) == pytest.approx((lo[z], hi[z]))
        for key in ("length", "radius", "elevation_delta_deg", "lateral_delta_deg"):
            assert box[seg][key] == ell[seg][key]
    assert box["apple"] == ell["apple"] and box["primary"] == ell["primary"]


def test_box_fixture_samples_are_flat_across_the_box_and_contain_every_ellipsoid_draw():
    box = load_ranges(_F1_BOX)
    params = sample_heterogeneous_params_list(box, topology_seed=5, num_envs=3000)
    e = np.log10([p.spur.youngs_modulus_pa for p in params])
    u = (e - 5.0) / 5.0
    assert u.min() < 0.02 and u.max() > 0.98 and u.mean() == pytest.approx(0.5, abs=0.02)
    z = np.array([p.stem.damping_ratio for p in params])
    assert z.min() < 0.02 and z.max() > 0.98 and z.mean() == pytest.approx(0.5, abs=0.02)
    me = parse_sim_build(load_ranges(_F1_ELLIPSOID)).material_ellipsoid
    s = sample_material_ellipsoid(me, num_envs=2000, rng=np.random.default_rng(0))
    for seg, arr in (("spur", s.spur_e_axial), ("stem", s.stem_e_axial)):
        r = box[seg]["youngs_modulus_pa"]
        assert arr.min() >= r["min"] and arr.max() <= r["max"]
