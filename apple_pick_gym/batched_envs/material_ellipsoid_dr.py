"""Joint material DR: uniform draws inside a pooled sys-ID ellipsoid, clipped to the CMA search box.

The nine sys-ID material knobs (support kp / roll_kp / joint zeta and the spur / stem flexural
modulus, axial modulus and zeta) are drawn jointly from ``sim_build.material_ellipsoid`` (see
``apple_pick_sim.fruiting_system.params.MaterialEllipsoid``): uniform over
``{x : (x - mu)^T Sigma^-1 (x - mu) <= R^2}`` intersected with the CMA search box, in log10
coordinates for the stiffness knobs and linear coordinates for the zetas. Rejection to the box is
exact, so draws are uniform on the intersection.

Direction and radius follow Muller's method: a normalised Gaussian vector gives a uniform
direction, ``R * U**(1/d)`` makes the draw uniform in volume, and ``mu + L z`` (``L`` the Cholesky
factor of Sigma) maps the unit ball to the ellipsoid.

Support kp / roll_kp / zeta go through the existing ``support_dr_sample`` hook
(:class:`~apple_pick_gym.batched_envs.support_joint_dr.SupportJointDRSample`); the spur / stem
moduli and zetas are written into the per-env :class:`FruitingSystemParams`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from apple_pick_sim.fruiting_system.params import (
    MATERIAL_ELLIPSOID_KNOBS,
    FruitingSystemParams,
    MaterialEllipsoid,
    parse_sim_build,
    rod_params_from_material,
    sample_heterogeneous_params_list,
)

if TYPE_CHECKING:
    from apple_pick_gym.batched_envs.support_joint_dr import SupportJointDRSample

_OVERSAMPLE = 20.0  # first-round draws per needed sample; the 9-D ellipsoid keeps ~10% inside the box


@dataclasses.dataclass(frozen=True)
class MaterialEllipsoidSample:
    """Per-env material draws in physical units (Pa, N/m, N*m/rad, dimensionless zeta)."""

    kp: np.ndarray
    spur_e_flex: np.ndarray
    stem_e_flex: np.ndarray
    spur_e_axial: np.ndarray
    stem_e_axial: np.ndarray
    roll_kp: np.ndarray
    spur_zeta: np.ndarray
    stem_zeta: np.ndarray
    joint_zeta: np.ndarray

    def __len__(self) -> int:
        return int(self.kp.shape[0])

    def to_support_sample(self) -> "SupportJointDRSample":
        """The support-joint part, in the form ``apple_pick_vic_harvest_env`` already consumes."""
        from apple_pick_gym.batched_envs.support_joint_dr import SupportJointDRSample

        return SupportJointDRSample(
            kp=self.kp.astype(np.float32),
            roll_kp=self.roll_kp.astype(np.float32),
            zeta=self.joint_zeta.astype(np.float32),
        )


def _ball(n: int, d: int, radius: float, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z * (radius * rng.random(n) ** (1.0 / d))[:, None]


def sample_material_ellipsoid(
    block: MaterialEllipsoid,
    *,
    num_envs: int,
    rng: np.random.Generator,
    min_acceptance: float = 0.01,
) -> MaterialEllipsoidSample:
    """Draw ``num_envs`` joint material samples (pure function of ``rng``).

    Raises ``RuntimeError`` when the ellipsoid barely overlaps the box (accepted fraction below
    ``min_acceptance``) instead of looping for a very long time.
    """
    n = int(num_envs)
    if n < 1:
        raise ValueError("num_envs must be >= 1")
    mean = np.asarray(block.mean, dtype=np.float64)
    lower = np.asarray(block.lower, dtype=np.float64)
    upper = np.asarray(block.upper, dtype=np.float64)
    cov_full = np.asarray(block.covariance, dtype=np.float64)
    fixed = dict(block.fixed)
    idx = [j for j in block.ellipsoid_knobs if j not in fixed]  # free ellipsoid coordinates
    fe = [j for j in block.ellipsoid_knobs if j in fixed]  # fixed coordinates that sit in the ellipsoid
    radius = block.radius
    if fe:
        # Slice of the ellipsoid at x_f: an ellipsoid in the free coordinates with the conditional
        # mean / covariance and radius^2 reduced by the fixed part's Mahalanobis distance.
        s_ff = cov_full[np.ix_(fe, fe)]
        d_f = np.array([fixed[j] - mean[j] for j in fe])
        gain = np.linalg.solve(s_ff, cov_full[np.ix_(fe, idx)]).T  # S_rf S_ff^-1
        cond_mean = mean[idx] + gain @ d_f
        cond_cov = cov_full[np.ix_(idx, idx)] - gain @ cov_full[np.ix_(fe, idx)]
        radius = float(np.sqrt(block.radius**2 - d_f @ np.linalg.solve(s_ff, d_f)))
    else:
        cond_mean, cond_cov = mean[idx], cov_full[np.ix_(idx, idx)]
    chol = np.linalg.cholesky(0.5 * (cond_cov + cond_cov.T)) if idx else np.zeros((0, 0))

    kept: list[np.ndarray] = []
    have = drawn = 0
    while have < n:
        m = max(256, int(np.ceil(_OVERSAMPLE * (n - have))))
        y = cond_mean + _ball(m, len(idx), radius, rng) @ chol.T
        ok = np.all((y >= lower[idx]) & (y <= upper[idx]), axis=1)
        drawn += m
        have += int(ok.sum())
        kept.append(y[ok])
        if have < n and drawn >= 20000 and have / drawn < min_acceptance:
            raise RuntimeError(
                f"material ellipsoid acceptance {have / drawn:.4f} < {min_acceptance} after {drawn} draws: "
                "the ellipsoid barely overlaps the search box"
            )
    x = np.empty((n, len(MATERIAL_ELLIPSOID_KNOBS)), dtype=np.float64)
    x[:, idx] = np.concatenate(kept, axis=0)[:n]
    for j, v in fixed.items():
        x[:, j] = v
    rest = [j for j in range(x.shape[1]) if j not in set(idx) and j not in fixed]
    if rest:
        x[:, rest] = lower[rest] + rng.random((n, len(rest))) * (upper[rest] - lower[rest])
    for j, scale in enumerate(block.scale):
        if scale == "log":
            x[:, j] = 10.0 ** x[:, j]
    return MaterialEllipsoidSample(**{name: x[:, j].copy() for j, name in enumerate(MATERIAL_ELLIPSOID_KNOBS)})


def apply_material_ellipsoid_to_params(
    params_list: Sequence[FruitingSystemParams], sample: MaterialEllipsoidSample
) -> list[FruitingSystemParams]:
    """Return copies with spur / stem flexural modulus, axial modulus and zeta set from ``sample``.

    Derived stiffness and damping are re-derived with :func:`rod_params_from_material`; geometry,
    density, direction and any axial preload spec are kept (a preloaded rod re-solves its rest
    length against the new axial modulus, as ``set_rod_youngs_modulus`` does).
    """
    if len(params_list) != len(sample):
        raise ValueError(f"sample has {len(sample)} envs, params_list has {len(params_list)}")
    out: list[FruitingSystemParams] = []
    for i, params in enumerate(params_list):
        rods = {}
        for seg, e_flex, e_axial, zeta in (
            ("spur", sample.spur_e_flex, sample.spur_e_axial, sample.spur_zeta),
            ("stem", sample.stem_e_flex, sample.stem_e_axial, sample.stem_zeta),
        ):
            rod = getattr(params, seg)
            if rod is None:
                raise ValueError(f"env {i}: segment {seg!r} is disabled, cannot apply material ellipsoid")
            rods[seg] = rod_params_from_material(
                float(e_flex[i]),
                float(e_axial[i]),
                float(zeta[i]),
                rod.length,
                rod.radius,
                rod.density,
                rod.num_segments,
                rod.direction,
                preload_chord_m=rod.preload_chord_m,
                axial_preload_n=rod.axial_preload_n,
            )
        out.append(dataclasses.replace(params, **rods))
    return out


def material_ellipsoid_worlds(
    ranges: dict,
    *,
    num_envs: int,
    topology_seed: int,
    rng: np.random.Generator,
) -> tuple[list[FruitingSystemParams], MaterialEllipsoidSample] | None:
    """Per-env params with the ellipsoid materials applied, plus the draw; ``None`` without a block.

    Geometry comes from the fixture's per-knob ranges (``sample_heterogeneous_params_list``), the
    nine material knobs from the ellipsoid. Pass ``sample.to_support_sample()`` as the env's
    ``support_dr_sample`` and the list as ``per_env_params``.
    """
    sim_build = parse_sim_build(ranges)
    if sim_build is None or sim_build.material_ellipsoid is None:
        return None
    sample = sample_material_ellipsoid(sim_build.material_ellipsoid, num_envs=int(num_envs), rng=rng)
    base = sample_heterogeneous_params_list(ranges, topology_seed=int(topology_seed), num_envs=int(num_envs))
    return apply_material_ellipsoid_to_params(base, sample), sample
