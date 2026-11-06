"""CMA-ES / Young's-modulus candidate helpers for batched sys-ID (V.5.2).

Owns material candidate maps, bounded pycma construction, synchronized
generation waves, and fit reporting for the separate CMA-ES entry point.
"""

from __future__ import annotations

import math
import os
import pickle
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import cloudpickle
import cma
import numpy as np

from apple_pick_sim.coupled_fruiting.batched_heterogeneous_config import (
    BatchedHeterogeneousCoupledSimConfig,
)
from apple_pick_sim.fruiting_system import params as fs
from apple_pick_sim.fruiting_system.params import FruitingSystemParams
from apple_pick_sim.system_id.batched_digital_twin_init import (
    gripper_proxy_from_episode_metadata,
    gripper_proxy_for_real_batched_replay,
    true_params_for_structure,
)
from apple_pick_sim.system_id.holdout_gates import FORCE_FLOOR_N
from apple_pick_sim.system_id.mmd_features import mean_hold_block_errors
from apple_pick_sim.system_id.paired_residual import (
    DEFAULT_FORCE_WEIGHT,
    DEFAULT_TORQUE_WEIGHT,
    score_candidate_paired,
)
from apple_pick_sim.system_id.wasserstein import (
    WassersteinScoringContext,
    prepare_gt_wasserstein_scoring_context,
    score_candidate_wasserstein_complete,
)
from apple_pick_gym.batched_envs.batched_sysid_mmd_grid import (
    UNSTABLE_DISQUALIFY_THRESHOLD,
    direction_episodes_from_collectors,
    list_usable_direction_indices,
    load_episode_metadata_for_directions,
    load_recorded_episodes_for_structure,
    replay_candidates_for_structure,
    replay_instability_fraction_all_frames,
    resolve_direction_indices,
)
from apple_pick_gym.batched_envs.batched_sysid_multi_replay import (
    MultiStructureReplayDiagnostics,
    ReplayFusionIncompatible,
    ReplaySlotKey,
    ReplayStructureRequest,
    SysIdReplayCancelled,
    build_replay_candidate_blocks,
    replay_multi_structure_candidate_blocks,
)
from apple_pick_gym.batched_envs.real_batched_replay_build import (
    dataset_declares_vic_pose,
)

if TYPE_CHECKING:
    from apple_pick_sim.system_id.batched_trajectory_store import BatchedSysIdDataset

CMA_OPTIMIZER_CHECKPOINT_FILENAME = "cma_optimizer_checkpoint.pkl"
CMA_CHECKPOINT_VERSION = 1

DEFAULT_INITIAL_SIGMA_LOG10 = 1.0
_UINT32_MOD = 2**32


class YoungsModulusCandidate(NamedTuple):
    """One material candidate: Young's modulus (Pa) for primary, spur, stem."""

    primary: float
    spur: float
    stem: float

    def apply_to(self, base: FruitingSystemParams) -> FruitingSystemParams:
        """Return a copy with candidate ``E`` re-derived into VBD knobs.

        Only ``primary``, ``spur``, and ``stem`` are updated when present on
        ``base``. ``secondary`` (and any other fields) are left unchanged.
        Geometry and ``damping_ratio`` are frozen; axial ``youngs_modulus_pa`` unchanged.
        """
        out = base
        for segment, value in (
            ("primary", self.primary),
            ("spur", self.spur),
            ("stem", self.stem),
        ):
            if getattr(base, segment) is not None:
                out = fs.set_rod_flexural_modulus(out, segment, float(value))
        return out

    def short_label(self) -> str:
        """Compact legend label."""
        return (
            f"log10=({math.log10(self.primary):.2f},"
            f"{math.log10(self.spur):.2f},"
            f"{math.log10(self.stem):.2f})"
        )


def iter_youngs_modulus_candidates(
    *,
    primary_values: Sequence[float],
    spur_values: Sequence[float],
    stem_values: Sequence[float],
) -> Iterable[YoungsModulusCandidate]:
    """Yield Young's-modulus grid candidates in Cartesian product order."""
    for primary, spur, stem in product(primary_values, spur_values, stem_values):
        yield YoungsModulusCandidate(
            primary=float(primary),
            spur=float(spur),
            stem=float(stem),
        )


def candidates_from_log10_e(
    log10_e: Sequence[float],
) -> YoungsModulusCandidate:
    """Map ``log10([E_primary, E_spur, E_stem])`` to a physical candidate."""
    if len(log10_e) != 3:
        raise ValueError(f"log10_e must have length 3, got {len(log10_e)}")
    return YoungsModulusCandidate(
        primary=10.0 ** float(log10_e[0]),
        spur=10.0 ** float(log10_e[1]),
        stem=10.0 ** float(log10_e[2]),
    )


def log10_e_from_params(params: FruitingSystemParams) -> tuple[float, float, float]:
    """Extract ``log10(E)`` for primary, spur, stem (hard error if missing)."""
    if params.primary is None or params.spur is None or params.stem is None:
        raise ValueError(
            "params must include primary, spur, and stem rods for log10_e_from_params"
        )
    return (
        math.log10(float(params.primary.flexural_modulus_pa)),
        math.log10(float(params.spur.flexural_modulus_pa)),
        math.log10(float(params.stem.flexural_modulus_pa)),
    )


def youngs_modulus_candidate_from_params(
    params: FruitingSystemParams,
) -> YoungsModulusCandidate:
    """Build a candidate from absolute ``E`` on primary/spur/stem."""
    if params.primary is None or params.spur is None or params.stem is None:
        raise ValueError(
            "params must include primary, spur, and stem rods"
        )
    return YoungsModulusCandidate(
        primary=float(params.primary.flexural_modulus_pa),
        spur=float(params.spur.flexural_modulus_pa),
        stem=float(params.stem.flexural_modulus_pa),
    )


def _candidate_stiffness_diagnostics(candidate: Any) -> dict[str, float]:
    """Diagnostic-only stiffness map recorded on Wasserstein scoring results.

    Not consumed by the Sinkhorn math itself; only ``SupportKpYoungsCandidate``
    (support_kp, spur, stem) and ``YoungsModulusCandidate`` (primary, spur,
    stem) are expected here.
    """
    support_kp = getattr(candidate, "support_kp", None)
    if support_kp is not None:
        diag = {
            "support_kp": float(support_kp),
            "spur_e_pa": float(candidate.spur),
            "stem_e_pa": float(candidate.stem),
        }
        spur_youngs = getattr(candidate, "spur_youngs", None)
        stem_youngs = getattr(candidate, "stem_youngs", None)
        if spur_youngs is not None:
            diag["spur_youngs_e_pa"] = float(spur_youngs)
        if stem_youngs is not None:
            diag["stem_youngs_e_pa"] = float(stem_youngs)
        return diag
    return {
        "primary_e_pa": float(candidate.primary),
        "spur_e_pa": float(candidate.spur),
        "stem_e_pa": float(candidate.stem),
    }


def gt_youngs_modulus_candidate_from_structure(
    dataset: BatchedSysIdDataset,
    structure_idx: int,
) -> YoungsModulusCandidate:
    return youngs_modulus_candidate_from_params(
        true_params_for_structure(dataset, int(structure_idx))
    )


def youngs_modulus_values_match(
    left: YoungsModulusCandidate,
    right: YoungsModulusCandidate,
    *,
    log10_atol: float = 1e-9,
) -> bool:
    """True when every slot matches: positive values in log10, unset slots as unset.

    Optional slots (axial moduli, roll kp, ζ, density) are ``None`` when unset; a
    slot set on one side only is a mismatch. ζ slots are linear in ``[0, 1]`` and
    may be exactly 0, so non-positive values compare by absolute tolerance.
    """

    def _slot_match(a: float | None, b: float | None) -> bool:
        if a is None or b is None:
            return a is None and b is None
        a, b = float(a), float(b)
        if a > 0.0 and b > 0.0:
            return math.isclose(
                math.log10(a), math.log10(b), rel_tol=0.0, abs_tol=log10_atol
            )
        return math.isclose(a, b, rel_tol=0.0, abs_tol=log10_atol)

    return all(_slot_match(a, b) for a, b in zip(left, right, strict=True))


def maybe_include_gt_candidate(
    candidates: Sequence[YoungsModulusCandidate],
    gt: YoungsModulusCandidate,
    *,
    include_gt: bool,
) -> list[YoungsModulusCandidate]:
    items = list(candidates)
    if not include_gt or any(youngs_modulus_values_match(item, gt) for item in items):
        return items
    return [*items, gt]


class SupportKpYoungsCandidate(NamedTuple):
    """One sys-ID candidate: support k_p plus spur/stem flexural and axial moduli (Pa).

    Length-9 CMA also carries spur/stem rod ``damping_ratio`` and support-joint ζ
    as linear coordinates in ``[0, 1]``. Length-10 CMA additionally carries the
    primary rod's absolute ``density_kg_m3`` (log10), so the primary's self-weight
    is searched instead of assumed from a catalog default.
    """

    support_kp: float
    spur: float
    stem: float
    spur_youngs: float | None = None
    stem_youngs: float | None = None
    support_roll_kp: float | None = None
    spur_damping_ratio: float | None = None
    stem_damping_ratio: float | None = None
    support_joint_zeta: float | None = None
    primary_density: float | None = None

    def apply_to(self, base: FruitingSystemParams) -> FruitingSystemParams:
        """Return a copy with spur/stem flexural (and optional axial) moduli re-derived.

        Primary's density is applied when ``primary_density`` is set (its modulus
        is otherwise left unchanged, since primary bending is treated as
        negligible). Secondary is left unchanged. ``support_kp``,
        ``support_roll_kp``, and ``support_joint_zeta`` are not applied here —
        fused replay patches support joints per env.
        """
        out = base
        for segment, value in (
            ("spur", self.spur),
            ("stem", self.stem),
        ):
            if getattr(base, segment) is not None:
                out = fs.set_rod_flexural_modulus(out, segment, float(value))
        if self.spur_youngs is not None and base.spur is not None:
            out = fs.set_rod_youngs_modulus(out, "spur", float(self.spur_youngs))
        if self.stem_youngs is not None and base.stem is not None:
            out = fs.set_rod_youngs_modulus(out, "stem", float(self.stem_youngs))
        if self.spur_damping_ratio is not None and base.spur is not None:
            out = fs.set_rod_damping_ratio(out, "spur", float(self.spur_damping_ratio))
        if self.stem_damping_ratio is not None and base.stem is not None:
            out = fs.set_rod_damping_ratio(out, "stem", float(self.stem_damping_ratio))
        if self.primary_density is not None and base.primary is not None:
            out = fs.set_rod_density(out, "primary", float(self.primary_density))
        return out

    def short_label(self) -> str:
        """Compact legend label."""
        parts = [
            f"{math.log10(self.support_kp):.2f}",
            f"{math.log10(self.spur):.2f}",
            f"{math.log10(self.stem):.2f}",
        ]
        if self.support_roll_kp is not None:
            parts.append(f"{math.log10(self.support_roll_kp):.2f}")
        if self.spur_damping_ratio is not None:
            parts.append(f"ζs={float(self.spur_damping_ratio):.2f}")
        if self.stem_damping_ratio is not None:
            parts.append(f"ζt={float(self.stem_damping_ratio):.2f}")
        if self.support_joint_zeta is not None:
            parts.append(f"ζj={float(self.support_joint_zeta):.2f}")
        if self.primary_density is not None:
            parts.append(f"ρp={float(self.primary_density):.1f}")
        return f"log10=({','.join(parts)})"


def _validate_unit_interval_zeta(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


def candidates_from_log10_vector(
    log10_vector: Sequence[float],
) -> SupportKpYoungsCandidate:
    """Map phenotype vector to a physical candidate.

    Length 3: ``(k_p, E_flex_spur, E_flex_stem)`` with axial moduli unchanged.
    Length 5: adds ``(E_youngs_spur, E_youngs_stem)``.
    Length 6: adds ``support_roll_kp`` (N·m/rad) after axial moduli (log10).
    Length 9: adds linear ``spur_damping_ratio``, ``stem_damping_ratio``,
    ``support_joint_zeta`` in ``[0, 1]`` after roll (dims 0–5 remain log10).
    Length 10: adds ``primary_density`` (kg/m³, log10) after the damping ratios.
    """
    n = len(log10_vector)
    if n not in (3, 5, 6, 9, 10):
        raise ValueError(
            f"log10_vector must have length 3, 5, 6, 9, or 10, got {n}"
        )
    spur_youngs = None
    stem_youngs = None
    support_roll_kp = None
    spur_damping_ratio = None
    stem_damping_ratio = None
    support_joint_zeta = None
    primary_density = None
    if n >= 5:
        spur_youngs = 10.0 ** float(log10_vector[3])
        stem_youngs = 10.0 ** float(log10_vector[4])
    if n >= 6:
        support_roll_kp = 10.0 ** float(log10_vector[5])
    if n >= 9:
        spur_damping_ratio = _validate_unit_interval_zeta(
            "spur_damping_ratio", log10_vector[6]
        )
        stem_damping_ratio = _validate_unit_interval_zeta(
            "stem_damping_ratio", log10_vector[7]
        )
        support_joint_zeta = _validate_unit_interval_zeta(
            "support_joint_zeta", log10_vector[8]
        )
    if n == 10:
        primary_density = 10.0 ** float(log10_vector[9])
    return SupportKpYoungsCandidate(
        support_kp=10.0 ** float(log10_vector[0]),
        spur=10.0 ** float(log10_vector[1]),
        stem=10.0 ** float(log10_vector[2]),
        spur_youngs=spur_youngs,
        stem_youngs=stem_youngs,
        support_roll_kp=support_roll_kp,
        spur_damping_ratio=spur_damping_ratio,
        stem_damping_ratio=stem_damping_ratio,
        support_joint_zeta=support_joint_zeta,
        primary_density=primary_density,
    )


def log10_vector_from_candidate(
    candidate: SupportKpYoungsCandidate,
) -> tuple[float, ...]:
    """Extract phenotype; 5/6/9/10-tuple when axial/roll/damping/density set."""
    base = (
        math.log10(float(candidate.support_kp)),
        math.log10(float(candidate.spur)),
        math.log10(float(candidate.stem)),
    )
    has_damping = (
        candidate.spur_damping_ratio is not None
        or candidate.stem_damping_ratio is not None
        or candidate.support_joint_zeta is not None
    )
    has_density = candidate.primary_density is not None
    if candidate.spur_youngs is None and candidate.stem_youngs is None:
        if candidate.support_roll_kp is not None or has_damping or has_density:
            raise ValueError(
                "support_roll_kp / damping ratios / primary_density require "
                "axial moduli on SupportKpYoungsCandidate"
            )
        return base
    if candidate.spur_youngs is None or candidate.stem_youngs is None:
        raise ValueError("partial axial moduli on SupportKpYoungsCandidate")
    axial = (
        *base,
        math.log10(float(candidate.spur_youngs)),
        math.log10(float(candidate.stem_youngs)),
    )
    if candidate.support_roll_kp is None:
        if has_damping or has_density:
            raise ValueError(
                "damping ratios / primary_density require support_roll_kp on "
                "SupportKpYoungsCandidate"
            )
        return axial
    roll = (*axial, math.log10(float(candidate.support_roll_kp)))
    if not has_damping:
        if has_density:
            raise ValueError(
                "primary_density requires damping ratios on SupportKpYoungsCandidate"
            )
        return roll
    if (
        candidate.spur_damping_ratio is None
        or candidate.stem_damping_ratio is None
        or candidate.support_joint_zeta is None
    ):
        raise ValueError("partial damping ratios on SupportKpYoungsCandidate")
    damping = (
        *roll,
        float(candidate.spur_damping_ratio),
        float(candidate.stem_damping_ratio),
        float(candidate.support_joint_zeta),
    )
    if not has_density:
        return damping
    return (*damping, math.log10(float(candidate.primary_density)))


DEFAULT_SUPPORT_ROLL_KP_LOG10_MIDPOINT = math.log10(0.75)
DEFAULT_DAMPING_RATIO_MIDPOINT = 0.5
DEFAULT_PRIMARY_DENSITY_LOG10_MIDPOINT = math.log10(750.0)


def iter_support_kp_youngs_candidates(
    *,
    support_kp_values: Sequence[float],
    spur_values: Sequence[float],
    stem_values: Sequence[float],
) -> Iterable[SupportKpYoungsCandidate]:
    """Yield support-k_p x spur-E x stem-E grid candidates (Cartesian order)."""
    for support_kp, spur, stem in product(support_kp_values, spur_values, stem_values):
        yield SupportKpYoungsCandidate(
            support_kp=float(support_kp),
            spur=float(spur),
            stem=float(stem),
        )


def gt_support_kp_from_dataset(dataset: BatchedSysIdDataset) -> float:
    """Read dataset-level GT support k_p from ``manifest['collection']['sim_config']``.

  ``joint_angular_kp_overrides``/``joint_linear_kp_overrides`` are a single
  build-time config for the whole collection run, not per-structure.
  """
    dataset_path = str(dataset.dataset_dir)
    sim_config = dataset.manifest.get("collection", {}).get("sim_config")
    if sim_config is None:
        raise ValueError(
            f"manifest collection.sim_config missing in dataset {dataset_path}"
        )

    angular = sim_config.get("joint_angular_kp_overrides")
    linear = sim_config.get("joint_linear_kp_overrides")
    if not isinstance(angular, Mapping) or "support" not in angular:
        raise ValueError(
            f"joint_angular_kp_overrides['support'] missing in dataset {dataset_path}"
        )
    if not isinstance(linear, Mapping) or "support" not in linear:
        raise ValueError(
            f"joint_linear_kp_overrides['support'] missing in dataset {dataset_path}"
        )

    ang_kp = float(angular["support"])
    lin_kp = float(linear["support"])
    if not math.isclose(ang_kp, lin_kp, rel_tol=1e-9):
        raise ValueError(
            f"support joint_angular_kp_overrides ({ang_kp}) disagrees with "
            f"joint_linear_kp_overrides ({lin_kp}) in dataset {dataset_path}"
        )
    return ang_kp


def gt_support_kp_youngs_candidate_from_structure(
    dataset: BatchedSysIdDataset,
    structure_idx: int,
) -> SupportKpYoungsCandidate:
    params = true_params_for_structure(dataset, int(structure_idx))
    if params.spur is None or params.stem is None:
        raise ValueError(
            "params must include spur and stem rods for "
            "gt_support_kp_youngs_candidate_from_structure"
        )
    return SupportKpYoungsCandidate(
        support_kp=gt_support_kp_from_dataset(dataset),
        spur=float(params.spur.flexural_modulus_pa),
        stem=float(params.stem.flexural_modulus_pa),
        spur_youngs=float(params.spur.youngs_modulus_pa),
        stem_youngs=float(params.stem.youngs_modulus_pa),
    )


@dataclass(frozen=True)
class SegmentYoungsModulusBounds:
    physical_min_pa: float
    physical_max_pa: float
    log10_min: float
    log10_max: float
    log10_midpoint: float


@dataclass(frozen=True)
class YoungsModulusCmaBounds:
    primary: SegmentYoungsModulusBounds
    spur: SegmentYoungsModulusBounds
    stem: SegmentYoungsModulusBounds

    @property
    def support_kp(self) -> SegmentYoungsModulusBounds:
        """Alias for ``primary`` when this bounds triple is (support_kp, spur, stem)."""
        return self.primary

    @property
    def log10_lower(self) -> tuple[float, float, float]:
        return (
            self.primary.log10_min,
            self.spur.log10_min,
            self.stem.log10_min,
        )

    @property
    def log10_upper(self) -> tuple[float, float, float]:
        return (
            self.primary.log10_max,
            self.spur.log10_max,
            self.stem.log10_max,
        )

    @property
    def log10_midpoint(self) -> tuple[float, float, float]:
        return (
            self.primary.log10_midpoint,
            self.spur.log10_midpoint,
            self.stem.log10_midpoint,
        )


def _require_positive_finite_number(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if number <= 0.0:
        raise ValueError(f"{field} must be positive")
    return number


def _segment_youngs_bounds(ranges: Mapping[str, Any], segment: str) -> SegmentYoungsModulusBounds:
    segment_payload = ranges.get(segment)
    if not isinstance(segment_payload, Mapping):
        raise ValueError(f"{segment} flexural_modulus_pa bounds are missing")
    youngs = segment_payload.get("flexural_modulus_pa")
    if not isinstance(youngs, Mapping):
        raise ValueError(f"{segment} flexural_modulus_pa bounds are missing")
    if "min" not in youngs or "max" not in youngs:
        raise ValueError(f"{segment} flexural_modulus_pa bounds are missing")
    if youngs.get("min") is None or youngs.get("max") is None:
        raise ValueError(f"{segment} flexural_modulus_pa bounds are missing")
    physical_min = _require_positive_finite_number(
        youngs["min"], field=f"{segment}.flexural_modulus_pa.min"
    )
    physical_max = _require_positive_finite_number(
        youngs["max"], field=f"{segment}.flexural_modulus_pa.max"
    )
    if physical_min >= physical_max:
        raise ValueError(
            f"{segment} youngs_modulus_pa bounds must satisfy min < max"
        )
    log10_min = math.log10(physical_min)
    log10_max = math.log10(physical_max)
    return SegmentYoungsModulusBounds(
        physical_min_pa=physical_min,
        physical_max_pa=physical_max,
        log10_min=log10_min,
        log10_max=log10_max,
        log10_midpoint=0.5 * (log10_min + log10_max),
    )


def extract_youngs_modulus_cma_bounds(
    ranges: Mapping[str, Any],
) -> YoungsModulusCmaBounds:
    """Extract immutable primary/spur/stem Young's bounds from a ranges fixture."""
    return YoungsModulusCmaBounds(
        primary=_segment_youngs_bounds(ranges, "primary"),
        spur=_segment_youngs_bounds(ranges, "spur"),
        stem=_segment_youngs_bounds(ranges, "stem"),
    )


# Absolute support-k_p CMA search box (not a fixture epsilon-band): support
# joint k_p (shared angular+linear; kd uses dataset joint_damping_ratio) is a
# build-time sim_build scalar, not a per-structure DR quantity, so its CMA
# bounds are fixed constants.
DEFAULT_SUPPORT_KP_CMA_LOG10_LOWER = 2.0
DEFAULT_SUPPORT_KP_CMA_LOG10_UPPER = 6.0


def _absolute_segment_bounds(
    log10_min: float, log10_max: float
) -> SegmentYoungsModulusBounds:
    if not (math.isfinite(log10_min) and math.isfinite(log10_max)):
        raise ValueError("support_kp log10 bounds must be finite")
    if log10_min >= log10_max:
        raise ValueError("support_kp log10 bounds require log10_min < log10_max")
    return SegmentYoungsModulusBounds(
        physical_min_pa=10.0**log10_min,
        physical_max_pa=10.0**log10_max,
        log10_min=log10_min,
        log10_max=log10_max,
        log10_midpoint=0.5 * (log10_min + log10_max),
    )


def extract_support_kp_youngs_modulus_cma_bounds(
    ranges: Mapping[str, Any],
    *,
    support_kp_log10_lower: float = DEFAULT_SUPPORT_KP_CMA_LOG10_LOWER,
    support_kp_log10_upper: float = DEFAULT_SUPPORT_KP_CMA_LOG10_UPPER,
) -> YoungsModulusCmaBounds:
    """CMA bounds for ``(log10 support_kp, log10 E_spur, log10 E_stem)``.

    Support k_p uses an absolute safety box (default log10 ``[2, 6]``), never
    ``extract_youngs_modulus_cma_bounds(...).primary`` (fixture primary-E
    epsilon-bands) — support k_p is not a per-structure DR quantity. Spur/stem
    still come from the ranges fixture. Reuses :class:`YoungsModulusCmaBounds`
    with ``primary`` holding the support-k_p segment (see its ``support_kp``
    alias property).
    """
    return YoungsModulusCmaBounds(
        primary=_absolute_segment_bounds(
            support_kp_log10_lower, support_kp_log10_upper
        ),
        spur=_segment_youngs_bounds(ranges, "spur"),
        stem=_segment_youngs_bounds(ranges, "stem"),
    )


def validate_initial_sigma_log10(sigma: float) -> float:
    """Reject non-positive or non-finite initial sigma (log10 decades)."""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("initial sigma must be numeric")
    value = float(sigma)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("initial sigma must be positive and finite")
    return value


def validate_max_sigma_log10(sigma: float | None) -> float | None:
    """Allow None (uncapped) or a positive finite log10-sigma ceiling."""
    if sigma is None:
        return None
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("max sigma must be numeric or None")
    value = float(sigma)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("max sigma must be positive and finite")
    return value


def clamp_optimizer_sigma(optimizer: Any, *, max_sigma_log10: float | None) -> None:
    """Cap pycma ``sigma`` after ``tell``; ``maxstd`` alone does not cap ``sigma``."""
    cap = validate_max_sigma_log10(max_sigma_log10)
    if cap is None:
        return
    current = float(getattr(optimizer, "sigma", float("nan")))
    if math.isfinite(current) and current > cap:
        optimizer.sigma = cap


def resolve_initial_mean_log10(
    spec: Any,
    bounds: YoungsModulusCmaBounds,
    *,
    phenotype_dim: int = 3,
) -> tuple[float, ...]:
    """Resolve CMA start mean in log10 coordinates.

    ``\"bounds_midpoint\"`` (or ``None``) uses fixture midpoints (3D). Otherwise
    ``spec`` must be a length-``phenotype_dim`` finite numeric sequence.
    """
    if spec is None or spec == "bounds_midpoint":
        mid = bounds.log10_midpoint
        if phenotype_dim == 3:
            return mid
        if phenotype_dim == 5:
            return (mid[0], mid[1], mid[2], mid[1], mid[2])
        if phenotype_dim == 4:
            return (mid[1], mid[2], mid[1], mid[2])
        if phenotype_dim == 6:
            return (
                mid[0],
                mid[1],
                mid[2],
                mid[1],
                mid[2],
                DEFAULT_SUPPORT_ROLL_KP_LOG10_MIDPOINT,
            )
        if phenotype_dim == 9:
            return (
                mid[0],
                mid[1],
                mid[2],
                mid[1],
                mid[2],
                DEFAULT_SUPPORT_ROLL_KP_LOG10_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
            )
        if phenotype_dim == 10:
            return (
                mid[0],
                mid[1],
                mid[2],
                mid[1],
                mid[2],
                DEFAULT_SUPPORT_ROLL_KP_LOG10_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
                DEFAULT_DAMPING_RATIO_MIDPOINT,
                DEFAULT_PRIMARY_DENSITY_LOG10_MIDPOINT,
            )
        raise ValueError(
            "bounds_midpoint initial mean supports phenotype_dim 3, 4, 5, 6, 9, or 10, "
            f"got {phenotype_dim}"
        )
    try:
        values = tuple(float(v) for v in spec)
    except TypeError as exc:
        raise ValueError(
            f"initial_mean_log10 must be 'bounds_midpoint' or a length-{phenotype_dim} sequence"
        ) from exc
    if len(values) != phenotype_dim:
        raise ValueError(
            f"initial_mean_log10 must have length {phenotype_dim}, got {len(values)}"
        )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("initial_mean_log10 must be finite")
    return values


_DEGENERATE_BOUND_EPS = 1e-9


def _expand_degenerate_search_bounds_log10(
    lower: Sequence[float],
    upper: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Allow lower==upper (fixed phenotype); pycma requires strict lower < upper."""
    lo_list = [float(v) for v in lower]
    hi_list = [float(v) for v in upper]
    if len(lo_list) != len(hi_list):
        raise ValueError("search bounds lower/upper length mismatch")
    for i, (lo, hi) in enumerate(zip(lo_list, hi_list, strict=True)):
        if lo >= hi:
            if math.isclose(lo, hi, rel_tol=0.0, abs_tol=1e-12):
                mid = lo
                lo_list[i] = mid - _DEGENERATE_BOUND_EPS
                hi_list[i] = mid + _DEGENERATE_BOUND_EPS
            else:
                raise ValueError("search_bounds_log10 requires lower < upper per axis")
    return tuple(lo_list), tuple(hi_list)


def normalize_search_bounds_log10(
    spec: Any,
) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """Parse CMA search box; ``None`` means unbounded (no pycma clipping).

    Accepted forms:
    - ``None`` → unbounded
    - ``{"lower": [...], "upper": [...]}`` in log10 (length 3, 4, 5, 6, 9, or 10;
      length-9/10 coords 6-8 are linear ζ in ``[0, 1]``; length-10's coord 9
      (primary density) is log10 again)
    """
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError(
            "search_bounds_log10 must be None or a mapping with lower/upper"
        )
    if "lower" not in spec or "upper" not in spec:
        raise ValueError("search_bounds_log10 requires 'lower' and 'upper'")
    try:
        lower = tuple(float(v) for v in spec["lower"])
        upper = tuple(float(v) for v in spec["upper"])
    except TypeError as exc:
        raise ValueError(
            "search_bounds_log10 lower/upper must be length-3, 4, 5, 6, 9, or 10 "
            "sequences"
        ) from exc
    if len(lower) not in (3, 4, 5, 6, 9, 10) or len(upper) != len(lower):
        raise ValueError(
            "search_bounds_log10 lower/upper must have length 3, 4, 5, 6, 9, or 10"
        )
    if not all(math.isfinite(v) for v in (*lower, *upper)):
        raise ValueError("search_bounds_log10 lower/upper must be finite")
    return _expand_degenerate_search_bounds_log10(lower, upper)


def search_bounds_report_payload(
    search_bounds_log10: tuple[tuple[float, ...], tuple[float, ...]]
    | None,
) -> dict[str, Any] | None:
    """JSON fragment for active CMA search bounds; ``None`` when unbounded.

    For length-9/10 boxes, coords 6-8 are linear ζ (not log10); physical
    min/max for those slots are identity, not ``10**x``. Length-10's coord 9
    (primary density) is log10 again, so the linear slots are not simply "the
    last N" once density is present — they're always exactly indices 6-8.
    """
    if search_bounds_log10 is None:
        return None
    lower, upper = search_bounds_log10
    n = len(lower)
    linear_indices = frozenset((6, 7, 8)) if n in (9, 10) else frozenset()

    def _physical(values: tuple[float, ...]) -> list[float]:
        out: list[float] = []
        for i, v in enumerate(values):
            if i in linear_indices:
                out.append(float(v))
            else:
                out.append(float(10.0**v))
        return out

    return {
        "log10_lower": list(lower),
        "log10_upper": list(upper),
        "physical_min_pa": _physical(lower),
        "physical_max_pa": _physical(upper),
    }


def derive_structure_cma_seed(base_seed: int, structure_idx: int) -> int:
    """Derive a stable positive 32-bit seed for one structure optimizer."""
    sequence = np.random.SeedSequence(
        [int(base_seed) % _UINT32_MOD, int(structure_idx) % _UINT32_MOD]
    )
    seed = int(sequence.generate_state(1, dtype=np.uint32)[0])
    return 1 if seed == 0 else seed


def derive_structure_cma_seeds(
    base_seed: int,
    structure_indices: Sequence[int],
) -> dict[int, int]:
    """Map selected structure indices to distinct effective CMA seeds."""
    seeds: dict[int, int] = {}
    seen: dict[int, int] = {}
    for structure_idx in structure_indices:
        idx = int(structure_idx)
        effective = derive_structure_cma_seed(int(base_seed), idx)
        if effective in seen:
            raise ValueError(
                "effective CMA seed collision between selected structures "
                f"{seen[effective]} and {idx}"
            )
        seen[effective] = idx
        seeds[idx] = effective
    return seeds


def make_pycma_randn(generator: np.random.Generator) -> Callable[..., Any]:
    """Adapt ``Generator.standard_normal`` to pycma's ``randn(*size)`` calling style."""

    def randn(*size: int) -> Any:
        if not size:
            return float(generator.standard_normal())
        if len(size) == 1:
            return generator.standard_normal(size=int(size[0]))
        return generator.standard_normal(size=tuple(int(dim) for dim in size))

    return randn


def validate_cma_stds(
    stds: Sequence[float],
    *,
    phenotype_dim: int,
) -> tuple[float, ...]:
    """Validate per-coordinate CMA_stds (positive finite, matching phenotype dim)."""
    try:
        values = tuple(float(v) for v in stds)
    except TypeError as exc:
        raise ValueError("cma_stds must be a numeric sequence") from exc
    if len(values) != int(phenotype_dim):
        raise ValueError(
            f"cma_stds must have length {phenotype_dim}, got {len(values)}"
        )
    if not all(math.isfinite(v) and v > 0.0 for v in values):
        raise ValueError("cma_stds entries must be finite and > 0")
    return values


def build_pycma_options(
    *,
    randn: Callable[..., Any],
    population_size: int | None = None,
    search_bounds_log10: tuple[tuple[float, ...], tuple[float, ...]]
    | None = None,
    max_sigma_log10: float | None = None,
    cma_stds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build pycma options; omit bounds when ``search_bounds_log10`` is None."""
    options: dict[str, Any] = {
        "randn": randn,
        "seed": np.nan,
        "verbose": -9,
    }
    if search_bounds_log10 is not None:
        lower, upper = search_bounds_log10
        options["bounds"] = [list(lower), list(upper)]
    if population_size is not None:
        options["popsize"] = int(population_size)
    cap = validate_max_sigma_log10(max_sigma_log10)
    if cap is not None:
        options["maxstd"] = float(cap)
    if cma_stds is not None:
        phenotype_dim = (
            len(search_bounds_log10[0])
            if search_bounds_log10 is not None
            else len(cma_stds)
        )
        options["CMA_stds"] = list(
            validate_cma_stds(cma_stds, phenotype_dim=phenotype_dim)
        )
    return options


def create_structure_cma_optimizer(
    bounds: YoungsModulusCmaBounds,
    *,
    initial_mean_log10: Sequence[float] | None = None,
    initial_sigma_log10: float = DEFAULT_INITIAL_SIGMA_LOG10,
    base_seed: int,
    structure_idx: int,
    population_size: int | None = None,
    search_bounds_log10: tuple[tuple[float, ...], tuple[float, ...]]
    | None = None,
    max_sigma_log10: float | None = None,
    cma_stds: Sequence[float] | None = None,
) -> tuple[cma.CMAEvolutionStrategy, int, np.random.Generator]:
    """Construct one pycma optimizer (bounded only when search bounds are set)."""
    sigma = validate_initial_sigma_log10(initial_sigma_log10)
    cap = validate_max_sigma_log10(max_sigma_log10)
    if cap is not None and cap < sigma:
        raise ValueError("max_sigma_log10 must be >= initial_sigma_log10")
    mean = resolve_initial_mean_log10(
        "bounds_midpoint" if initial_mean_log10 is None else initial_mean_log10,
        bounds,
        phenotype_dim=(
            len(search_bounds_log10[0]) if search_bounds_log10 is not None else 3
        ),
    )
    effective_seed = derive_structure_cma_seed(int(base_seed), int(structure_idx))
    rng = np.random.default_rng(effective_seed)
    stds = None
    if cma_stds is not None:
        stds = validate_cma_stds(cma_stds, phenotype_dim=len(mean))
    options = build_pycma_options(
        randn=make_pycma_randn(rng),
        population_size=population_size,
        search_bounds_log10=search_bounds_log10,
        max_sigma_log10=cap,
        cma_stds=stds,
    )
    es = cma.CMAEvolutionStrategy(
        list(mean),
        float(sigma),
        options,
    )
    return es, effective_seed, rng


SCORING_OBJECTIVES = ("sinkhorn", "paired")


@dataclass(frozen=True)
class YoungsModulusScoringConfig:
    use_median: bool = True
    hold_id_onehot: bool = True
    pool_directions: bool = True
    n_holds: int | None = None
    n_directions: int | None = None
    device: str | None = None
    hold_aggregation: str | None = "none"
    include_delta: bool = True
    categorical_weight: float = 100.0
    delta_weight: float = 1.0
    full_trajectory: bool = False
    # "sinkhorn": unpaired transition bags. "paired": per-frame force + bend residual,
    # valid only when replay row k shares recorded row k's input (tcp_prescribed).
    objective: str = "sinkhorn"
    force_weight: float = DEFAULT_FORCE_WEIGHT
    bend_weight: float = 1.0
    torque_weight: float = DEFAULT_TORQUE_WEIGHT
    position_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.objective not in SCORING_OBJECTIVES:
            raise ValueError(
                f"objective must be one of {SCORING_OBJECTIVES}, got {self.objective!r}"
            )
        for name in ("force_weight", "bend_weight", "torque_weight", "position_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        resolved_hold_reduce = (
            str(self.hold_aggregation)
            if self.hold_aggregation is not None
            else ("median" if self.use_median else "none")
        )
        if self.objective == "paired" and resolved_hold_reduce != "none":
            raise ValueError(
                "objective='paired' scores every frame and needs hold-reduction "
                f"'none', got resolved={resolved_hold_reduce!r}"
            )
        if not self.full_trajectory:
            return
        if resolved_hold_reduce != "none":
            raise ValueError(
                "full_trajectory=True requires hold-reduction to resolve to "
                "'none': reducing a move_out ramp to a single median/mean "
                "state discards the signal (e.g. damping) full-trajectory "
                f"scoring exists to capture; got hold_aggregation="
                f"{self.hold_aggregation!r} use_median={self.use_median!r} "
                f"(resolved={resolved_hold_reduce!r})"
            )


def _hold_reduce_from_scoring(scoring: YoungsModulusScoringConfig) -> str | None:
    if scoring.hold_aggregation is not None:
        return str(scoring.hold_aggregation)
    return None


def _wasserstein_kwargs_from_scoring(
    scoring: YoungsModulusScoringConfig,
    *,
    scoring_n_directions: int,
) -> dict[str, Any]:
    return {
        "use_median": bool(scoring.use_median),
        "hold_id_onehot": bool(scoring.hold_id_onehot),
        "n_holds": scoring.n_holds,
        "n_directions": int(scoring_n_directions),
        "hold_reduce": _hold_reduce_from_scoring(scoring),
        "include_delta": bool(scoring.include_delta),
        "categorical_weight": float(scoring.categorical_weight),
        "delta_weight": float(scoring.delta_weight),
        "full_trajectory": bool(scoring.full_trajectory),
    }


def _mean(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def _format_structure_eval_error(exc: BaseException) -> str:
    """Preserve the exception message plus traceback for CMA batch diagnostics."""
    message = str(exc)
    tb = traceback.format_exc()
    if tb.strip():
        return f"{message}\n{tb}"
    return message


def _empty_mean_hold_error_payload() -> dict[str, Any]:
    return {
        "force_err_n": None,
        "torque_err_nm": None,
        "woody_start_m": None,
        "woody_bend_rad": None,
        "force_norm_n": {"real": None, "sim": None},
        "torque_norm_nm": {"real": None, "sim": None},
    }


def _empty_mean_hold_error_fields() -> dict[str, Any]:
    return {
        "mean_hold_force_err_n": None,
        "mean_hold_torque_err_nm": None,
        "mean_hold_woody_start_m": None,
        "mean_hold_woody_bend_rad": None,
        "per_direction_mean_hold_force_err_n": {},
        "per_direction_mean_hold_torque_err_nm": {},
        "per_direction_mean_hold_woody_start_m": {},
        "per_direction_mean_hold_woody_bend_rad": {},
        "per_direction_mean_hold_force_norm_n": {},
        "per_direction_mean_hold_torque_norm_nm": {},
    }


def _mean_hold_error_fields(
    *,
    recorded_episodes: Sequence[Mapping[str, Any]],
    replay_episodes: Sequence[Mapping[str, Any]],
    direction_indices: Sequence[int],
) -> dict[str, Any]:
    per_force: dict[int, float | None] = {}
    per_torque: dict[int, float | None] = {}
    per_woody: dict[int, float | None] = {}
    per_bend: dict[int, float | None] = {}
    per_force_norm: dict[int, dict[str, float | None]] = {}
    per_torque_norm: dict[int, dict[str, float | None]] = {}
    for recorded, replay, direction in zip(
        recorded_episodes, replay_episodes, direction_indices, strict=True
    ):
        key = int(direction)
        try:
            err = mean_hold_block_errors(
                real=recorded, sim=replay, direction=key
            )
        except (KeyError, ValueError, TypeError):
            err = _empty_mean_hold_error_payload()
        per_force[key] = err["force_err_n"]
        per_torque[key] = err["torque_err_nm"]
        per_woody[key] = err["woody_start_m"]
        per_bend[key] = err["woody_bend_rad"]
        per_force_norm[key] = dict(err["force_norm_n"])
        per_torque_norm[key] = dict(err["torque_norm_nm"])
    return {
        "mean_hold_force_err_n": _mean(list(per_force.values())),
        "mean_hold_torque_err_nm": _mean(list(per_torque.values())),
        "mean_hold_woody_start_m": _mean(list(per_woody.values())),
        "mean_hold_woody_bend_rad": _mean(list(per_bend.values())),
        "per_direction_mean_hold_force_err_n": per_force,
        "per_direction_mean_hold_torque_err_nm": per_torque,
        "per_direction_mean_hold_woody_start_m": per_woody,
        "per_direction_mean_hold_woody_bend_rad": per_bend,
        "per_direction_mean_hold_force_norm_n": per_force_norm,
        "per_direction_mean_hold_torque_norm_nm": per_torque_norm,
    }


def _eligible_mean_hold_summary(
    scores: Sequence[YoungsModulusCandidateScore],
) -> dict[str, float | None]:
    eligible = [s for s in scores if not s.disqualified]

    def _attr_mean(name: str) -> float | None:
        return _mean([getattr(s, name) for s in eligible])

    def _attr_best(name: str) -> float | None:
        vals = [
            float(v)
            for s in eligible
            if (v := getattr(s, name)) is not None and math.isfinite(float(v))
        ]
        return float(min(vals)) if vals else None

    return {
        "eligible_mean_hold_force_err_n": _attr_mean("mean_hold_force_err_n"),
        "eligible_mean_hold_torque_err_nm": _attr_mean("mean_hold_torque_err_nm"),
        "eligible_mean_hold_woody_start_m": _attr_mean("mean_hold_woody_start_m"),
        "eligible_mean_hold_woody_bend_rad": _attr_mean("mean_hold_woody_bend_rad"),
        "best_eligible_mean_hold_force_err_n": _attr_best("mean_hold_force_err_n"),
        "best_eligible_mean_hold_torque_err_nm": _attr_best("mean_hold_torque_err_nm"),
        "best_eligible_mean_hold_woody_start_m": _attr_best("mean_hold_woody_start_m"),
        "best_eligible_mean_hold_woody_bend_rad": _attr_best("mean_hold_woody_bend_rad"),
        "best_eligible_paired_force_rmse_n": _attr_best("paired_force_rmse_n"),
        "best_eligible_paired_bend_rmse_rad": _attr_best("paired_bend_rmse_rad"),
        "best_eligible_paired_torque_rmse_nm": _attr_best("paired_torque_rmse_nm"),
        "best_eligible_paired_position_rmse_m": _attr_best("paired_position_rmse_m"),
    }


@dataclass(frozen=True)
class YoungsModulusCandidateScore:
    candidate_index: int
    candidate: YoungsModulusCandidate
    aggregate_sinkhorn: float
    per_direction_sinkhorn: dict[int, float]
    instability_fraction: float
    disqualified: bool
    disqualification_reason: str | None
    rank: int | None
    is_gt: bool
    mean_hold_force_err_n: float | None = None
    mean_hold_torque_err_nm: float | None = None
    mean_hold_woody_start_m: float | None = None
    mean_hold_woody_bend_rad: float | None = None
    per_direction_mean_hold_force_err_n: dict[int, float | None] | None = None
    per_direction_mean_hold_torque_err_nm: dict[int, float | None] | None = None
    per_direction_mean_hold_woody_start_m: dict[int, float | None] | None = None
    per_direction_mean_hold_woody_bend_rad: dict[int, float | None] | None = None
    per_direction_mean_hold_force_norm_n: dict[int, dict[str, float | None]] | None = None
    per_direction_mean_hold_torque_norm_nm: dict[int, dict[str, float | None]] | None = None
    # objective="paired" only: frame-paired RMSE over the scored frames.
    paired_force_rmse_n: float | None = None
    paired_bend_rmse_rad: float | None = None
    per_direction_paired_force_rmse_n: dict[int, float] | None = None
    paired_torque_rmse_nm: float | None = None
    paired_position_rmse_m: float | None = None


@dataclass
class YoungsModulusEvaluation:
    structure_idx: int
    gt_candidate: YoungsModulusCandidate | None
    fixed_secondary_e_pa: float | None
    direction_indices: tuple[int, ...]
    scores: list[YoungsModulusCandidateScore]
    replay_episodes: list[list[dict[str, Any]]]
    applied_params: list[FruitingSystemParams]


@dataclass(frozen=True)
class PreparedYoungsModulusStructure:
    """Structure-local immutable inputs shared by scalar and fused replay."""

    replay_request: ReplayStructureRequest
    candidates: tuple[YoungsModulusCandidate, ...]
    gt_candidate: YoungsModulusCandidate | None
    fixed_secondary_e_pa: float | None
    direction_indices: tuple[int, ...]
    recorded_episodes: tuple[dict[str, Any], ...]
    gt_context: WassersteinScoringContext
    scoring_n_directions: int


@dataclass
class YoungsModulusBatchEvaluation:
    evaluations: dict[int, YoungsModulusEvaluation]
    errors: dict[int, str]
    replay_diagnostics: MultiStructureReplayDiagnostics | None
    prepared_structures: int = 0
    scoring_seconds: float = 0.0
    total_seconds: float = 0.0
    # Exact candidate×usable-direction slots per prepared structure (includes
    # scoring-failed-but-replayed). Empty when the caller did not prepare.
    physical_slots_by_structure: dict[int, int] = field(default_factory=dict)


def prepare_youngs_modulus_structure(
    *,
    dataset: BatchedSysIdDataset,
    structure_idx: int,
    candidates: Sequence[YoungsModulusCandidate],
    num_directions: int,
    scoring: YoungsModulusScoringConfig,
    include_excluded: bool = False,
    direction_indices: Sequence[int] | None = None,
) -> PreparedYoungsModulusStructure:
    """Load and prepare one structure without running physical replay."""
    candidate_list = tuple(candidates)
    if not candidate_list:
        raise ValueError("candidates must be non-empty")
    if direction_indices is not None:
        usable = set(
            list_usable_direction_indices(
                dataset,
                int(structure_idx),
                include_excluded=bool(include_excluded),
            )
        )
        for direction_idx in direction_indices:
            disk_id = int(direction_idx)
            if disk_id not in usable:
                raise ValueError(
                    f"direction index {disk_id} is not available on disk "
                    f"for structure {int(structure_idx)}"
                )
    resolved = resolve_direction_indices(
        dataset,
        structure_idx=int(structure_idx),
        num_directions=int(num_directions),
        direction_indices=direction_indices,
        include_excluded=bool(include_excluded),
    )
    direction_indices = tuple(int(direction_idx) for direction_idx in resolved)
    recorded = tuple(
        load_recorded_episodes_for_structure(
            dataset,
            structure_idx=int(structure_idx),
            num_directions=len(direction_indices),
            direction_indices=direction_indices,
            include_excluded=bool(include_excluded),
        )
    )
    if len(recorded) != len(direction_indices):
        raise RuntimeError(
            "recorded episode count does not match resolved direction count: "
            f"{len(recorded)} != {len(direction_indices)}"
        )
    scoring_n_directions = (
        int(num_directions)
        if scoring.n_directions is None
        else int(scoring.n_directions)
    )
    gt_context = prepare_gt_wasserstein_scoring_context(
        recorded,
        pool_directions=bool(scoring.pool_directions),
        **_wasserstein_kwargs_from_scoring(
            scoring, scoring_n_directions=scoring_n_directions
        ),
    )
    base_params = true_params_for_structure(dataset, int(structure_idx))
    first_direction_idx = direction_indices[0]
    meta = dataset.load_episode_metadata(int(structure_idx), first_direction_idx)
    collection = dataset.manifest.get("collection", {})
    real = dataset_declares_vic_pose(collection, meta)
    if real:
        gripper = gripper_proxy_for_real_batched_replay(meta)
        gt_candidate = None
    else:
        gripper = gripper_proxy_from_episode_metadata(meta)
        if isinstance(candidate_list[0], SupportKpYoungsCandidate):
            gt_candidate = gt_support_kp_youngs_candidate_from_structure(
                dataset, int(structure_idx)
            )
        else:
            gt_candidate = youngs_modulus_candidate_from_params(base_params)
    fixed_secondary_e_pa = (
        None
        if base_params.secondary is None
        else float(base_params.secondary.youngs_modulus_pa)
    )
    recorded_by_direction = dict(zip(direction_indices, recorded, strict=True))
    meta_by_direction = (
        load_episode_metadata_for_directions(
            dataset,
            structure_idx=int(structure_idx),
            direction_indices=direction_indices,
        )
        if real
        else None
    )
    return PreparedYoungsModulusStructure(
        replay_request=ReplayStructureRequest(
            structure_idx=int(structure_idx),
            candidates=candidate_list,
            direction_indices=direction_indices,
            base_params=base_params,
            recorded_by_direction=recorded_by_direction,
            gripper=gripper,
            meta_by_direction=meta_by_direction,
        ),
        candidates=candidate_list,
        gt_candidate=gt_candidate,
        fixed_secondary_e_pa=fixed_secondary_e_pa,
        direction_indices=direction_indices,
        recorded_episodes=recorded,
        gt_context=gt_context,
        scoring_n_directions=scoring_n_directions,
    )


def score_prepared_youngs_modulus_structure(
    prepared: PreparedYoungsModulusStructure,
    *,
    replay_by_key: dict[ReplaySlotKey, dict[str, Any]],
    scoring: YoungsModulusScoringConfig,
) -> YoungsModulusEvaluation:
    """Score routed replay using original structure/candidate/direction identity."""
    scoring_n_directions = int(prepared.scoring_n_directions)
    provisional: list[YoungsModulusCandidateScore] = []
    replay_episodes: list[list[dict[str, Any]]] = []

    for local_candidate_idx, candidate in enumerate(prepared.candidates):
        keys = tuple(
            ReplaySlotKey(
                structure_idx=prepared.replay_request.structure_idx,
                local_candidate_idx=local_candidate_idx,
                direction_idx=direction_idx,
            )
            for direction_idx in prepared.direction_indices
        )
        for key, direction_idx in zip(keys, prepared.direction_indices, strict=True):
            if (
                key.structure_idx != prepared.replay_request.structure_idx
                or key.local_candidate_idx != local_candidate_idx
                or key.direction_idx != direction_idx
            ):
                raise RuntimeError(f"invalid routed replay key: {key}")
        replay_eps = [replay_by_key[key] for key in keys]
        replay_episodes.append(replay_eps)
        try:
            direction_instability = [
                replay_instability_fraction_all_frames(replay=replay, recorded=recorded)
                for replay, recorded in zip(
                    replay_eps, prepared.recorded_episodes, strict=True
                )
            ]
            finite_instability = [
                float(fraction)
                for fraction in direction_instability
                if math.isfinite(float(fraction))
            ]
            instability_fraction = (
                max(finite_instability) if finite_instability else float("nan")
            )
            disqualified = any(
                math.isfinite(float(fraction))
                and float(fraction) > float(UNSTABLE_DISQUALIFY_THRESHOLD)
                for fraction in direction_instability
            )
            disqualification_reason = "replay_instability" if disqualified else None

            paired_fields: dict[str, Any] = {}
            if scoring.objective == "paired":
                p_result = score_candidate_paired(
                    candidate_index=local_candidate_idx,
                    stiffnesses=_candidate_stiffness_diagnostics(candidate),
                    recorded_episodes=prepared.recorded_episodes,
                    replay_observations=replay_eps,
                    direction_indices=prepared.direction_indices,
                    full_trajectory=bool(scoring.full_trajectory),
                    force_weight=float(scoring.force_weight),
                    bend_weight=float(scoring.bend_weight),
                    torque_weight=float(scoring.torque_weight),
                    position_weight=float(scoring.position_weight),
                )
                fitness = float(p_result.aggregate)
                per_direction_fitness = dict(p_result.per_direction)
                missing_directions = tuple(p_result.missing_directions)
                paired_fields = {
                    "paired_force_rmse_n": float(p_result.force_rmse_n),
                    "paired_bend_rmse_rad": float(p_result.bend_rmse_rad),
                    "per_direction_paired_force_rmse_n": dict(
                        p_result.per_direction_force_rmse_n
                    ),
                    "paired_torque_rmse_nm": float(p_result.torque_rmse_nm),
                    "paired_position_rmse_m": float(p_result.position_rmse_m),
                }
            else:
                w_result = score_candidate_wasserstein_complete(
                    candidate_index=local_candidate_idx,
                    stiffnesses=_candidate_stiffness_diagnostics(candidate),
                    gt_context=prepared.gt_context,
                    replay_observations=replay_eps,
                    device=scoring.device,
                    pool_directions=bool(scoring.pool_directions),
                    **_wasserstein_kwargs_from_scoring(
                        scoring, scoring_n_directions=scoring_n_directions
                    ),
                )
                if int(w_result.candidate_index) != local_candidate_idx:
                    raise RuntimeError(
                        "Wasserstein scorer candidate index mismatch: "
                        f"expected {local_candidate_idx}, got {w_result.candidate_index}"
                    )
                fitness = float(w_result.aggregate_sinkhorn)
                per_direction_fitness = dict(w_result.per_direction_sinkhorn)
                missing_directions = tuple(w_result.missing_directions)
            if missing_directions:
                disqualified = True
                if disqualification_reason is None:
                    expected = set(prepared.gt_context.expected_directions)
                    missing = {int(direction) for direction in missing_directions}
                    disqualification_reason = (
                        "empty_transition_bag"
                        if expected and missing == expected
                        else "missing_directions"
                    )
            aggregate_sinkhorn = fitness
            if not math.isfinite(aggregate_sinkhorn):
                disqualified = True
                if disqualification_reason is None:
                    disqualification_reason = "non_finite_sinkhorn"
            hold_errors = _mean_hold_error_fields(
                recorded_episodes=prepared.recorded_episodes,
                replay_episodes=replay_eps,
                direction_indices=prepared.direction_indices,
            )
        except (TypeError, ValueError) as exc:
            provisional.append(
                YoungsModulusCandidateScore(
                    candidate_index=local_candidate_idx,
                    candidate=candidate,
                    aggregate_sinkhorn=float("nan"),
                    per_direction_sinkhorn={},
                    instability_fraction=float("nan"),
                    disqualified=True,
                    disqualification_reason=f"invalid_replay_features: {exc}",
                    rank=None,
                    is_gt=(
                        prepared.gt_candidate is not None
                        and youngs_modulus_values_match(candidate, prepared.gt_candidate)
                    ),
                    **_empty_mean_hold_error_fields(),
                )
            )
            continue
        provisional.append(
            YoungsModulusCandidateScore(
                candidate_index=local_candidate_idx,
                candidate=candidate,
                aggregate_sinkhorn=aggregate_sinkhorn,
                per_direction_sinkhorn=per_direction_fitness,
                instability_fraction=float(instability_fraction),
                disqualified=bool(disqualified),
                disqualification_reason=disqualification_reason,
                rank=None,
                is_gt=(
                    prepared.gt_candidate is not None
                    and youngs_modulus_values_match(candidate, prepared.gt_candidate)
                ),
                **hold_errors,
                **paired_fields,
            )
        )

    eligible = [
        score
        for score in provisional
        if not score.disqualified and math.isfinite(score.aggregate_sinkhorn)
    ]
    ordered = sorted(
        eligible,
        key=lambda score: (score.aggregate_sinkhorn, score.candidate_index),
    )
    rank_by_index = {
        score.candidate_index: rank for rank, score in enumerate(ordered, start=1)
    }
    scores = [
        YoungsModulusCandidateScore(
            candidate_index=score.candidate_index,
            candidate=score.candidate,
            aggregate_sinkhorn=score.aggregate_sinkhorn,
            per_direction_sinkhorn=dict(score.per_direction_sinkhorn),
            instability_fraction=score.instability_fraction,
            disqualified=score.disqualified,
            disqualification_reason=score.disqualification_reason,
            rank=rank_by_index.get(score.candidate_index),
            is_gt=score.is_gt,
            mean_hold_force_err_n=score.mean_hold_force_err_n,
            mean_hold_torque_err_nm=score.mean_hold_torque_err_nm,
            mean_hold_woody_start_m=score.mean_hold_woody_start_m,
            mean_hold_woody_bend_rad=score.mean_hold_woody_bend_rad,
            per_direction_mean_hold_force_err_n=score.per_direction_mean_hold_force_err_n,
            per_direction_mean_hold_torque_err_nm=score.per_direction_mean_hold_torque_err_nm,
            per_direction_mean_hold_woody_start_m=score.per_direction_mean_hold_woody_start_m,
            per_direction_mean_hold_woody_bend_rad=score.per_direction_mean_hold_woody_bend_rad,
            per_direction_mean_hold_force_norm_n=score.per_direction_mean_hold_force_norm_n,
            per_direction_mean_hold_torque_norm_nm=score.per_direction_mean_hold_torque_norm_nm,
            paired_force_rmse_n=score.paired_force_rmse_n,
            paired_bend_rmse_rad=score.paired_bend_rmse_rad,
            per_direction_paired_force_rmse_n=score.per_direction_paired_force_rmse_n,
            paired_torque_rmse_nm=score.paired_torque_rmse_nm,
            paired_position_rmse_m=score.paired_position_rmse_m,
        )
        for score in provisional
    ]
    base_params = prepared.replay_request.base_params
    return YoungsModulusEvaluation(
        structure_idx=prepared.replay_request.structure_idx,
        gt_candidate=prepared.gt_candidate,
        fixed_secondary_e_pa=prepared.fixed_secondary_e_pa,
        direction_indices=prepared.direction_indices,
        scores=scores,
        replay_episodes=replay_episodes,
        applied_params=[
            candidate.apply_to(base_params) for candidate in prepared.candidates
        ],
    )


def evaluate_youngs_modulus_candidates(
    *,
    dataset: BatchedSysIdDataset,
    structure_idx: int,
    candidates: Sequence[YoungsModulusCandidate],
    num_directions: int,
    build_env_fn: Callable[..., Any],
    scoring: YoungsModulusScoringConfig,
    max_envs_per_batch: int = 0,
    seed: int | None = None,
    include_excluded: bool = False,
    direction_indices: Sequence[int] | None = None,
    on_step: Callable[..., bool] | None = None,
    replay_sim_config: BatchedHeterogeneousCoupledSimConfig | None = None,
    action_dim: int | None = None,
) -> YoungsModulusEvaluation:
    """Compatibility wrapper using scalar per-structure physical replay."""
    prepared = prepare_youngs_modulus_structure(
        dataset=dataset,
        structure_idx=int(structure_idx),
        candidates=candidates,
        num_directions=int(num_directions),
        scoring=scoring,
        include_excluded=bool(include_excluded),
        direction_indices=direction_indices,
    )
    if action_dim is None:
        first_meta = dataset.load_episode_metadata(
            int(structure_idx), int(prepared.direction_indices[0])
        )
        action_dim = (
            19
            if dataset_declares_vic_pose(
                dataset.manifest.get("collection", {}), first_meta
            )
            else 6
        )
    collectors = replay_candidates_for_structure(
        dataset=dataset,
        structure_idx=int(structure_idx),
        candidates=prepared.candidates,
        num_directions=len(prepared.direction_indices),
        direction_indices=prepared.direction_indices,
        seed=seed,
        build_env_fn=build_env_fn,
        max_envs_per_batch=int(max_envs_per_batch),
        on_step=on_step,
        replay_sim_config=replay_sim_config,
        use_oracle_params=True,
        include_excluded=bool(include_excluded),
        action_dim=action_dim,
    )
    replay_by_key: dict[ReplaySlotKey, dict[str, Any]] = {}
    for candidate_index in range(len(prepared.candidates)):
        replay_eps = direction_episodes_from_collectors(
            collectors,
            candidate_index=candidate_index,
            num_directions=len(prepared.direction_indices),
        )
        for direction_idx, replay in zip(
            prepared.direction_indices, replay_eps, strict=True
        ):
            replay_by_key[
                ReplaySlotKey(
                    structure_idx=int(structure_idx),
                    local_candidate_idx=candidate_index,
                    direction_idx=direction_idx,
                )
            ] = replay
    return score_prepared_youngs_modulus_structure(
        prepared,
        replay_by_key=replay_by_key,
        scoring=scoring,
    )


def evaluate_youngs_modulus_structures(
    *,
    dataset: BatchedSysIdDataset,
    structures: Sequence[tuple[int, Sequence[YoungsModulusCandidate]]],
    num_directions: int,
    build_env_fn: Callable[..., Any],
    scoring: YoungsModulusScoringConfig,
    max_envs_per_batch: int = 0,
    seed: int | None = None,
    include_excluded: bool = False,
    direction_indices: Sequence[int] | None = None,
    fail_fast: bool = False,
    on_step: Callable[..., bool] | None = None,
    replay_sim_config: BatchedHeterogeneousCoupledSimConfig | None = None,
    action_dim: int | None = None,
) -> YoungsModulusBatchEvaluation:
    """Prepare independently, replay compatibly in fused chunks, and score."""
    total_started = time.perf_counter()
    prepared_by_idx: dict[int, PreparedYoungsModulusStructure] = {}
    errors: dict[int, str] = {}
    structures_by_idx: dict[int, tuple[YoungsModulusCandidate, ...]] = {}
    for structure_idx, candidates in structures:
        idx = int(structure_idx)
        if idx in structures_by_idx:
            raise ValueError(f"duplicate structure_idx request: {idx}")
        structures_by_idx[idx] = tuple(candidates)
        try:
            prepared_by_idx[idx] = prepare_youngs_modulus_structure(
                dataset=dataset,
                structure_idx=idx,
                candidates=structures_by_idx[idx],
                num_directions=int(num_directions),
                scoring=scoring,
                include_excluded=bool(include_excluded),
                direction_indices=direction_indices,
            )
        except SysIdReplayCancelled:
            raise
        except Exception as exc:
            if fail_fast:
                raise
            errors[idx] = _format_structure_eval_error(exc)

    evaluations: dict[int, YoungsModulusEvaluation] = {}
    replay_diagnostics: MultiStructureReplayDiagnostics | None = None
    scoring_seconds = 0.0

    physical_slots_by_structure = {
        int(idx): len(prepared.candidates) * len(prepared.direction_indices)
        for idx, prepared in prepared_by_idx.items()
    }

    prepared_items = tuple(prepared_by_idx.values())
    if prepared_items:
        try:
            blocks = build_replay_candidate_blocks(
                tuple(item.replay_request for item in prepared_items)
            )
        except ReplayFusionIncompatible as exc:
            raise ReplayFusionIncompatible(
                f"{exc}. Compatible structures must share one Newton model; "
                "use --no-multi-structure-batch to evaluate structures independently."
            ) from exc
        else:
            outcome = replay_multi_structure_candidate_blocks(
                dataset=dataset,
                blocks=blocks,
                build_env_fn=build_env_fn,
                max_envs_per_batch=int(max_envs_per_batch),
                seed=seed,
                fail_fast=bool(fail_fast),
                on_step=on_step,
            )
            replay_diagnostics = outcome.diagnostics
            for structure_idx, prepared in prepared_by_idx.items():
                if structure_idx in outcome.failed_structures:
                    errors[structure_idx] = outcome.failed_structures[structure_idx]
                    continue
                scoring_started = time.perf_counter()
                try:
                    evaluations[structure_idx] = (
                        score_prepared_youngs_modulus_structure(
                            prepared,
                            replay_by_key=outcome.replay_by_key,
                            scoring=scoring,
                        )
                    )
                except SysIdReplayCancelled:
                    raise
                except Exception as exc:
                    if fail_fast:
                        raise
                    errors[structure_idx] = _format_structure_eval_error(exc)
                finally:
                    scoring_seconds += time.perf_counter() - scoring_started

    ordered_evaluations = {
        structure_idx: evaluations[structure_idx]
        for structure_idx in structures_by_idx
        if structure_idx in evaluations
    }
    ordered_errors = {
        structure_idx: errors[structure_idx]
        for structure_idx in structures_by_idx
        if structure_idx in errors and structure_idx not in evaluations
    }
    return YoungsModulusBatchEvaluation(
        evaluations=ordered_evaluations,
        errors=ordered_errors,
        replay_diagnostics=replay_diagnostics,
        prepared_structures=len(prepared_by_idx),
        scoring_seconds=float(scoring_seconds),
        total_seconds=float(time.perf_counter() - total_started),
        physical_slots_by_structure=physical_slots_by_structure,
    )


class CmaGenerationFailure(Exception):
    """Structure-local CMA generation failure with a machine-readable stage."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = str(stage)
        self.message = str(message)


@dataclass(frozen=True)
class CmaDistributionSnapshot:
    mean_log10: tuple[float, float, float]
    sigma: float
    covariance: dict[str, Any] | None = None


@dataclass(frozen=True)
class CmaGenerationRecord:
    generation_index: int
    structure_idx: int
    ask_samples_log10: tuple[tuple[float, float, float], ...]
    candidates: tuple[YoungsModulusCandidate, ...]
    raw_scores: tuple[YoungsModulusCandidateScore, ...]
    penalized_fitness: tuple[float, ...]
    penalty_metadata: tuple[dict[str, Any], ...]
    ask_distribution: CmaDistributionSnapshot
    post_tell_distribution: CmaDistributionSnapshot
    wave_seconds: float | None = None


@dataclass
class StructureCmaState:
    structure_idx: int
    optimizer: Any
    bounds: YoungsModulusCmaBounds
    effective_seed: int
    population_size: int
    status: str = "active"
    completed_generations: int = 0
    optimizer_samples_told: int = 0
    generations: list[CmaGenerationRecord] = field(default_factory=list)
    failure: CmaGenerationFailure | None = None
    stop_kind: str | None = None
    stop_conditions: dict[str, Any] = field(default_factory=dict)
    final_mean_log10: tuple[float, float, float] | None = None
    best_sample_log10: tuple[float, float, float] | None = None
    best_sample_fitness: float | None = None
    final_evaluation: YoungsModulusEvaluation | None = None
    gt_candidate: YoungsModulusCandidate | None = None
    artifact_errors: list[str] = field(default_factory=list)
    generation_artifacts: list[dict[str, Any]] = field(default_factory=list)
    # Active CMA box; None means unbounded (report bounds JSON null).
    search_bounds_log10: tuple[tuple[float, float, float], tuple[float, float, float]] | None = (
        None
    )
    max_sigma_log10: float | None = None


@dataclass(frozen=True)
class CmaGenerationWaveResult:
    records: dict[int, CmaGenerationRecord]
    failures: dict[int, CmaGenerationFailure]
    batch_evaluation: YoungsModulusBatchEvaluation | None


def _optimizer_mean_log10(optimizer: Any) -> tuple[float, float, float]:
    """Bounded phenotype mean in log10-E (``result.xfavorite``, not genotype ``mean``).

    With BoundTransform, pycma's internal ``es.mean`` can sit slightly outside the
    physical box; ``result.xfavorite`` is the mapped phenotype center that ask()
    samples and the fitted estimate already use.
    """
    return snapshot_xfavorite_log10(optimizer)


def _optimizer_sigma(optimizer: Any) -> float:
    return float(getattr(optimizer, "sigma", float("nan")))


def snapshot_optimizer_distribution(optimizer: Any) -> CmaDistributionSnapshot:
    return CmaDistributionSnapshot(
        mean_log10=_optimizer_mean_log10(optimizer),
        sigma=_optimizer_sigma(optimizer),
        covariance=optimizer_covariance_diagnostics(optimizer),
    )


def _validate_ask_population(
    samples: Sequence[Any],
    *,
    population_size: int,
    bounds: YoungsModulusCmaBounds,
    search_bounds_log10: tuple[tuple[float, ...], tuple[float, ...]]
    | None = None,
) -> tuple[tuple[float, ...], ...]:
    del bounds  # fixture ranges are not the search box unless search_bounds_log10 is set
    phenotype_dim = (
        len(search_bounds_log10[0]) if search_bounds_log10 is not None else 3
    )
    if len(samples) != int(population_size):
        raise CmaGenerationFailure(
            "generation_evaluation",
            f"ask population size {len(samples)} != {population_size}",
        )
    parsed: list[tuple[float, ...]] = []
    for sample in samples:
        if len(sample) != phenotype_dim:
            raise CmaGenerationFailure(
                "generation_evaluation",
                f"ask sample must have length {phenotype_dim}, got {len(sample)}",
            )
        values = tuple(float(v) for v in sample)
        if not all(math.isfinite(v) for v in values):
            raise CmaGenerationFailure(
                "generation_evaluation",
                "ask sample contains non-finite values",
            )
        if search_bounds_log10 is not None:
            lower, upper = search_bounds_log10
            values_list = list(values)
            for j, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
                if hi - lo <= 2.0 * _DEGENERATE_BOUND_EPS:
                    values_list[j] = 0.5 * (lo + hi)
                elif values_list[j] < lo - 1e-9 or values_list[j] > hi + 1e-9:
                    raise CmaGenerationFailure(
                        "generation_evaluation",
                        "ask sample outside search bounds",
                    )
            values = tuple(values_list)
        parsed.append(values)
    return tuple(parsed)


def _require_complete_candidate_indices(
    scores: Sequence[YoungsModulusCandidateScore],
    *,
    population_size: int,
) -> None:
    indices = [int(score.candidate_index) for score in scores]
    expected = list(range(int(population_size)))
    if sorted(indices) != expected or len(indices) != len(expected):
        raise CmaGenerationFailure(
            "generation_evaluation",
            f"candidate indices must be exactly 0..{population_size - 1}, got {indices}",
        )


def generation_score_summary(
    penalty_metadata: Sequence[Mapping[str, Any]],
    *,
    penalized_fitness: Sequence[float],
) -> dict[str, Any]:
    """Summarize eligible and penalized Sinkhorn scores for one generation.

    Sample variance/std use ``ddof=1`` and are JSON ``null`` when fewer than two
    values are available in that category.
    """

    def _stats(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
        finite = [float(v) for v in values if math.isfinite(float(v))]
        if not finite:
            return None, None, None
        mean = float(sum(finite) / len(finite))
        if len(finite) < 2:
            return mean, None, None
        var = float(sum((v - mean) ** 2 for v in finite) / (len(finite) - 1))
        return mean, var, float(math.sqrt(var))

    eligible = [
        float(meta["raw_aggregate_sinkhorn"])
        for meta in penalty_metadata
        if (not bool(meta.get("penalized")))
        and meta.get("raw_aggregate_sinkhorn") is not None
        and math.isfinite(float(meta["raw_aggregate_sinkhorn"]))
    ]
    eligible_mean, eligible_var, eligible_std = _stats(eligible)
    penalized_mean, penalized_var, penalized_std = _stats(penalized_fitness)
    n_penalized = sum(1 for meta in penalty_metadata if bool(meta.get("penalized")))
    return {
        "n_eligible": int(len(eligible)),
        "n_penalized": int(n_penalized),
        "eligible_mean": eligible_mean,
        "eligible_variance": eligible_var,
        "eligible_std": eligible_std,
        "best_eligible": float(min(eligible)) if eligible else None,
        "penalized_mean": penalized_mean,
        "penalized_variance": penalized_var,
        "penalized_std": penalized_std,
    }


def force_magnitude_log_ratio_penalty(
    per_direction_norms: Mapping[int, Mapping[str, float | None]] | None,
    *,
    floor_n: float = FORCE_FLOOR_N,
) -> float:
    """Mean |log(sim‖F‖ / real‖F‖)| over directions with finite real and sim norms.

    Each side is floored at ``floor_n`` before the ratio (same force floor as
    holdout magnitude gates). Directions missing either side are skipped.
    Returns 0.0 when no usable direction remains.
    """
    if not per_direction_norms:
        return 0.0
    floor = float(floor_n)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor_n must be positive and finite, got {floor_n}")
    terms: list[float] = []
    for norms in per_direction_norms.values():
        real = norms.get("real")
        sim = norms.get("sim")
        if real is None or sim is None:
            continue
        real_f = float(real)
        sim_f = float(sim)
        if not (math.isfinite(real_f) and math.isfinite(sim_f)):
            continue
        terms.append(abs(math.log(max(sim_f, floor) / max(real_f, floor))))
    if not terms:
        return 0.0
    return float(sum(terms) / len(terms))


def penalize_youngs_modulus_scores(
    scores: Sequence[YoungsModulusCandidateScore],
    *,
    force_magnitude_weight: float = 0.0,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Replace invalid scores with worst_finite + max(1, abs(worst_finite)).

    Eligible fitness is ``aggregate_sinkhorn + force_magnitude_weight *
    force_magnitude_log_ratio_penalty(...)``. Weight ``<= 0`` preserves
    Sinkhorn-only fitness (magnitude penalty recorded as 0).
    """
    ordered = sorted(scores, key=lambda score: int(score.candidate_index))
    _require_complete_candidate_indices(ordered, population_size=len(ordered))
    weight = float(force_magnitude_weight)
    if not math.isfinite(weight):
        raise CmaGenerationFailure(
            "penalty",
            f"force_magnitude_weight must be finite, got {force_magnitude_weight}",
        )
    eligible = [
        float(score.aggregate_sinkhorn)
        for score in ordered
        if (not score.disqualified) and math.isfinite(float(score.aggregate_sinkhorn))
    ]
    if not eligible:
        raise CmaGenerationFailure(
            "all_invalid",
            "no eligible finite scores in generation",
        )
    worst_finite = max(eligible)
    penalty = worst_finite + max(1.0, abs(worst_finite))
    if not math.isfinite(penalty):
        raise CmaGenerationFailure(
            "penalty",
            "penalty overflowed to a non-finite value",
        )
    fitness: list[float] = []
    metadata: list[dict[str, Any]] = []
    for score in ordered:
        raw = float(score.aggregate_sinkhorn)
        invalid = bool(score.disqualified) or (not math.isfinite(raw))
        if weight <= 0.0:
            mag_pen = 0.0
        else:
            mag_pen = force_magnitude_log_ratio_penalty(
                score.per_direction_mean_hold_force_norm_n
            )
        if invalid:
            value = penalty
        else:
            value = raw + weight * mag_pen
            if not math.isfinite(value):
                raise CmaGenerationFailure(
                    "penalty",
                    "force-magnitude fitness overflowed to a non-finite value",
                )
        fitness.append(float(value))
        metadata.append(
            {
                "candidate_index": int(score.candidate_index),
                "penalized": bool(invalid),
                "raw_aggregate_sinkhorn": raw,
                "fitness": float(value),
                "disqualification_reason": score.disqualification_reason,
                "force_magnitude_penalty": float(mag_pen),
                "force_magnitude_weight": float(weight),
            }
        )
    return fitness, metadata


# After this many additional ask()/evaluate cycles still all-DQ, fall back to a
# flat-penalty tell so CMA can move/shrink instead of killing the structure.
DEFAULT_ALL_INVALID_REASKS = 3
ALL_INVALID_FLAT_PENALTY = 1.0e12


def flat_penalize_all_invalid_scores(
    scores: Sequence[YoungsModulusCandidateScore],
    *,
    flat_penalty: float = ALL_INVALID_FLAT_PENALTY,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Assign a uniform huge fitness when no eligible scores exist.

    Used only after re-asks are exhausted so ``tell()`` still updates the
    distribution away from an unstable region.
    """
    ordered = sorted(scores, key=lambda score: int(score.candidate_index))
    _require_complete_candidate_indices(ordered, population_size=len(ordered))
    penalty = float(flat_penalty)
    if not math.isfinite(penalty) or penalty <= 0.0:
        raise CmaGenerationFailure(
            "penalty",
            f"flat penalty must be a positive finite value, got {penalty}",
        )
    fitness: list[float] = []
    metadata: list[dict[str, Any]] = []
    for score in ordered:
        raw = float(score.aggregate_sinkhorn)
        fitness.append(penalty)
        metadata.append(
            {
                "candidate_index": int(score.candidate_index),
                "penalized": True,
                "raw_aggregate_sinkhorn": raw,
                "fitness": penalty,
                "disqualification_reason": score.disqualification_reason,
                "flat_penalty_tell": True,
            }
        )
    return fitness, metadata


def _annotate_penalty_metadata(
    metadata: list[dict[str, Any]],
    *,
    all_invalid_reasks: int,
) -> list[dict[str, Any]]:
    if int(all_invalid_reasks) <= 0:
        return metadata
    out: list[dict[str, Any]] = []
    for meta in metadata:
        annotated = dict(meta)
        annotated["all_invalid_reasks"] = int(all_invalid_reasks)
        out.append(annotated)
    return out


def _update_best_sample(
    state: StructureCmaState,
    *,
    samples_log10: Sequence[tuple[float, float, float]],
    fitness: Sequence[float],
) -> None:
    for sample, value in zip(samples_log10, fitness, strict=True):
        if not math.isfinite(float(value)):
            continue
        if state.best_sample_fitness is None or float(value) < float(
            state.best_sample_fitness
        ):
            state.best_sample_fitness = float(value)
            state.best_sample_log10 = tuple(float(v) for v in sample)  # type: ignore[assignment]


def run_cma_generation_wave(
    active_states: Mapping[int, StructureCmaState],
    *,
    evaluate_fn: Callable[..., YoungsModulusBatchEvaluation],
    generation_index: int,
    all_invalid_reasks: int = DEFAULT_ALL_INVALID_REASKS,
    force_magnitude_weight: float = 0.0,
) -> CmaGenerationWaveResult:
    """Ask active optimizers, evaluate fused, then tell independently.

    If a structure's population is entirely disqualified (`all_invalid`):
    1. re-``ask()`` / re-evaluate up to ``all_invalid_reasks`` more times, then
    2. if still all-DQ, ``tell()`` with :data:`ALL_INVALID_FLAT_PENALTY` so CMA
       can move/shrink instead of failing the structure.

    Pass ``all_invalid_reasks=0`` to keep the legacy fail-without-tell behavior.
    """
    if not active_states:
        return CmaGenerationWaveResult(records={}, failures={}, batch_evaluation=None)

    reask_budget = max(0, int(all_invalid_reasks))
    ordered_indices = list(active_states.keys())
    ask_samples: dict[int, Any] = {}
    ask_log10: dict[int, tuple[tuple[float, float, float], ...]] = {}
    ask_distributions: dict[int, CmaDistributionSnapshot] = {}
    structure_candidates: list[tuple[int, tuple[YoungsModulusCandidate, ...]]] = []
    failures: dict[int, CmaGenerationFailure] = {}
    records: dict[int, CmaGenerationRecord] = {}
    reask_counts: dict[int, int] = {idx: 0 for idx in ordered_indices}
    wave_seconds = 0.0
    last_batch: YoungsModulusBatchEvaluation | None = None

    def _ask_structure(structure_idx: int) -> tuple[int, tuple[YoungsModulusCandidate, ...]]:
        state = active_states[structure_idx]
        ask_distributions[structure_idx] = snapshot_optimizer_distribution(
            state.optimizer
        )
        samples = state.optimizer.ask()
        ask_samples[structure_idx] = samples
        parsed = _validate_ask_population(
            samples,
            population_size=state.population_size,
            bounds=state.bounds,
            search_bounds_log10=state.search_bounds_log10,
        )
        ask_log10[structure_idx] = parsed
        candidates = tuple(candidates_from_log10_vector(row) for row in parsed)
        return (int(structure_idx), candidates)

    def _commit_tell(
        structure_idx: int,
        *,
        ordered_scores: tuple[YoungsModulusCandidateScore, ...],
        fitness: list[float],
        metadata: list[dict[str, Any]],
        update_best: bool,
    ) -> None:
        state = active_states[structure_idx]
        samples = ask_samples[structure_idx]
        state.optimizer.tell(samples, fitness)
        clamp_optimizer_sigma(state.optimizer, max_sigma_log10=state.max_sigma_log10)
        state.completed_generations += 1
        state.optimizer_samples_told += len(fitness)
        if update_best:
            _update_best_sample(
                state,
                samples_log10=ask_log10[structure_idx],
                fitness=fitness,
            )
        annotated = _annotate_penalty_metadata(
            metadata,
            all_invalid_reasks=reask_counts.get(structure_idx, 0),
        )
        record = CmaGenerationRecord(
            generation_index=int(generation_index),
            structure_idx=int(structure_idx),
            ask_samples_log10=ask_log10[structure_idx],
            candidates=tuple(score.candidate for score in ordered_scores),
            raw_scores=ordered_scores,
            penalized_fitness=tuple(fitness),
            penalty_metadata=tuple(annotated),
            ask_distribution=ask_distributions[structure_idx],
            post_tell_distribution=snapshot_optimizer_distribution(state.optimizer),
            wave_seconds=wave_seconds,
        )
        state.generations.append(record)
        records[structure_idx] = record

    def _ordered_scores_from_evaluation(
        structure_idx: int,
        batch: YoungsModulusBatchEvaluation,
    ) -> tuple[YoungsModulusCandidateScore, ...]:
        state = active_states[structure_idx]
        if structure_idx in batch.errors:
            raise CmaGenerationFailure(
                "generation_evaluation",
                str(batch.errors[structure_idx]),
            )
        if structure_idx not in batch.evaluations:
            raise CmaGenerationFailure(
                "generation_evaluation",
                "missing evaluation for structure",
            )
        evaluation = batch.evaluations[structure_idx]
        _require_complete_candidate_indices(
            evaluation.scores,
            population_size=state.population_size,
        )
        score_by_index = {
            int(score.candidate_index): score for score in evaluation.scores
        }
        return tuple(score_by_index[i] for i in range(state.population_size))

    for structure_idx in ordered_indices:
        state = active_states[structure_idx]
        try:
            structure_candidates.append(_ask_structure(structure_idx))
        except CmaGenerationFailure as exc:
            state.failure = exc
            state.status = "failed"
            failures[structure_idx] = exc

    if not structure_candidates:
        return CmaGenerationWaveResult(
            records={},
            failures=failures,
            batch_evaluation=None,
        )

    pending = {int(idx) for idx, _ in structure_candidates}
    batch_started = time.perf_counter()
    last_batch = evaluate_fn(structures=structure_candidates, wave_kind="generation")
    wave_seconds = float(time.perf_counter() - batch_started)

    while pending:
        still_pending: set[int] = set()
        for structure_idx in sorted(pending):
            state = active_states[structure_idx]
            try:
                ordered_scores = _ordered_scores_from_evaluation(
                    structure_idx, last_batch
                )
                try:
                    fitness, metadata = penalize_youngs_modulus_scores(
                        ordered_scores,
                        force_magnitude_weight=force_magnitude_weight,
                    )
                except CmaGenerationFailure as exc:
                    if exc.stage != "all_invalid":
                        raise
                    if reask_counts[structure_idx] < reask_budget:
                        reask_counts[structure_idx] += 1
                        still_pending.add(structure_idx)
                        continue
                    if reask_budget <= 0 and reask_counts[structure_idx] == 0:
                        # Legacy: no re-asks configured → fail without tell.
                        raise
                    fitness, metadata = flat_penalize_all_invalid_scores(ordered_scores)
                    _commit_tell(
                        structure_idx,
                        ordered_scores=ordered_scores,
                        fitness=fitness,
                        metadata=metadata,
                        update_best=False,
                    )
                    continue
                _commit_tell(
                    structure_idx,
                    ordered_scores=ordered_scores,
                    fitness=fitness,
                    metadata=metadata,
                    update_best=True,
                )
            except CmaGenerationFailure as exc:
                state.failure = exc
                state.status = "failed"
                failures[structure_idx] = exc

        if not still_pending:
            break

        retry_candidates: list[tuple[int, tuple[YoungsModulusCandidate, ...]]] = []
        for structure_idx in sorted(still_pending):
            state = active_states[structure_idx]
            try:
                retry_candidates.append(_ask_structure(structure_idx))
            except CmaGenerationFailure as exc:
                state.failure = exc
                state.status = "failed"
                failures[structure_idx] = exc
                still_pending.discard(structure_idx)

        if not retry_candidates:
            break

        batch_started = time.perf_counter()
        last_batch = evaluate_fn(structures=retry_candidates, wave_kind="generation")
        wave_seconds += float(time.perf_counter() - batch_started)
        pending = {int(idx) for idx, _ in retry_candidates}

    return CmaGenerationWaveResult(
        records=records,
        failures=failures,
        batch_evaluation=last_batch,
    )


@dataclass(frozen=True)
class YoungsModulusCmaFitResult:
    states: dict[int, StructureCmaState]
    fitted_structure_indices: tuple[int, ...]
    failed_structure_indices: tuple[int, ...]
    generation_waves: int
    final_mean_batch: YoungsModulusBatchEvaluation | None
    timing: dict[str, Any] = field(default_factory=dict)


def snapshot_xfavorite_log10(optimizer: Any) -> tuple[float, ...]:
    """Snapshot pycma's bounded phenotype mean (``result.xfavorite``)."""
    result = getattr(optimizer, "result", None)
    favorite = getattr(result, "xfavorite", None)
    if favorite is None:
        raise ValueError("optimizer.result.xfavorite is unavailable")
    values = tuple(float(v) for v in favorite)
    if len(values) not in (3, 4, 5, 6, 9, 10):
        raise ValueError(
            f"xfavorite must have length 3, 4, 5, 6, 9, or 10, got {len(values)}"
        )
    return values


def optimizer_covariance_diagnostics(optimizer: Any) -> dict[str, Any]:
    """Report C, sigma, scaling, phenotype std, and effective unbounded covariance."""
    C = np.asarray(optimizer.C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"optimizer.C must be square 2-d, got shape {C.shape}")
    n = int(C.shape[0])
    sigma = float(optimizer.sigma)
    scaling = np.asarray(optimizer.sigma_vec.scaling, dtype=float).reshape(-1)
    if scaling.size == 1:
        scaling = np.full(n, float(scaling.item()), dtype=float)
    elif scaling.size != n:
        raise ValueError(
            f"sigma_vec.scaling length {scaling.size} does not match C dim {n}"
        )
    scale_diag = np.diag(scaling)
    effective = (sigma**2) * (scale_diag @ C @ scale_diag)
    phenotype_std = tuple(
        float(v) for v in (sigma * scaling * np.sqrt(np.diag(C)))
    )
    return {
        "C": C.tolist(),
        "sigma": sigma,
        "sigma_vec_scaling": scaling.tolist(),
        "phenotype_std": phenotype_std,
        "effective_unbounded_covariance": effective.tolist(),
    }


def _stop_mapping(optimizer: Any) -> dict[str, Any]:
    stop = optimizer.stop()
    if stop is None:
        return {}
    if isinstance(stop, dict):
        return dict(stop)
    return {"stop": stop}


def _apply_stop_transition(
    state: StructureCmaState,
    *,
    max_generations: int,
) -> bool:
    """Return True when the structure newly transitions to stopped_pending_final."""
    if state.status != "active":
        return False
    stop_map = _stop_mapping(state.optimizer)
    hit_cap = int(state.completed_generations) >= int(max_generations)
    hit_pycma = bool(stop_map)
    if not hit_cap and not hit_pycma:
        return False
    if hit_cap and hit_pycma:
        state.stop_kind = "both"
    elif hit_cap:
        state.stop_kind = "generation_cap"
    else:
        state.stop_kind = "pycma"
    state.stop_conditions = stop_map
    state.final_mean_log10 = snapshot_xfavorite_log10(state.optimizer)
    state.status = "stopped_pending_final_evaluation"
    return True


def _evaluate_final_means(
    pending_states: Mapping[int, StructureCmaState],
    *,
    evaluate_fn: Callable[..., YoungsModulusBatchEvaluation],
) -> YoungsModulusBatchEvaluation | None:
    if not pending_states:
        return None
    structures: list[tuple[int, tuple[YoungsModulusCandidate, ...]]] = []
    for structure_idx, state in pending_states.items():
        if state.final_mean_log10 is None:
            state.status = "failed"
            state.failure = CmaGenerationFailure(
                "final_mean",
                "missing final mean snapshot",
            )
            continue
        candidate = candidates_from_log10_vector(state.final_mean_log10)
        structures.append((int(structure_idx), (candidate,)))
    if not structures:
        return None
    batch = evaluate_fn(structures=structures, wave_kind="final_mean")
    for structure_idx, _cands in structures:
        state = pending_states[structure_idx]
        try:
            if structure_idx in batch.errors:
                raise CmaGenerationFailure(
                    "final_mean",
                    str(batch.errors[structure_idx]),
                )
            if structure_idx not in batch.evaluations:
                raise CmaGenerationFailure(
                    "final_mean",
                    "missing final-mean evaluation",
                )
            evaluation = batch.evaluations[structure_idx]
            if len(evaluation.scores) != 1 or int(evaluation.scores[0].candidate_index) != 0:
                raise CmaGenerationFailure(
                    "final_mean",
                    "final-mean evaluation must use candidate index 0",
                )
            score = evaluation.scores[0]
            if score.disqualified or not math.isfinite(float(score.aggregate_sinkhorn)):
                raise CmaGenerationFailure(
                    "final_mean",
                    score.disqualification_reason or "final mean invalid",
                )
            state.final_evaluation = evaluation
            state.status = "fitted"
        except CmaGenerationFailure as exc:
            state.failure = exc
            state.status = "failed"
    return batch


@dataclass
class StructureCmaCheckpointRecord:
    structure_idx: int
    optimizer: Any
    completed_generations: int
    optimizer_samples_told: int
    best_sample_log10: tuple[float, float, float] | None
    best_sample_fitness: float | None
    generations: list[CmaGenerationRecord]
    effective_seed: int
    population_size: int
    status: str
    search_bounds_log10: (
        tuple[tuple[float, float, float], tuple[float, float, float]] | None
    )
    max_sigma_log10: float | None
    gt_candidate: YoungsModulusCandidate | None
    final_mean_log10: tuple[float, float, float] | None


def _checkpoint_status_for_persist(state: StructureCmaState) -> str:
    """Checkpoint mid-run states should resume as active optimizers."""
    if state.status in {"failed", "stopped_pending_final_evaluation"}:
        return "active"
    return str(state.status)


def build_cma_optimizer_checkpoint(
    states: Mapping[int, StructureCmaState],
    *,
    counters: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build an in-memory checkpoint payload from live optimizer states."""
    structures: dict[int, StructureCmaCheckpointRecord] = {}
    for structure_idx, state in states.items():
        if int(state.completed_generations) <= 0:
            continue
        structures[int(structure_idx)] = StructureCmaCheckpointRecord(
            structure_idx=int(structure_idx),
            optimizer=state.optimizer,
            completed_generations=int(state.completed_generations),
            optimizer_samples_told=int(state.optimizer_samples_told),
            best_sample_log10=state.best_sample_log10,
            best_sample_fitness=state.best_sample_fitness,
            generations=list(state.generations),
            effective_seed=int(state.effective_seed),
            population_size=int(state.population_size),
            status=_checkpoint_status_for_persist(state),
            search_bounds_log10=state.search_bounds_log10,
            max_sigma_log10=state.max_sigma_log10,
            gt_candidate=state.gt_candidate,
            final_mean_log10=state.final_mean_log10,
        )
    return {
        "version": int(CMA_CHECKPOINT_VERSION),
        "structures": structures,
        "counters": {str(key): int(value) for key, value in (counters or {}).items()},
    }


def dump_cma_optimizer_checkpoint(
    path: Path | str,
    states: Mapping[int, StructureCmaState],
    *,
    counters: Mapping[str, int] | None = None,
) -> None:
    """Atomically pickle optimizer state after at least one successful tell."""
    payload = build_cma_optimizer_checkpoint(states, counters=counters)
    if not payload["structures"]:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            cloudpickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_cma_optimizer_checkpoint(path: Path | str) -> dict[str, Any]:
    """Load a checkpoint written by :func:`dump_cma_optimizer_checkpoint`."""
    target = Path(path)
    with target.open("rb") as fh:
        payload = cloudpickle.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint must be a mapping, got {type(payload)!r}")
    version = int(payload.get("version", -1))
    if version != int(CMA_CHECKPOINT_VERSION):
        raise ValueError(
            f"unsupported checkpoint version {version}; expected {CMA_CHECKPOINT_VERSION}"
        )
    structures = payload.get("structures")
    if not isinstance(structures, dict) or not structures:
        raise ValueError("checkpoint contains no structure optimizer state")
    return payload


def apply_cma_checkpoint_to_states(
    states: Mapping[int, StructureCmaState],
    checkpoint: Mapping[str, Any],
) -> dict[str, int]:
    """Restore optimizer progress onto freshly constructed structure states."""
    records = checkpoint["structures"]
    for structure_idx, record in records.items():
        idx = int(structure_idx)
        if idx not in states:
            raise KeyError(f"checkpoint structure {idx} missing from live states")
        state = states[idx]
        if not isinstance(record, StructureCmaCheckpointRecord):
            raise TypeError(
                f"checkpoint record for structure {idx} has unexpected type {type(record)!r}"
            )
        state.optimizer = record.optimizer
        state.completed_generations = int(record.completed_generations)
        state.optimizer_samples_told = int(record.optimizer_samples_told)
        state.best_sample_log10 = record.best_sample_log10
        state.best_sample_fitness = record.best_sample_fitness
        state.generations = list(record.generations)
        state.effective_seed = int(record.effective_seed)
        state.population_size = int(record.population_size)
        state.search_bounds_log10 = record.search_bounds_log10
        state.max_sigma_log10 = record.max_sigma_log10
        state.gt_candidate = record.gt_candidate
        state.final_mean_log10 = record.final_mean_log10
        state.failure = None
        state.stop_kind = None
        state.stop_conditions = {}
        if record.status == "fitted":
            state.status = "fitted"
        else:
            state.status = "active"
    counters = checkpoint.get("counters") or {}
    return {str(key): int(value) for key, value in counters.items()}


def fit_youngs_modulus_structures(
    states: Mapping[int, StructureCmaState],
    *,
    max_generations: int,
    evaluate_fn: Callable[..., YoungsModulusBatchEvaluation],
    on_progress: Callable[[Mapping[int, StructureCmaState]], None] | None = None,
    on_generation_wave: Callable[[CmaGenerationWaveResult], None] | None = None,
    force_magnitude_weight: float = 0.0,
) -> YoungsModulusCmaFitResult:
    """Coordinate synchronized waves until active optimizers stop, then score means."""
    if int(max_generations) <= 0:
        raise ValueError("max_generations must be positive")
    ordered = {int(idx): states[idx] for idx in states}
    for state in ordered.values():
        _apply_stop_transition(state, max_generations=max_generations)
    if on_progress is not None:
        on_progress(ordered)

    fit_started = time.perf_counter()
    wave_timings: list[dict[str, Any]] = []
    generation_waves = max(
        (int(state.completed_generations) for state in ordered.values()),
        default=0,
    )
    while True:
        active = {
            idx: state
            for idx, state in ordered.items()
            if state.status == "active"
        }
        if not active:
            break
        wave = run_cma_generation_wave(
            active,
            evaluate_fn=evaluate_fn,
            generation_index=generation_waves,
            force_magnitude_weight=force_magnitude_weight,
        )
        if wave.records:
            seconds = float(next(iter(wave.records.values())).wave_seconds or 0.0)
        else:
            seconds = 0.0
        wave_timings.append(
            {
                "wave_index": int(generation_waves),
                "wave_kind": "generation",
                "seconds": seconds,
                "active_structure_indices": [int(idx) for idx in active],
            }
        )
        generation_waves += 1
        for idx, state in active.items():
            if idx in wave.failures:
                continue
            _apply_stop_transition(state, max_generations=max_generations)
        if on_generation_wave is not None and wave.records:
            on_generation_wave(wave)
        if on_progress is not None:
            on_progress(ordered)

    pending = {
        idx: state
        for idx, state in ordered.items()
        if state.status == "stopped_pending_final_evaluation"
    }
    final_started = time.perf_counter()
    final_batch = _evaluate_final_means(pending, evaluate_fn=evaluate_fn)
    if pending:
        wave_timings.append(
            {
                "wave_index": int(generation_waves),
                "wave_kind": "final_mean",
                "seconds": float(time.perf_counter() - final_started),
                "active_structure_indices": [int(idx) for idx in pending],
            }
        )
    if on_progress is not None:
        on_progress(ordered)

    fitted = tuple(
        idx for idx, state in ordered.items() if state.status == "fitted"
    )
    failed = tuple(
        idx for idx, state in ordered.items() if state.status == "failed"
    )
    return YoungsModulusCmaFitResult(
        states=dict(ordered),
        fitted_structure_indices=fitted,
        failed_structure_indices=failed,
        generation_waves=generation_waves,
        final_mean_batch=final_batch,
        timing={
            "fit_seconds": float(time.perf_counter() - fit_started),
            "waves": wave_timings,
        },
    )


def to_strict_jsonable(value: Any) -> Any:
    """Recursively convert values to strict-JSON-safe Python builtins."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"non-finite JSON value: {number}")
        return number
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.ndarray):
        return to_strict_jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): to_strict_jsonable(item) for key, item in value.items()}
    # NamedTuple candidate types are also Sequence; check before the
    # generic Sequence branch so they serialize as labeled objects.
    if isinstance(value, SupportKpYoungsCandidate):
        out = {
            "support_kp": to_strict_jsonable(value.support_kp),
            "spur": to_strict_jsonable(value.spur),
            "stem": to_strict_jsonable(value.stem),
        }
        if value.spur_youngs is not None:
            out["spur_youngs"] = to_strict_jsonable(value.spur_youngs)
        if value.stem_youngs is not None:
            out["stem_youngs"] = to_strict_jsonable(value.stem_youngs)
        if value.support_roll_kp is not None:
            out["support_roll_kp"] = to_strict_jsonable(value.support_roll_kp)
        return out
    if isinstance(value, YoungsModulusCandidate):
        return {
            "primary": to_strict_jsonable(value.primary),
            "spur": to_strict_jsonable(value.spur),
            "stem": to_strict_jsonable(value.stem),
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [to_strict_jsonable(item) for item in value]
    raise TypeError(f"value is not strict-JSON serializable: {type(value)!r}")


def _candidate_first_component(candidate: Any) -> float:
    """First phenotype slot: ``support_kp`` when present, else ``primary``."""
    support_kp = getattr(candidate, "support_kp", None)
    return float(support_kp) if support_kp is not None else float(candidate.primary)


def _candidate_to_e_list(candidate: Any) -> list[float]:
    out = [
        _candidate_first_component(candidate),
        float(candidate.spur),
        float(candidate.stem),
    ]
    spur_y = getattr(candidate, "spur_youngs", None)
    stem_y = getattr(candidate, "stem_youngs", None)
    if spur_y is not None and stem_y is not None:
        out.extend([float(spur_y), float(stem_y)])
    roll = getattr(candidate, "support_roll_kp", None)
    if roll is not None:
        out.append(float(roll))
    spur_d = getattr(candidate, "spur_damping_ratio", None)
    stem_d = getattr(candidate, "stem_damping_ratio", None)
    joint_z = getattr(candidate, "support_joint_zeta", None)
    has_damping = spur_d is not None and stem_d is not None and joint_z is not None
    if has_damping:
        out.extend([float(spur_d), float(stem_d), float(joint_z)])
    primary_density = getattr(candidate, "primary_density", None)
    if primary_density is not None and has_damping:
        out.append(float(primary_density))
    return out


def _candidate_to_log10_list(candidate: Any) -> list[float]:
    """Phenotype coords: log10 for stiffness dims (and primary_density); identity
    for linear ζ dims."""
    if (
        getattr(candidate, "spur_damping_ratio", None) is not None
        and getattr(candidate, "stem_damping_ratio", None) is not None
        and getattr(candidate, "support_joint_zeta", None) is not None
    ):
        return list(log10_vector_from_candidate(candidate))
    return [math.log10(v) for v in _candidate_to_e_list(candidate)]


def evaluated_history_extrema(
    generations: Sequence[CmaGenerationRecord],
) -> dict[str, list[float] | None]:
    """Component-wise extrema of samples actually submitted in CMA populations."""
    samples = [
        sample
        for generation in generations
        for sample in generation.ask_samples_log10
    ]
    if not samples:
        return {
            "min_log10_e": None,
            "max_log10_e": None,
            "min_e_pa": None,
            "max_e_pa": None,
        }

    log10_samples = np.asarray(samples, dtype=float)
    min_log10 = log10_samples.min(axis=0)
    max_log10 = log10_samples.max(axis=0)
    return {
        "min_log10_e": min_log10.tolist(),
        "max_log10_e": max_log10.tolist(),
        "min_e_pa": np.power(10.0, min_log10).tolist(),
        "max_e_pa": np.power(10.0, max_log10).tolist(),
    }


def structure_cma_report_snapshot(
    state: StructureCmaState,
    *,
    base_seed: int,
    initial_sigma_log10: float,
    replay_candidate_evaluations: int = 0,
    final_mean_evaluations: int = 0,
    physical_env_slots: int = 0,
) -> dict[str, Any]:
    """Build a per-structure CMA report fragment."""
    try:
        covariance = optimizer_covariance_diagnostics(state.optimizer)
    except (AttributeError, TypeError, ValueError):
        covariance = None

    generations = []
    for record in state.generations:
        generations.append(
            {
                "generation_index": int(record.generation_index),
                "ask_samples_log10": [list(row) for row in record.ask_samples_log10],
                "penalized_fitness": list(record.penalized_fitness),
                "penalty_metadata": list(record.penalty_metadata),
                "score_summary": {
                    **generation_score_summary(
                        record.penalty_metadata,
                        penalized_fitness=record.penalized_fitness,
                    ),
                    **_eligible_mean_hold_summary(record.raw_scores),
                },
                "wave_seconds": (
                    None
                    if record.wave_seconds is None
                    else float(record.wave_seconds)
                ),
                "raw_scores": [
                    {
                        "candidate_index": int(score.candidate_index),
                        "aggregate_sinkhorn": float(score.aggregate_sinkhorn),
                        "disqualified": bool(score.disqualified),
                        "disqualification_reason": score.disqualification_reason,
                        "per_direction_sinkhorn": {
                            str(k): float(v)
                            for k, v in score.per_direction_sinkhorn.items()
                        },
                        "mean_hold_force_err_n": score.mean_hold_force_err_n,
                        "mean_hold_torque_err_nm": score.mean_hold_torque_err_nm,
                        "mean_hold_woody_start_m": score.mean_hold_woody_start_m,
                        "mean_hold_woody_bend_rad": score.mean_hold_woody_bend_rad,
                        "per_direction_mean_hold_force_err_n": score.per_direction_mean_hold_force_err_n,
                        "per_direction_mean_hold_torque_err_nm": score.per_direction_mean_hold_torque_err_nm,
                        "per_direction_mean_hold_woody_start_m": score.per_direction_mean_hold_woody_start_m,
                        "per_direction_mean_hold_woody_bend_rad": score.per_direction_mean_hold_woody_bend_rad,
                        "per_direction_mean_hold_force_norm_n": score.per_direction_mean_hold_force_norm_n,
                        "per_direction_mean_hold_torque_norm_nm": score.per_direction_mean_hold_torque_norm_nm,
                        "paired_force_rmse_n": score.paired_force_rmse_n,
                        "paired_bend_rmse_rad": score.paired_bend_rmse_rad,
                        "per_direction_paired_force_rmse_n": score.per_direction_paired_force_rmse_n,
                        "paired_torque_rmse_nm": score.paired_torque_rmse_nm,
                        "paired_position_rmse_m": score.paired_position_rmse_m,
                    }
                    for score in record.raw_scores
                ],
                "ask_distribution": {
                    "mean_log10": list(record.ask_distribution.mean_log10),
                    "sigma": float(record.ask_distribution.sigma),
                    "covariance": record.ask_distribution.covariance,
                },
                "post_tell_distribution": {
                    "mean_log10": list(record.post_tell_distribution.mean_log10),
                    "sigma": float(record.post_tell_distribution.sigma),
                    "covariance": record.post_tell_distribution.covariance,
                },
            }
        )

    final_mean = None
    if state.final_mean_log10 is not None:
        mean_candidate = candidates_from_log10_vector(state.final_mean_log10)
        final_mean = {
            "log10_e": list(state.final_mean_log10),
            "e_pa": _candidate_to_e_list(mean_candidate),
        }
        if state.final_evaluation is not None and state.final_evaluation.scores:
            score = state.final_evaluation.scores[0]
            final_mean["aggregate_sinkhorn"] = float(score.aggregate_sinkhorn)
            final_mean["per_direction_sinkhorn"] = {
                str(k): float(v) for k, v in score.per_direction_sinkhorn.items()
            }

    best_sample = None
    if state.best_sample_log10 is not None:
        best_candidate = candidates_from_log10_vector(state.best_sample_log10)
        best_sample = {
            "log10_e": list(state.best_sample_log10),
            "e_pa": _candidate_to_e_list(best_candidate),
            "fitness": state.best_sample_fitness,
        }

    gt = None
    if state.gt_candidate is not None:
        gt = {
            "e_pa": _candidate_to_e_list(state.gt_candidate),
            "log10_e": _candidate_to_log10_list(state.gt_candidate),
        }

    failure = None
    if state.failure is not None:
        failure = {
            "stage": state.failure.stage,
            "message": state.failure.message,
        }

    return {
        "structure_idx": int(state.structure_idx),
        "status": str(state.status),
        "base_seed": int(base_seed),
        "effective_seed": int(state.effective_seed),
        "initial_sigma_log10": float(initial_sigma_log10),
        "population_size": int(state.population_size),
        "bounds": search_bounds_report_payload(state.search_bounds_log10),
        "completed_generations": int(state.completed_generations),
        "optimizer_samples_told": int(state.optimizer_samples_told),
        "replay_candidate_evaluations": int(replay_candidate_evaluations),
        "final_mean_evaluations": int(final_mean_evaluations),
        "physical_env_slots": int(physical_env_slots),
        "stop_kind": state.stop_kind,
        "stop_conditions": dict(state.stop_conditions),
        "generations": generations,
        "final_mean": final_mean,
        "best_sample": best_sample,
        "gt": gt,
        "evaluated_history_extrema": evaluated_history_extrema(state.generations),
        "covariance": covariance,
        "failure": failure,
        "artifact_errors": list(state.artifact_errors),
        "generation_artifacts": list(state.generation_artifacts),
    }


def aggregate_fitted_youngs_modulus_stats(
    *,
    fitted_candidates: Sequence[YoungsModulusCandidate],
    gt_candidates: Sequence[YoungsModulusCandidate],
    requested_count: int,
    failed_count: int,
) -> dict[str, Any]:
    """Component-wise cross-structure aggregate statistics for fitted means."""
    fitted_count = len(fitted_candidates)
    if fitted_count == 0:
        return {
            "requested_structures": int(requested_count),
            "fitted_structures": 0,
            "failed_structures": int(failed_count),
            "mean_log10_e": None,
            "geometric_mean_e_pa": None,
            "mean_e_pa": None,
            "min_e_pa": None,
            "max_e_pa": None,
            "mean_gt_e_pa": None,
            "sample_cov_log10_e": None,
            "sample_std_log10_e": None,
        }

    e_matrix = np.asarray(
        [_candidate_to_e_list(candidate) for candidate in fitted_candidates],
        dtype=float,
    )
    log_matrix = np.log10(e_matrix)
    mean_log10 = log_matrix.mean(axis=0)
    geometric_mean = 10.0 ** mean_log10
    mean_e = e_matrix.mean(axis=0)
    min_e = e_matrix.min(axis=0)
    max_e = e_matrix.max(axis=0)

    mean_gt = None
    if gt_candidates:
        gt_matrix = np.asarray(
            [_candidate_to_e_list(candidate) for candidate in gt_candidates],
            dtype=float,
        )
        mean_gt = gt_matrix.mean(axis=0).tolist()

    if fitted_count < 2:
        cov = None
        std = None
    else:
        cov = np.cov(log_matrix, rowvar=False, ddof=1).tolist()
        std = np.std(log_matrix, axis=0, ddof=1).tolist()

    return {
        "requested_structures": int(requested_count),
        "fitted_structures": int(fitted_count),
        "failed_structures": int(failed_count),
        "mean_log10_e": mean_log10.tolist(),
        "geometric_mean_e_pa": geometric_mean.tolist(),
        "mean_e_pa": mean_e.tolist(),
        "min_e_pa": min_e.tolist(),
        "max_e_pa": max_e.tolist(),
        "mean_gt_e_pa": mean_gt,
        "sample_cov_log10_e": cov,
        "sample_std_log10_e": std,
    }
