# Sys-ID scoring and bags handbook

## Document status

| Field | Value |
| ----- | ----- |
| Last reviewed | 2026-08-27 |
| Code owners | `apple_pick_sim/system_id/mmd_features.py`, `apple_pick_sim/system_id/mmd.py`, `apple_pick_sim/system_id/wasserstein.py`, `apple_pick_sim/system_id/batched_trajectory_store.py`, `apple_pick_sim/system_id/real_to_batched_sysid.py` |
| Status | Living handbook — defer sequencing to `docs/ROADMAP.md` |
| Related handbooks | H4 `docs/handbook-real-replay.md` (convert must emit this contract); H5 `docs/handbook-youngs-cma.md` (grid/CMA scores it); H2 `docs/handbook-variable-impedance.md` (action semantics only) |
| Archive specs | [TCP rotvec + delta scoring](superpowers/specs/2026-08-31-tcp-rotvec-delta-scoring-design.md) — Implemented; [Stiffness level bags](superpowers/specs/2026-08-26-force-anchored-level-bags-design.md) — Implemented (`include_delta`, `categorical_weight`; defaults remain `[s, Δs]`); [One-structure multi-dir holdout](superpowers/specs/2026-08-17-one-structure-multidir-holdout-cmaes-design.md) — Implemented (gates/one-hot; Task 9 science gate failed on torque); [Real/sim CMA feature alignment](superpowers/specs/2026-08-13-real-sim-cma-feature-alignment-design.md) — Implemented; [fixed-scale normalization](superpowers/specs/2026-08-14-sinkhorn-fixed-scale-normalization-design.md) — Implemented; [median-hold features](superpowers/specs/2026-07-14-median-hold-features-design.md) — Implemented; [batched MMD grid](superpowers/specs/2026-07-06-batched-sysid-mmd-grid-design.md) — Historical; [MMD grid diagnostic](superpowers/specs/2026-06-22-mmd-grid-diagnostic-design.md) — Historical; [batched collection](superpowers/specs/2026-07-04-batched-sysid-collection-design.md) — Historical; [dataset dashboard](superpowers/specs/2026-06-22-sysid-dashboard-design.md) — Historical |

This handbook is the canonical contract for `batched_sysid_v1` bags and the
features scored from them. `docs/ROADMAP.md` owns delivery status and next work.

> **Warning — do not tare simulated `ft_wrist`.**
>
> Real compiled bags already isolate plant load as EMA−EMA:
> `ft_wrist` is loaded EMA minus the unloaded same-motion replay EMA.
> The unloaded replay is **without the apple**; apple weight therefore remains
> in the tared signal. Convert that compiled column (do not subtract
> `ft_wrist_raw − ft_wrist_baseline` again). Convert keeps world-rotated
> `ft_wrist` as an unfiltered 30 Hz block-mean and writes a separate
> `ft_wrist_lpf` series (zero-phase Butterworth, default 10 Hz, then the same
> block-mean). Hold-only scoring uses `ft_wrist_lpf` when present;
> `full_trajectory` scoring uses the unfiltered `ft_wrist` (the LPF has no sim
> counterpart and would read as extra damping on ramps). Never convert an
> uncorrected `*_robot.parquet`.
>
> Sim `ft_wrist` is already the plant TCP wrench. Gym copies
> `coupling_forces_cache` (`tcp_coupling_force`): stem-apple harvest plus
> optional explicit apple payload (`m_apple * g`, env-on-robot) and, on welded
> builds, explicit apple inertia (`-m a_com`, `-I α` about TCP). EE gravity,
> tool inertia, and VIC effort do **not** enter that 6-vector on the `vic` /
> `vic_pose` path
> (`vic_use_joint_torques=True`; controller wrenches go to `joint_f`). A
> robot-only replay therefore reports `ft_wrist = 0`. Subtracting a simulated
> baseline is a no-op today and must not be added “for parity.” Do not copy
> the real convert LPF onto sim harvest.
>
> If harvest later becomes a sensor-like external wrench (tool weight and
> inertia included), this warning is void: then mimic the real unloaded
> same-motion tare, once per GT episode. Until then, leave candidate
> `ft_wrist` unsubtracted.

## 1. Three layers

Keep these layers separate; similarly named fields do not imply identical
storage or scoring semantics.

| Layer | Meaning | Important boundary |
| ----- | ------- | ------------------ |
| **Runtime obs** | Gym or scene observation dictionaries produced while simulation runs. | May include debug/rebuild fields such as `woody_part_end_pos`; see `docs/gym-observation-contract.md`. |
| **Bag** | Arrays loaded from a `batched_sysid_v1` episode Parquet plus episode metadata. | Carries replay inputs, including 6D or 19D `action`; trajectory frames do not carry woody ends. |
| **Score vector** | Numeric columns assembled by `mmd_features.build_state_matrix` and its transition builders. | Uses `STATE_VECTOR_FIELDS`; `action`, `apple_pos`, `apple_quat`, joints, raw F/T, and woody ends are not scored. `apple_pos` remains in the bag for bend-chord geometry. TCP orientation enters via frame-0 relative `tcp_rotvec` (from bag `tcp_quat`). |

H2 owns the meaning of a 6D `vic` action versus a 19D `vic_pose_v1` action.
H4 owns real-log conversion. H5 owns candidate selection. This handbook owns
the common bag-to-score boundary.

## 2. `batched_sysid_v1` layout

`batched_trajectory_store.SCHEMA_VERSION` names this layout:

```text
<dataset>/
  manifest.json
  episodes/
    s00_d00.parquet
    s00_d01.parquet
    ...
```

### Manifest

`batched_trajectory_store.write_manifest` writes dataset provenance,
`collection` settings, light `structures[]` summaries, and an `episodes[]`
catalog. An episode entry identifies `structure_idx`, `direction_idx`,
`env_idx`, deterministic `filename`, `episode_id`, pull direction, frame count,
and optional exclusion state.

### Episode metadata

`batched_trajectory_store.EPISODE_METADATA_KEYS` defines the serialized schema
metadata allow-list. Replay-relevant entries include reset TCP/apple poses and
robot joints, fixture and weld fields, `junction_names`, physical parameters,
control rate, action declarations, and convert `ft_filter` provenance:

- `action_dim`: 6 or 19;
- `action_layout`: for example `vic_pose_v1`;
- `action_compatible_with_vic_twist`; and
- `action_semantics`.

`real_to_batched_sysid.export_real_episode_to_batched_dataset` packs a
pose-controlled real log as
`[target_pos(3), target_quat_wxyz(4), Kp(6), Kd(6)]`, sets
`action_dim=19` and `action_layout="vic_pose_v1"`, and does not reinterpret the
logged pose-control wrench as a twist.

### Frame table

`batched_trajectory_store.BATCHED_REQUIRED_FRAME_COLUMNS` requires
`step_idx`, `phase`, `excitation_type`, `excitation_direction`, `action`,
`tcp_velocity`, and `ft_wrist`. Scoring-aligned writers also provide
`hold_number`, `tcp_pos`, `apple_pos`, `stable`, and dynamic
`woody_start__<junction>` columns. Real convert also writes optional
`ft_wrist_lpf` (not required on sim bags). `hold_number` remains loader-compatible
optional data for older bags; missing values fall back to inferred segment
indices or `-1` where the collector needs a sentinel.

Each episode file represents one structure/direction pair, so trajectory rows
do not repeat `episode_id` or `dir_idx`. Higher-level loaders attach the
direction identity from the manifest/file index before score construction.
`BatchedSysIdDataset.load_episode_obs_arrays` accepts only action matrices with
width 6 or 19.

### Woody geometry and the pre-weld exception

Trajectory rows persist starts only. The batched collector's
`_woody_obs_for_junction_names` removes `woody_part_end_pos` when selecting the
CMA pair, and converted real rows never add ends. A reconstruction-only
pre-weld row may carry prefixed woody-end columns at `step_idx=-1`; it is not a
trajectory or scoring row. `BatchedSysIdDataset.load_episode_obs_arrays` tolerates that
column solely so digital-twin initialization can address the pre-weld row.

## 3. `STATE_VECTOR_FIELDS`

`mmd_features.STATE_VECTOR_FIELDS` fixes score-time order. For the production
CMA pair `J=2`, `mmd_features.CMA_WOODY_JUNCTIONS` is
`("primary_spur", "spur_stem")` and the state width is 26:

| Offset | Field | Dimensions | Meaning |
| ------ | ----- | ---------- | ------- |
| 0:6 | `ft_wrist` | 6 | World-frame force then torque, env-on-robot, about TCP. Real GT uses `ft_wrist_lpf` when that column is present (hold-only scoring; `full_trajectory` uses `ft_wrist`); candidate replay always uses live `ft_wrist`. |
| 6:12 | `tcp_velocity` | 6 | Linear then angular TCP velocity |
| 12:15 | `tcp_pos` | 3 | TCP world position |
| 15:18 | `tcp_rotvec` | 3 | Frame-0 relative axis-angle from bag `tcp_quat` xyzw (\(\phi=\log(q_0^{-1}q_t)\), hemisphere-aligned) |
| 18:24 | `woody_part_start_pos` | `3J=6` | Starts flattened in `junction_names` order |
| 24:26 | `woody_bending_angles` | `J=2` | Rest-relative spur then stem chord angles |

In general, \(D_s = 18 + 4J\). `apple_pos` stays in the bag (and in
`REQUIRED_ARRAY_KEYS`) so bend chords can use the Apple tag, but it is not a
scored state column. For the CMA pair the bending chords are:

- `primary_spur`: `start[spur_stem] - start[primary_spur]`;
- `spur_stem`: `apple_pos - start[spur_stem]`.

`mmd_features.build_bending_angles` compares each normalized chord with its
frame-0 direction and forces frame 0 to exactly zero.

`mmd_features.REQUIRED_ARRAY_KEYS` still includes `action`. This validates a
complete replay bag and supplies frame count, but `action` is deliberately
absent from `STATE_VECTOR_FIELDS` and `build_state_matrix` output. `apple_pos`
is required in the bag for the same reason as woody starts (chord geometry)
and is likewise absent from the score vector.

## 4. Feature alignment contract

Real GT and simulated candidates must enter scoring in the same frames and
with the same geometry:

1. **F/T conversion.**
   `real_to_batched_sysid.world_wrench_from_ee_logged` applies
   \(F_W=R_{W,TCP}F_{EE}\) and
   \(\tau_W=R_{W,TCP}\tau_{EE}\). Conversion applies this to `ft_wrist` and
   `raw_ft_wrist`, without another sign flip or lever-arm transport.
   **Current real collections** (e.g. `robot_replay/final_data_correct_torque/s09`)
   already store F/T in the correct world frame at TCP, env-on-robot, with force
   and torque about TCP — the same contract as sim `ft_wrist`. Convert only
   rotates when the source is still EE-frame; do **not** pass
   `--transport-torque-to-tcp` on those datasets (it would mis-align torque).
   World `ft_wrist` is then block-mean downsampled unfiltered. Convert also
   writes `ft_wrist_lpf`: the same world wrench after a 10 Hz `filtfilt`, then
   the same block-mean to `collection.control_hz`. Scoring
   (`mmd_features.scored_ft_wrist` / `build_state_matrix`) uses `ft_wrist_lpf`
   when present, except under `full_trajectory`, which scores the unfiltered
   `ft_wrist` (`cmaes_report.json` records `scoring.real_ft_column`);
   `raw_ft_wrist` remains diagnostic only, unfiltered.
2. **No sim filter and no sim tare.**
   Candidate replay uses its live world-frame plant harvest as `ft_wrist`.
   There is no score-time F/T transform, no simulated EMA/LPF, and no unloaded
   baseline subtraction. See the warning at the top of this handbook.
3. **Woody points.**
   `real_to_batched_sysid.tag_poses_to_cma_woody` maps Branch and Spur tag
   translations to the two `CMA_WOODY_JUNCTIONS` starts and maps the Apple tag
   translation to `apple_pos`. It requires all three tag-pose columns.
4. **Hold identity.**
   `_scalar_hold_number` prefers scalar `hold_index`; it can decode an older
   one-hot-like `hold_number` only as a fallback. Parquet stores one scalar.
   `_one_hot_hold_id` creates categorical columns only during score feature
   construction.
5. **No action score.**
   The full action remains in each bag to drive an equivalent replay. It is
   not evidence about candidate plant fidelity and is not scored.

Other non-scored fields include `apple_pos`, `woody_part_force`, TCP/apple quaternions,
robot joints, camera calibration, raw F/T, and unfiltered real `ft_wrist`
when `ft_wrist_lpf` is present.

## 5. Normalization

`mmd.fit_gt_normalization` computes a mean from GT transition rows only, then
uses fixed physical divisors from
`mmd_features.transition_feature_scale`. Candidate statistics never affect the
fit:

\[
x_\mathrm{norm} = \frac{x-\mu_\mathrm{GT}}{s_\mathrm{phys}}.
\]

For one `J=2` state half,
`mmd_features.STATE_VECTOR_PHYS_SCALE` is:

| State block | Scale per component |
| ----------- | ------------------- |
| F/T force | 1.5 N |
| F/T torque | 1.0 N·m |
| TCP linear velocity | 0.02 m/s |
| TCP angular velocity | 0.02 rad/s |
| TCP position | 0.005 m |
| TCP rotvec | 0.05 rad |
| Woody start XYZ | 0.001 m |
| Bending angle | 0.01 rad |

`transition_feature_scale` repeats this table once per physical block:
two copies when `include_delta=True` (`[s, Δs]`), one copy when
`include_delta=False` (levels). Trailing hold/direction one-hots have mean
zero and scale `1 / categorical_weight` (default `categorical_weight=1`, so
scale 1). Raising `categorical_weight` to 30 makes crossing a hold or
direction one-hot cost `2w² = 1800` under `SINKHORN_P=2`, which is the
stiffness-pass anchoring used with pooled directions. The
`NormalizationStats.std` attribute is a compatibility name: it stores these
fixed divisors, not GT standard deviation. Callers must pass the bag's
junction count so additional physical columns are not mistaken for
categorical extras. Score-time `include_delta` and `categorical_weight` must
match the values used to prepare GT context; a mismatch raises
`ValueError` (`include_delta mismatch` / `categorical_weight mismatch`).

## 6. Transition bags and level bags

`mmd_features.build_transition_features_by_direction` creates hold-only rows.
Default `include_delta=True` emits transitions

\[
v=[s,\Delta s]
\]

and optionally appends source-hold and direction one-hots. With
`include_delta=False` each row is the state level `[s]` plus the same
one-hots (no \(\Delta s\)).

- **Frame-to-frame (`use_median=False` / `hold_reduce="none"`)**: within each
  contiguous full hold, use consecutive retained frames when
  `include_delta=True`. `stable=False` removes a sample but does not split
  the hold, so a transition can bridge dropped frames. With
  `include_delta=False`, every stable hold frame emits one level row,
  including the last frame of each hold (no off-by-one zip).
- **Hold-to-hold median (`use_median=True` / `hold_reduce="median"`)**: compute
  one state median from stable frames in each full hold, then emit
  `[s_i, s_{i+1}-s_i]` for consecutive retained holds when `include_delta=True`,
  or one level row per retained hold when `include_delta=False`.
- **Hold-to-hold mean (`hold_reduce="mean"`)**: same as median but uses the
  arithmetic mean across stable hold frames. This is the default for the
  `example_youngs_modulus_cmaes.py` CMA path (set via `--hold-aggregation mean`)
  as of 2026-08-24. Pass `--hold-aggregation median` to restore median behavior or
  `--use-median` (deprecated alias). Each generation report `raw_scores` entry
  carries `mean_hold_force_err_n`, `mean_hold_torque_err_nm`,
  `mean_hold_woody_start_m`, and `mean_hold_woody_bend_rad` fields computed using
  the same per-hold mean states (diagnostic path; independent of Sinkhorn
  `include_delta`).

**Stiffness opt-in (2026-08-26).** For quasi-static Young's modulus matching,
use all stable hold frames as level bags with anchored categoricals and pooled
directions:

```text
--hold-aggregation none --no-include-delta --categorical-weight 100 --pool-directions
```

Default CMA (2026-08-31) uses `--include-delta` instead for 30 Hz `[s, Δs]` rows.

Do not use hold-mean level rows for that pass: a hold mean mixes settling
transient with plateau and, once categoricals are anchored, Sinkhorn
degenerates to paired hold-mean MSE. `pool_directions` remains the default
and is safe only with a large `categorical_weight`.

There is no latter-half burn-in in these feature builders. Quasi-static
diagnostic windows elsewhere are a different layer.

`combine_transition_features` concatenates episode rows by physical
`dir_idx`. The pooled Sinkhorn path appends a fixed-width direction one-hot,
concatenates all physical directions under internal
`wasserstein.POOLED_DIRECTION_KEY`, and fits one GT normalization on that
pooled bag. Complete scoring also maintains independently normalized
per-direction bags for diagnostics. Missing expected directions disqualify the
candidate instead of silently changing the comparison set.

**One-hot width is collection width, not the loaded-slot count.**
`YoungsModulusScoringConfig.n_directions` (and `_one_hot_dir_id`) stays
`collection.num_directions` (8 on s09, or `max(disk_id)+1`). Do not set it to
`len(selected)`. Train IDs `{2,4,5,6,7}` are illegal if the width is 5
because dir 5 is out of range. `WassersteinScoringContext.expected_directions`
is the keys of bags that were actually loaded, so empty val slots never enter
the pool. Collector layout uses local `0 .. len(selected)-1` and zips onto
disk IDs; that local index is not the one-hot width.

## 7. Scorers

`wasserstein.sinkhorn_distance` is the production scorer used by the
Young's/CMA path. It evaluates GeomLoss
`SamplesLoss("sinkhorn", p=2, blur=1.0)` on normalized bags and has an exact
singleton-bag shortcut. `prepare_gt_wasserstein_scoring_context` prepares the
pooled optimizer context plus physical-direction diagnostics;
`score_candidate_wasserstein_complete` enforces direction completeness and
returns pooled fitness (or a transition-count weighted per-direction aggregate
when pooling is disabled).

**Paired objective (`--objective paired`, default under
`--replay-mode tcp_prescribed`).** When the sim TCP follows the recorded TCP,
replay row *k* and recorded row *k* share the same plant input, so
`paired_residual.score_candidate_paired` scores the plant frame by frame instead
of as unpaired bags. It scores **force (3), torque (3), absolute woody junction
positions (3 per junction) and bend angles**. Each residual is divided by a scale
(force 0.4 N, torque 0.04 N·m, position 5 mm, bend 0.05 rad) and passed through a
Huber loss (knee `PAIRED_HUBER_DELTA` = 5 scale units). The torque scale is about
13 % of the ~0.3 N·m real torque, matching the force scale against ~3 N. The terms
are weighted by `--force-weight` (default 2), `--torque-weight` (default 0.1),
`--position-weight` (default 1) and `--bend-weight` (default 1). At these defaults
the last s02 lift12 best candidate splits about 48/38/13/1 % before the torque
down-weight. Torque is kept low because its error mostly reflects the grasp lever
arm, not plant stiffness. Absolute positions include constant build-geometry
offsets (about 6 mm at the spur junction and 21 mm at the stem junction on s02),
which CMA will also pull on. The prescribed TCP channels are not scored.
The frames scored are hold frames, plus move_out under `full_trajectory`, and only
those stable on both sides. The fitness is the frame-weighted mean over directions,
and it fills the same `aggregate_sinkhorn` slot, so ranking, penalties and the
holdout baseline-vs-fitted comparison are unchanged. A direction with no scorable
frame disqualifies the candidate. `paired_force_rmse_n`, `paired_torque_rmse_nm`, `paired_position_rmse_m` and
`paired_bend_rmse_rad` are reported per candidate, per generation (`best_eligible_paired_*`) and in the
holdout metric blocks. There is no sim F/T filter and no force-bias term: real
`ft_wrist` is tared (EMA−EMA against an apple-free replay), so a constant force
residual is plant error. `paired` under `closed_loop` is rejected.

`mmd.biased_mmd2` remains available for offline diagnostics. Its helper path in
`apple_pick_gym/batched_envs/batched_sysid_mmd_grid.py` is stale and is not the
production optimization contract. Do not infer current scoring behavior from
the historical MMD grid specs.

## 8. Holdout magnitude and trend gates

H5's opt-in holdout writes Cartesian F/T MAE and signed pose/force gates on
**hold frames only**, world `ft_wrist` via `scored_ft_wrist` (real
`ft_wrist_lpf` when present; live candidate `ft_wrist`). **No sim tare** and
no extra LPF on sim harvest — same warning as the top of this handbook.
Pull axis \(\hat p\) is the logged unit `pull_direction` (else first-hold
`excitation_direction`). Constants live in
`apple_pick_sim/system_id/holdout_gates.py`:

| Constant | Value |
| -------- | ----- |
| `MAGNITUDE_RATIO_MIN` / `MAX` | \(1/3\), \(3\) |
| `TREND_PEARSON_MIN` | \(0.5\) |
| `FORCE_FLOOR_N` | \(0.2\,\mathrm{N}\) |
| `TORQUE_FLOOR_NM` | \(0.05\,\mathrm{N\cdot m}\) |
| `FLOOR_SLACK_FACTOR` / `FORCE_SLACK_N` | \(3\), \(0.4\) (N or N·m) |

**Signed series (not unsigned norms):**

- Force: \(F_\parallel = F \cdot \hat p\) (N). Torque uses magnitude
  \(\lvert\tau\rvert\) only (no parallel axis in this slice).
- Pose: TCP displacement along pull,
  \(s = (x - x_{\mathrm{hold0}}) \cdot \hat p\) (m). \(x_{\mathrm{hold0}}\) is
  TCP at the **first hold frame** of that direction. After convert with the
  default rest-hold inject, that frame is converted episode frame 0 (source
  grasp rest). Without inject, episode frame 0 is still pull-in and
  \(x_{\mathrm{hold0}}\) is the first true amplitude hold.

**Magnitude.** Hold-frame mean \(\lvert F_\parallel\rvert\) and mean
\(\lvert\tau\rvert\): \(\mu_{\mathrm{fit}} / \mu_{\mathrm{real}} \in [1/3, 3]\).
If \(\mu_{\mathrm{real}}\) is below the floor, pass iff
\(\mu_{\mathrm{fit}} < 3\mu_{\mathrm{real}} + 0.4\) in the same units instead
of a raw ratio. `force_magnitude_ok` is true only if **both** force and
torque pass. TCP pose magnitude uses the same helper with **ratio only**
(\(\mu_{\mathrm{fit}} / \mu_{\mathrm{real}} \in [1/3, 3]\), `floor=0`,
`slack=0`). Do **not** reuse Newton force floor/slack (`FORCE_FLOOR_N=0.2`)
on meter displacements.

**Trend.** Per-hold mean of the signed series is a length-`n_holds` vector
(skip empty holds; need ≥3 holds). Pearson
\(r(\mathrm{real}, \mathrm{fitted}) \ge 0.5\). If either series has variance
≈ 0 (or \(r\) is not finite), trend passes **iff** the matching magnitude
gate already passed. Opposite-sign \(F_\parallel\) fails trend even when
magnitude passes.

**Cartesian MAE is diagnostic.** Hold-frame mean \(\lvert\Delta F\rvert\) (N)
and \(\lvert\Delta\tau\rvert\) (N·m) are stored on
`train_fitted` / `val_baseline` / `val_fitted` in `holdout_report.json`. They
are not CLI exit gates. Apple `pos` along \(\hat p\) is reported the same way
and **does not fail** the run if TCP already passes.

CLI exit-code mapping of these booleans is H5. Task 9 GPU run (2026-08-17,
shipped 15×10): Sinkhorn and TCP gates passed; science gate **failed** on
val torque magnitude. This handbook does not claim a passing run.

## 9. Replay alignment notes

Sim-collected datasets can include a settled pre-weld reconstruction row with
`step_idx=-1`, `phase=-1`. `batched_sysid_mmd_grid.strip_pre_weld_rows` removes
it before building recorded action tensors, loading score episodes, or
comparing replay frames. After stripping, recorded row \(i\) is the post-step
observation for replay action \(i\). Metric helpers fail fast if a leading
pre-weld row is still present.

A **sim-collected** structure has one weld/grasp point shared by all
directions and all candidates. Reusing direction 0's representative weld
metadata on that path is intentional, not a GT-parameter shortcut. **Real**
1×N replay uses per-direction weld/gripper/joints (H4). Build parameters and
initial dynamic state are independent choices: `--infer-params` selects
observation-derived build parameters, while `--use-snapshot` is a separate
privileged-state option.

Grid CLI defaults: `--use-median`, `--hold-id-onehot`, and `--pool-directions`
on (full hold windows). Console `--score-mse` with `--use-median` uses
`trajectory_paired_hold_median_mse`. Wasserstein with `--use-median` uses
hold→hold median bags. Deprecated `--mse-hold-aggregation` still maps onto
`--use-median`; `--mse-hold-latter-half` is a no-op. By default the grid skips
manifest episodes with `excluded: true`; pass `--include-excluded` only for
debug. Replay reads `manifest.collection.control_hz` (fallback
`CONTROL_HZ = 30.0`).

## 10. Legacy single-env Parquet

The older layout under `apple_pick_sim/system_id/trajectory_store.py` is:

```text
<output_dir>/
  metadata.parquet
  frames/<episode_id>.parquet
  initial_states/<episode_id>.npz   # optional privileged snapshot
```

It repeats `episode_id`/`dir_idx`, stores 6D twist actions, and may store both
woody starts and ends. Those properties must not be copied into
`batched_sysid_v1` scoring bags. Observation-first replay is the default;
`--use-snapshot` is sim-to-sim debug only. Use `ApplePickReplay-v0` /
`example_gym_replay.py` for this path.

## 11. Code map and tests

| Owner | Contract |
| ----- | -------- |
| `mmd_features.STATE_VECTOR_FIELDS`, `STATE_VECTOR_PHYS_SCALE`, `REQUIRED_ARRAY_KEYS`, `CMA_WOODY_JUNCTIONS`, `scored_ft_wrist` | State order, scale, bag validation, CMA geometry, real LPF wrench |
| `mmd_features.build_state_matrix`, `build_transition_features_by_direction`, `combine_transition_features` | State and transition rows |
| `mmd.fit_gt_normalization`, `apply_normalization` | GT mean plus fixed physical scale |
| `wasserstein.prepare_gt_wasserstein_scoring_context`, `score_candidate_wasserstein_complete`, `sinkhorn_distance` | Production Sinkhorn context and score |
| `paired_residual.score_candidate_paired`, `paired_residual_from_states`, `paired_frame_mask` | Paired per-frame force, torque, position and bend fitness for `tcp_prescribed` |
| `holdout_gates.magnitude_ratio_ok`, `trend_pearson_ok`, `signed_parallel_series`, `tcp_displacement_along_pull` | Holdout magnitude/trend reductions; \(x_{\mathrm{hold0}}\) = first hold frame (rest hold after default convert inject) |
| `apple_pick_gym/batched_envs/holdout_evaluation.py` — `cartesian_ft_mae`, `direction_verification` | Diagnostic Cartesian MAE; torque folded into `force_magnitude_ok` |
| `batched_trajectory_store.BatchedEpisodeWriter`, `BatchedSysIdDataset` | Batched Parquet write/load contract |
| `real_to_batched_sysid.export_real_episode_to_batched_dataset` | Real F/T, hold, woody, and `vic_pose_v1` conversion |

Key tests:

- `apple_pick_sim/tests/test_mmd_features.py` — exact state order and width
  (no scored `apple_pos`), CMA chords, no required woody end, 19D action
  support, stable masks, median-hold rows, one-hot placement, and level bags
  (`include_delta=False`).
- `apple_pick_sim/tests/test_mmd.py` — GT-only mean, fixed divisors,
  non-centered one-hots, `include_delta` / `categorical_weight` scale,
  variable junction counts, and diagnostic MMD.
- `apple_pick_sim/tests/test_wasserstein.py` — per-direction and pooled
  contexts, completeness, singleton bags, direction one-hots, and
  `include_delta` / `categorical_weight` contract mismatches.
- `apple_pick_sim/tests/test_paired_residual.py` — force, torque, position and
  bend terms (TCP never scored), weights, Huber knee, both-side stable mask, missing direction, frame-count
  mismatch.
- `apple_pick_sim/tests/test_holdout_gates.py` — seed-17 split, factor-of-3
  magnitude, Pearson ≥ 0.5, zero-variance deferral, signed \(F_\parallel\),
  first-hold \(x_{\mathrm{hold0}}\).
- `apple_pick_gym/tests/test_holdout_evaluation.py` — hold-only MAE, torque
  inside `force_magnitude_ok`, flipped-force trend fail, apple diagnostic.
- `apple_pick_gym/tests/test_batched_sysid_cmaes.py` — subset evaluate keeps
  one-hot `n_directions` at collection width; `expected_directions` is the
  loaded set.
- `apple_pick_sim/tests/test_real_to_batched_sysid.py` — F/T rotation,
  EMA−EMA no re-tare, unfiltered `ft_wrist` plus 10 Hz `ft_wrist_lpf` + 30 Hz
  block-mean, last-sample phase, two-start tag mapping, scalar holds, no
  trajectory ends, and 19D pose action packing.
- `apple_pick_sim/tests/test_batched_trajectory_store.py` and
  `apple_pick_gym/tests/test_batched_sysid_collect.py` — storage and collector
  round trips.

### How to verify

From the repository root:

```bash
uv run --env-file pytest.env python -m pytest \
  apple_pick_sim/tests/test_mmd_features.py apple_pick_sim/tests/test_mmd.py \
  apple_pick_sim/tests/test_holdout_gates.py \
  apple_pick_gym/tests/test_holdout_evaluation.py -q -p no:launch_testing
```
