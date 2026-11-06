# Taut-at-grasp geometry from the logged TCP (`--taut-tcp`)

| Field | Value |
| ----- | ----- |
| **Date** | 2026-10-12 |
| **Status** | Implemented; s02 seed-56 gate pending |
| **Related** | `--apple-from-tcp` (median radius, 12.3 mm standoff); post-grasp pretension (2026-09-05) |

## Problem

The prescribed-TCP sweep (2026-10-09) was stopped for geometry bias. The plant was
built from the lengthened (metrology) T junction, about 16 mm above the during-run one, and
the apple radius was closed against the camera apple marker. That marker sits 16–45 mm
off the TCP-derived apple on s02–s04. Each tree has one plant, but every direction is
grasped at a different chain configuration (apple positions spread 4–37 mm while
segment lengths stay within about 1–3 mm), so a single settled hang cannot match all grasps.

## Decisions

- **Trusted:** the catalog rod lengths and radii, the manual catalog spur and stem angles (the stress-free
  rest shape), the during-run markers for T and the spur direction, and the logged robot TCP.
  The apple marker is not used.
- **Apple CoM at grasp:** `tcp + z_tool·(r + 2 mm)`.
- **Per tree, one radius:** for each direction, the spur tip = during-run T +
  catalog spur length along the T→spur-end marker direction, and the stem span =
  `stem_L + r_spur`. Solve `‖tcp + z(r+c) − tip‖ = span + r`. The tree radius is the
  **minimum** over directions, the largest radius that leaves no direction slack, so the
  other directions start stretched. The logged mass is kept and density is back-solved.
- **Base:** the mean during-run T junction, with no sag lift. The untuned primary is allowed
  to sag in the sim, which relieves stretch.
- **Build sequence:** build at rest, then free gravity settle, then weld seed, then **translate**
  the apple to the grasped CoM, keeping its settled rotation (the real apple is assumed only
  translated), then place the proxy at the logged TCP. The weld offset per world becomes
  `X_apple⁻¹ X_tcp`. After that, a plant-only welded settle (proxy prescribed) turns the gap into
  frame-0 preload. The junction anchor shift is not used.

## Code map

- `real_to_batched_sysid.export_real_tree_folder_to_batched_dataset(taut_tcp=True)`
  (CLI `--taut-tcp`): `_tcp_derived_apple_poses(radius_reduce="min",
  catalog_spur_tip=True)`, `TAUT_TCP_APPLE_STANDOFF_M`, and `prefer_lengthened_base=False`.
  Episode meta gets `grasp_transport="translate_only"` and the manifest gets
  `geometry_mode="taut_tcp"`.
- `batched_digital_twin_init.translate_apple_to_logged_grasp`. It rewrites, per world, the weld
  `joint_X_p`, the proxy rest, `scene.per_world_proxy_offsets`, and the harvest arrays. The VBD
  fixed joint's linear target is the `X_p` translation; its angular target is the rest relative
  rotation, set by `sync_weld_proxy_rest_from_apple_rest`.
- `real_batched_replay_build.make_real_replay_build_env_fn`. For translate-only metas it skips the
  anchor and the SE(3) teleport. It prints the per-env transport gap and the post-settle
  T junction minus the logged T.

## s02 numbers (convert)

r = 33.3 mm (per direction 33.3–36.1), ρ = 1423 kg/m³, standoff 2 mm.

## Gate

s02 seed 56 with the stopped run's flags (`--replay-mode tcp_prescribed --full-trajectory
--hold-aggregation none`, train 1,2,4,5,6,7, val 0,3). Compare against
`cma_s02_val03_seed56` on frame-0 force and torque, the holdout gate (direction 0 force
magnitude), and `match_metrics.json`.

## Update 2026-10-15: per-candidate T anchor replaces the fixed lift

`base_lift_m` (12 mm on s02) was a single sag guess, but sag depends on each
candidate's stiffness. The s02 lift12 best candidate sagged only about 5 mm, so its
T junction settled 6–8 mm above the logged one, and the lift traded off against
primary stiffness. `--anchor-taut-junction` (`make_real_replay_build_env_fn(...,
anchor_taut_junction=True)`) runs `anchor_settled_junction_to_rest` in the
translate-only branch, after the free settle and before
`translate_apple_to_logged_grasp`. It rigidly shifts each candidate's settled plant
so its T sits on that episode's `rest_junction_pos`, the per-direction T the radius
solve assumes. Each shift (the candidate's effective lift) is printed as
`taut-tcp T anchor shift mm`. With the anchor on, the dataset's baked-in lift has no
effect. The flag is off by default.

A separate issue remains: the catalog spur rest direction is straight down, while the
real s02 spur leans about 13° toward +x/+y. This leaves the spur tip about 19 mm off
laterally, and the anchor does not address it.

## Update 2026-10-15: close the taut radius against the built spur tip

The radius solve put the spur tip at the catalog spur length along the during-run
T → spur-end **marker** direction. The build, however, hangs the spur along the
**manual catalog angles**, which for s02 point straight down, while the marker chord
leans about 13° toward +x/+y. On s02:

- The apple was taut against the marker tip but 2–5 mm short of the built one, so
  every direction started slack.
- The grasp transport moved the apple 4.5 mm up.
- The T junction rose about 4.3 mm in the post-grasp settle, and the sim grasp Fz
  read about 2.3 N off the real one (real is +0.1 to +0.3 N: the stem carries the apple).

The fix is `real_pre_grasp_params.build_spur_tip`, which returns the build's tip: the
same `_resolve_rod_directions` as the build, then the catalog spur length.
`_tcp_derived_apple_poses(catalog_spur_tip=True, fixture_path=...)` now closes against
that tip, and the report records `spur_tip_direction_source`. For datasets whose raw
parquets are gone, `retaut_converted_dataset` and `robot_replay/retaut_batched_dataset.py`
re-solve from episode metadata, using `rest_junction_pos` and the built spur direction.

s02 result:

- The radius drops from 33.3 mm to 28.6 mm, with direction 0 binding.
- Density rises to 2247 kg/m³. The logged 220 g mass is kept: the weight must be
  right, and density is a closure quantity.
- In a probe build with the T anchor on, the transport becomes sideways only, the T
  stays within 0.3 mm of the logged one, and the grasp Fz drops from about +2.5 N to
  between −0.04 and +1.1 N.
- A 3–4 mm sideways swing of the spur tip toward the apple remains.

## Update 2026-10-23: taut lift closure (`--anchor-taut-lift-closure`)

After the T anchor and the post-grasp settle, `close_taut_lift` lifts each plant (not the
welded apple or gripper proxy) so that the static wrist Fz hits a target:

- `weight`: the starting Fz plus `m_apple * g`.
- `force`: the episode's real `static_ft_wrist_z`, with one lift per candidate (the
  median over its directions), clamped to [0, 25] mm.
- `force_direction`: `force` with one lift per direction, clamped to ±25 mm.

The steps, and what each one fixes:

- **Probe.** A 3 mm probe measures the slope. A slope under 100 N/m is unusable, since
  read noise is about 0.2 N over the probe. In `force_direction` such a world takes its
  candidate's median lift; worlds share a candidate when their support kp, roll kp and
  ζ match. Before this, it kept lift 0. On s03 seed 56 held-out, that left d0 at
  −2.3 N against a real +1.9 N.
- **Secant refinement.** Up to two secant refinements, one settle each, follow the
  first move, because Fz(lift) stiffens as the plant goes taut. On the s03 baseline, the
  force gained over the first 3 mm is 5 N, over 6 mm 13 N and over 10 mm 25 N, so
  extrapolating the probe slope missed by up to 1.4 N. With refinement, the misses on
  the s03 old fit and the baseline are 0.2–0.5 N.
- **Logging.** The report carries `target_fz_n`, `residual_n` and `fallback`. Worker
  processes relay their `taut lift closure` and `taut-tcp` lines into the run log.

Very soft candidates are still unreachable within 25 mm. On s03, support kp near its
10^2 bound sagged 271 mm before the anchor and never settled, and the Fz misses were
1–6 N. Those misses now show up as large residuals instead of a silent zero lift.
