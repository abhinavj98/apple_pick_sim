"""Baseline fixture: every sys-ID material knob uniform over the whole CMA search box, f1 geometry.

Takes the ellipsoid fixture (its ``sim_build.material_ellipsoid`` block holds the CMA search bounds) and replaces the
nine material knobs with independent draws over exactly those bounds: spur / stem flexural and axial modulus and
support kp / roll_kp log-uniform, the three zetas linear. Geometry, placement and everything else stay as in the f1
fixture, so the ellipsoid DR region is a subset of this one by construction.

    uv run python apple_pick_gym/batched_examples/make_rl_harvest_box_fixture.py \\
        --ellipsoid-fixture apple_pick_sim/fixtures/fruiting_system_ranges_rl_harvest_true_f1_ellipsoid.json \\
        --out apple_pick_sim/fixtures/fruiting_system_ranges_rl_harvest_true_f1_box.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from apple_pick_sim.fruiting_system.params import MATERIAL_ELLIPSOID_KNOBS


def build_box_fixture(ellipsoid_fixture: dict) -> dict:
    """The box-uniform fixture for ``ellipsoid_fixture``'s search bounds (the input is not modified)."""
    me = ellipsoid_fixture["sim_build"]["material_ellipsoid"]
    if tuple(me["knobs"]) != MATERIAL_ELLIPSOID_KNOBS:
        raise ValueError(f"unexpected knob order {me['knobs']!r}")
    box = {}
    for name, scale, lo, hi in zip(me["knobs"], me["scale"], me["lower"], me["upper"]):
        box[name] = (10.0**lo, 10.0**hi, True) if scale == "log" else (lo, hi, False)
    out = copy.deepcopy(ellipsoid_fixture)
    del out["sim_build"]["material_ellipsoid"]

    def rng(name: str) -> dict:
        lo, hi, log = box[name]
        return {"min": float(lo), "max": float(hi), **({"scale": "log"} if log else {})}

    for seg, ef, ea, z in (
        ("spur", "spur_e_flex", "spur_e_axial", "spur_zeta"),
        ("stem", "stem_e_flex", "stem_e_axial", "stem_zeta"),
    ):
        out[seg]["flexural_modulus_pa"] = rng(ef)
        out[seg]["youngs_modulus_pa"] = rng(ea)
        out[seg]["damping_ratio"] = {k: v for k, v in rng(z).items() if k != "scale"}
    # support_joint_dr samples kp / roll_kp log-uniform and zeta linear whatever the keys say; no "scale" keys there
    out["sim_build"]["support_dr"] = {
        "kp": {k: v for k, v in rng("kp").items() if k != "scale"},
        "roll_kp": {k: v for k, v in rng("roll_kp").items() if k != "scale"},
        "zeta": {k: v for k, v in rng("joint_zeta").items() if k != "scale"},
    }
    out["_comment"] = (
        f"{ellipsoid_fixture.get('_comment', '')} [box baseline] material_ellipsoid removed; the nine sys-ID material "
        "knobs are independent uniform draws over the whole CMA search box (moduli, kp, roll_kp log-uniform; zetas "
        "linear), geometry as in the f1 fixture. The ellipsoid DR region is a subset of this one."
    ).strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ellipsoid-fixture", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = build_box_fixture(json.loads(Path(a.ellipsoid_fixture).read_text()))
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
