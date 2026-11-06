#!/usr/bin/env python3
"""Re-solve a taut-TCP batched dataset's apple radius against the built spur tip.

Copies ``--dataset`` to ``--dataset-out`` with the tree apple radius closed against the
spur tip the build makes (catalog length along the built spur direction), keeping the
apple mass. Use for datasets converted before the converter closed against the built
tip; see ``retaut_converted_dataset``.

    uv run python robot_replay/retaut_batched_dataset.py \\
      --dataset tmp/real_batched_taut_lift12_s02 --dataset-out tmp/real_batched_taut_cattip_s02
"""

from __future__ import annotations

import argparse
import json

from apple_pick_sim.system_id.real_to_batched_sysid import retaut_converted_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, help="Source taut-TCP batched dataset.")
    p.add_argument("--dataset-out", required=True, help="Output dataset directory.")
    p.add_argument("--standoff-m", type=float, default=None, help="Override standoff c.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--from-apple-from-tcp",
        action="store_true",
        help="Source is an --apple-from-tcp conversion; builds then need --anchor-taut-junction.",
    )
    p.add_argument(
        "--roll-spur-to-logged",
        action="store_true",
        help="Re-clock spur and stem about the primary to the logged marker chord first.",
    )
    p.add_argument(
        "--apple-from-logged",
        action="store_true",
        help="Place each apple at its logged marker and close the radius per episode.",
    )
    args = p.parse_args()
    report = retaut_converted_dataset(
        args.dataset, args.dataset_out, standoff_m=args.standoff_m, overwrite=args.overwrite,
        from_apple_from_tcp=args.from_apple_from_tcp,
        roll_spur_to_logged=args.roll_spur_to_logged,
        apple_from_logged=args.apple_from_logged,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
