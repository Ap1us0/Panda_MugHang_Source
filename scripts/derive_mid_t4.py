"""Rebuild Step B's medium-range T4 rows from an existing five-category bank."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from clab.robots.panda.control import OPEN_POSITION
from clab.tasks.mug_hang.reset_data import validate_bank
from clab.tasks.mug_hang.settings import RESET_TYPES
from clab.tasks.mug_hang.variants import DEFAULT_ROBOT
from clab.tasks.pregrasp import MugHangPregrasp, append_pregrasp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if DEFAULT_ROBOT.name != "panda" or len(RESET_TYPES) != 5 or OPEN_POSITION != 0.032:
        raise ValueError("Select the Panda five-category profile with 0.032 m opening")
    if args.output.exists():
        raise FileExistsError(args.output)
    bank = torch.load(args.source, map_location="cpu", weights_only=True)
    validate_bank(bank)
    original = dict(bank["states"])
    bank["states"].pop(RESET_TYPES[4])
    bank["contract"]["categories"] = list(RESET_TYPES[:4])
    bank["provenance"].pop("pregrasp", None)
    cfg = replace(
        MugHangPregrasp().default_config(), move_seconds=2.5, rise_range=(0.04, 0.12), lateral=0.04
    )
    result = append_pregrasp(
        bank,
        "mug_hang",
        seed=args.seed,
        num_envs=args.num_envs,
        device=args.device,
        cuda_graph_mode="plain",
        config=cfg,
    )
    result["provenance"]["pregrasp"]["source_bank"] = str(args.source.resolve())
    validate_bank(result)
    for category in RESET_TYPES[:4]:
        if any(
            not torch.equal(value, result["states"][category][key])
            for key, value in original[category].items()
        ):
            raise RuntimeError(f"Unexpected changes in {category}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    print(f"Saved {args.output} with derivation {result['provenance']['pregrasp']}")


if __name__ == "__main__":
    main()
