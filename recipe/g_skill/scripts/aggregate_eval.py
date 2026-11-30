#!/usr/bin/env python3
"""Validate paired evaluation episode files and compute mean +/- std metrics."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


ALFWORLD_COLUMNS = {
    "Pick": "pick_and_place_simple",
    "Clean": "pick_clean_then_place_in_recep",
    "Cool": "pick_cool_then_place_in_recep",
    "Look": "look_at_obj_in_light",
    "Heat": "pick_heat_then_place_in_recep",
    "Pick2": "pick_two_obj_and_place",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sample_std(values: list[float]) -> float:
    return float(stdev(values)) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=("alfworld", "webshop"), required=True)
    parser.add_argument("--inputs", nargs="+", required=True, help="Episode JSONL files or glob patterns")
    parser.add_argument("--manifest", type=Path, help="Optional fixed task manifest JSON")
    parser.add_argument("--output", type=Path, help="Optional path to write summary JSON")
    args = parser.parse_args()

    paths = sorted({Path(path) for pattern in args.inputs for path in glob.glob(pattern)})
    if not paths:
        raise SystemExit("No episode files matched --inputs")

    expected_set: set[str] | None = None
    expected_count: int | None = None
    task_type_counts: dict[str, int] | None = None
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        expected = [item["instance_id"] for item in manifest["instances"]]
        expected_set = set(expected)
        if len(expected_set) != len(expected):
            raise SystemExit("Manifest contains duplicate instance IDs")
        expected_count = len(expected)
        task_type_counts = dict(Counter(item["task_type"] for item in manifest["instances"]))

    per_seed = []
    seen_seeds = set()
    for path in paths:
        records = load_jsonl(path)
        actual = [record["instance_id"] for record in records]
        actual_set = set(actual)
        if len(actual_set) != len(actual):
            raise SystemExit(f"{path}: duplicate instance IDs found")

        if expected_set is None:
            expected_set = actual_set
            expected_count = len(actual)
            task_type_counts = dict(Counter(r["task_type"] for r in records))
        elif len(records) != expected_count or actual_set != expected_set:
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            raise SystemExit(
                f"{path}: task mismatch; rows={len(records)}, missing={missing[:3]}, extra={extra[:3]}"
            )

        seed_values = {int(record["sampling_seed"]) for record in records}
        if len(seed_values) != 1:
            raise SystemExit(f"{path}: expected one sampling seed, found {seed_values}")
        sampling_seed = seed_values.pop()
        if sampling_seed in seen_seeds:
            raise SystemExit(f"Duplicate sampling seed {sampling_seed}")
        seen_seeds.add(sampling_seed)

        if args.environment == "alfworld":
            row = {
                name: 100.0
                * float(mean([r["success"] for r in records if r["task_type"] == task_type]))
                for name, task_type in ALFWORLD_COLUMNS.items()
            }
            row["All"] = 100.0 * float(mean([r["success"] for r in records]))
        else:
            row = {
                "Score": 100.0 * float(mean([r["score"] for r in records])),
                "Success": 100.0 * float(mean([r["success"] for r in records])),
            }
        row["sampling_seed"] = sampling_seed
        per_seed.append(row)

    metric_names = (
        list(ALFWORLD_COLUMNS) + ["All"]
        if args.environment == "alfworld"
        else ["Score", "Success"]
    )
    summary = {
        "environment": args.environment,
        "num_evaluation_seeds": len(per_seed),
        "instance_count": expected_count,
        "task_type_counts": task_type_counts,
        "per_seed": sorted(per_seed, key=lambda row: row["sampling_seed"]),
        "aggregate": {
            name: {
                "mean": float(mean([row[name] for row in per_seed])),
                "std": sample_std([row[name] for row in per_seed]),
            }
            for name in metric_names
        },
    }
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
