"""Aggregate per-seed evaluation JSONs (from evaluate_checkpoint.py) into mean ± std."""
import argparse
import json
import statistics
from pathlib import Path

NUMERIC_KEYS = [
    "base_accuracy", "der", "uder", "word_accuracy",
    "one_minus_ned", "modifier_accuracy", "tone_accuracy",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="per-seed metrics JSON files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    seeds = [r["seed"] for r in records]

    agg = {"experiment": records[0]["experiment"], "seeds": seeds, "n": len(records), "metrics": {}}
    for key in NUMERIC_KEYS:
        values = [r["metrics"][key] for r in records]
        agg["metrics"][key] = {
            "values": values,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print(f"Written to {args.out}")

if __name__ == "__main__":
    main()
