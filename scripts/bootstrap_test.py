#!/usr/bin/env python3
"""Run the frozen image-level paired bootstrap for the four primary comparisons.

Written 13 Dec 2026.

Reads:
- ``data/interim/crops/manifest.csv`` (geometry & IDs only, mapped 1-to-1 to LMDB indices)
- ``data/lmdb/<split>`` (reference labels only; never printed or written)
- ``data/lmdb/train`` (train labels only, to derive E7 held-out combinations < 100)
- ``results/predictions/<experiment>_seed<seed>_<split>.csv`` and matching metric JSONs

Writes a GT-free JSON summary to ``results/metrics/primary_comparisons_bootstrap_<split>.json``
with 95% image-level paired bootstrap CIs and explicit pass/fail verdicts against the frozen
thresholds in ``docs/C-freeze-proposal.md``.

Example:
    uv run python scripts/bootstrap_test.py --split test --frozen-test-run
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import lmdb

# Allow running this file directly, without installing the package (see pyproject: package = false)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.crop_manifest import CropRecord, lmdb_index_map, read_manifest  # noqa: E402
from dfstr.data.datasets import find_lmdb, kept_labels, stored_samples  # noqa: E402
from dfstr.data.holdout import combination_counts, has_combination, select_holdout  # noqa: E402
from dfstr.data.splits import read_manifest as read_split_images  # noqa: E402
from dfstr.evaluation.bootstrap import (  # noqa: E402
    MAX_WACC_DROP,
    MIN_DER_DROP,
    evaluate_primary_verdict,
    paired_image_bootstrap,
)
from dfstr.evaluation.metrics import evaluate  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.analysis import read_predictions  # noqa: E402
from dfstr.experiments.config import ordered_charset  # noqa: E402
from dfstr.experiments.decode_only import reproduces  # noqa: E402
from dfstr.experiments.scoring import metrics_path, predictions_path, write_json  # noqa: E402

SEEDS = (42, 43, 44)
MAX_LABEL_LENGTH = 25
HOLDOUT_BELOW = 100

#: The four frozen primary comparisons from docs/C-freeze-proposal.md Section 3.
PRIMARY_COMPARISONS: tuple[dict[str, str], ...] = (
    {
        "id": "C1_RQ1_E2_vs_E0_pretrained",
        "rq": "RQ1",
        "baseline": "E0_pretrained",
        "model": "E2",
        "kind": "der",
    },
    {
        "id": "C2_RQ1_E2_vs_E0b_pretrained",
        "rq": "RQ1",
        "baseline": "E0b_pretrained",
        "model": "E2",
        "kind": "der",
    },
    {
        "id": "C3_RQ2_E3_vs_E1_pretrained",
        "rq": "RQ2",
        "baseline": "E1_pretrained",
        "model": "E3",
        "kind": "der",
    },
    {
        "id": "C4_RQ5_E7_E2_vs_E7_E0_pretrained",
        "rq": "RQ5",
        "baseline": "E7_E0_pretrained",
        "model": "E7_E2",
        "kind": "holdout_word_accuracy",
    },
)


def _verify_png_dimensions(lmdb_dir: str | Path, index_to_record: dict[int, CropRecord]) -> None:
    # Input: LMDB folder and 1-based lmdb_index -> CropRecord map
    # Output: nothing; raises ValueError if any crop's PNG IHDR (width, height) disagrees with the
    #         manifest row
    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            for idx, rec in index_to_record.items():
                png = txn.get(f"image-{idx:09d}".encode())
                if png is None or len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"{lmdb_dir}: invalid or missing PNG at index {idx}")
                width, height = struct.unpack(">II", png[16:24])
                if (width, height) != (rec.width, rec.height):
                    raise ValueError(
                        f"{lmdb_dir} index {idx} ({rec.crop_id}): PNG size {(width, height)} != "
                        f"manifest size {(rec.width, rec.height)}"
                    )
    finally:
        env.close()


def _load_verified_predictions(
    results_dir: Path,
    experiment: str,
    seeds: tuple[int, ...],
    split: str,
    indices: list[int],
    references: list[str],
) -> dict[int, list[str]]:
    # Input: results directory, experiment name, seeds, split, and aligned LMDB indices & references
    # Output: seed -> predictions aligned to `indices`
    # How: read each seed's prediction CSV, check index alignment, and verify its recomputed
    #      metrics match the stored results/metrics/<experiment>_seed<seed>_<split>.json
    by_seed: dict[int, list[str]] = {}
    for seed in seeds:
        pred_file = predictions_path(results_dir, experiment, seed, split)
        metric_file = metrics_path(results_dir, experiment, f"seed{seed}", split)
        if not pred_file.is_file():
            raise FileNotFoundError(f"missing prediction file: {pred_file}")
        if not metric_file.is_file():
            raise FileNotFoundError(f"missing metric file: {metric_file}")
        pred_map = read_predictions(pred_file)
        if list(pred_map.keys()) != indices:
            raise ValueError(
                f"{pred_file}: LMDB indices do not match {split} dataset ({len(pred_map)} vs "
                f"{len(indices)})"
            )
        preds = [pred_map[idx] for idx in indices]
        stored = json.loads(metric_file.read_text(encoding="utf-8"))["metrics"]
        recomputed = evaluate(preds, references)
        if not reproduces(recomputed, stored):
            raise ValueError(
                f"{pred_file}: recomputed metrics do not match {metric_file}; aborting bootstrap"
            )
        by_seed[seed] = preds
    return by_seed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument(
        "--frozen-test-run",
        action="store_true",
        help="required to read the test split (docs/C-freeze-proposal.md)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=cli.REPO / "results",
        help="folder containing metrics/ and predictions/ (default: results/)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=cli.REPO / "data" / "interim" / "crops" / "manifest.csv",
        help="crop manifest CSV (default: data/interim/crops/manifest.csv)",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=cli.REPO / "data" / "splits",
        help="split image manifests directory (default: data/splits)",
    )
    parser.add_argument(
        "--lmdb",
        type=Path,
        default=None,
        help="LMDB directory for the split (default: data/lmdb/<split>)",
    )
    parser.add_argument(
        "--lmdb-train",
        type=Path,
        default=cli.DEFAULT_LMDB / "train",
        help="train LMDB directory for E7 held-out combinations (default: data/lmdb/train)",
    )
    parser.add_argument(
        "--charset",
        type=Path,
        default=cli.DEFAULT_CHARSET,
        help="baseline charset file (default: configs/charset/baseline.txt)",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=10_000,
        help="number of image-level bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for bootstrap resampling (default: 42)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "output JSON path "
            "(default: <results-dir>/metrics/primary_comparisons_bootstrap_<split>.json)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite output JSON if it already exists",
    )
    args = parser.parse_args(argv)

    if args.split == "test" and not args.frozen_test_run:
        raise ValueError("refusing to read the test split without --frozen-test-run")

    out_path = (
        args.results_dir / "metrics" / f"primary_comparisons_bootstrap_{args.split}.json"
        if args.out is None
        else args.out
    )
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} already exists; pass --overwrite to replace it")

    charset = ordered_charset(args.charset)
    lmdb_dir = find_lmdb(cli.DEFAULT_LMDB / args.split if args.lmdb is None else args.lmdb)
    total_in_store = stored_samples(lmdb_dir)
    records = read_manifest(args.manifest)
    index_to_record = lmdb_index_map(records, args.split, expected_count=total_in_store)
    _verify_png_dimensions(lmdb_dir, index_to_record)

    indices, references = kept_labels(lmdb_dir, charset, MAX_LABEL_LENGTH)
    image_ids = [index_to_record[idx].image_id for idx in indices]
    split_images = read_split_images(args.splits_dir / f"{args.split}.txt")

    # Derive E7 held-out combinations strictly from train labels.
    train_lmdb = find_lmdb(args.lmdb_train)
    _, train_labels = kept_labels(train_lmdb, charset, MAX_LABEL_LENGTH)
    held_out = frozenset(select_holdout(combination_counts(train_labels, charset), HOLDOUT_BELOW))
    holdout_mask = [has_combination(label, held_out) for label in references]

    # Load and verify predictions once per experiment.
    needed = sorted(
        {comp["baseline"] for comp in PRIMARY_COMPARISONS}
        | {comp["model"] for comp in PRIMARY_COMPARISONS}
    )
    predictions_cache = {
        exp: _load_verified_predictions(
            args.results_dir, exp, SEEDS, args.split, indices, references
        )
        for exp in needed
    }

    comparisons_out: list[dict[str, object]] = []
    print(
        f"Image-level paired bootstrap on {args.split} "
        f"({len(indices)} words across {len(split_images)} split images "
        f"[{len(set(image_ids))} with kept words], B={args.n_resamples}, seed={args.seed})\n"
    )
    for comp in PRIMARY_COMPARISONS:
        mask = holdout_mask if comp["kind"] == "holdout_word_accuracy" else None
        boot = paired_image_bootstrap(
            predictions_cache[comp["baseline"]],
            predictions_cache[comp["model"]],
            references,
            image_ids,
            all_image_ids=split_images,
            word_mask=mask,
            n_resamples=args.n_resamples,
            alpha=0.05,
            rng_seed=args.seed,
        )
        verdict = evaluate_primary_verdict(boot, kind=comp["kind"])
        entry = {
            "id": comp["id"],
            "rq": comp["rq"],
            "baseline": comp["baseline"],
            "model": comp["model"],
            "kind": comp["kind"],
            "bootstrap": boot,
            "verdict": verdict,
        }
        comparisons_out.append(entry)

        mean = boot["mean_over_seeds"]
        assert isinstance(mean, dict)
        if comp["kind"] == "der":
            d = mean["der"]
            w = mean["word_accuracy"]
            print(
                f"[{comp['id']}] {comp['model']} vs {comp['baseline']} "
                f"({boot['words']} words, {boot['images_total']} images)"
            )
            print(
                f"  DER:   {d['baseline'] * 100:.2f}% -> {d['model'] * 100:.2f}% "
                f"(diff {d['diff'] * 100:+.2f} pp, "
                f"95% CI [{d['ci_low'] * 100:+.2f}, {d['ci_high'] * 100:+.2f}] pp, "
                f"p={d['p_value']:.4f})"
            )
            print(
                f"  WAcc:  {w['baseline'] * 100:.2f}% -> {w['model'] * 100:.2f}% "
                f"(diff {w['diff'] * 100:+.2f} pp, "
                f"95% CI [{w['ci_low'] * 100:+.2f}, {w['ci_high'] * 100:+.2f}] pp)"
            )
            print(f"  Verdict: {'PASS' if verdict['passed'] else 'FAIL'} ({verdict['rule']})\n")
        else:
            w = mean["word_accuracy"]
            print(
                f"[{comp['id']}] {comp['model']} vs {comp['baseline']} "
                f"(held-out: {boot['words']} words in "
                f"{boot['images_with_active_words']}/{boot['images_total']} images)"
            )
            print(
                f"  Held-out WAcc: {w['baseline'] * 100:.2f}% -> {w['model'] * 100:.2f}% "
                f"(diff {w['diff'] * 100:+.2f} pp, "
                f"95% CI [{w['ci_low'] * 100:+.2f}, {w['ci_high'] * 100:+.2f}] pp, "
                f"p={w['p_value']:.4f})"
            )
            print(f"  Verdict: {'PASS' if verdict['passed'] else 'FAIL'} ({verdict['rule']})\n")

    payload = {
        "split": args.split,
        "seeds": list(SEEDS),
        "words_total": len(indices),
        "images_total": len(split_images),
        "images_with_words": len(set(image_ids)),
        "holdout_below": HOLDOUT_BELOW,
        "holdout_combinations_count": len(held_out),
        "holdout_words": sum(holdout_mask),
        "n_resamples": args.n_resamples,
        "confidence_level": 0.95,
        "rng_seed": args.seed,
        "thresholds": {
            "min_der_drop_pp": MIN_DER_DROP * 100.0,
            "max_wacc_drop_pp": MAX_WACC_DROP * 100.0,
        },
        "comparisons": comparisons_out,
    }
    write_json(out_path, payload)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
