"""Lay the example words of one comparison out on a local page: crop, reference label and each
seed's reading of both models. Written 11 Dec 2026, for choosing the failure examples of the
report by eye.

It reads the example file scripts/analyze_predictions.py wrote and the crops of the LMDB store.
The page holds VinText crops and labels, so it is written under data/ only and this script
prints counts, never a label or a prediction.

    uv run python scripts/make_example_gallery.py --baseline E0_pretrained --model E2
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.datasets import stored_images  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.analysis import check_inside  # noqa: E402
from dfstr.experiments.gallery import (  # noqa: E402
    gallery_html,
    group_counts,
    image_size,
    suggest,
)

SPLITS = ("validation", "test")


def main(argv: list[str] | None = None) -> int:
    # Input: command-line arguments; Output: exit code 0 after the page is written
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True, help="experiment id of the reference model")
    parser.add_argument("--model", required=True, help="experiment id of the model compared")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--lmdb", type=Path, default=None, help="default: data/lmdb/<split>")
    parser.add_argument(
        "--examples",
        type=Path,
        default=cli.REPO / "data" / "interim" / "analysis",
        help="folder of the example files; the page is written next to them (under data/)",
    )
    parser.add_argument(
        "--per-group", type=int, default=3, help="suggested rows per (kind, error category)"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace a page that exists")
    parser.add_argument(
        "--frozen-test-run",
        action="store_true",
        help="required with --split test: the configuration is frozen and the test run is done",
    )
    args = parser.parse_args(argv)

    if args.split == "test" and not args.frozen_test_run:
        raise ValueError(
            "the test split is read once, after the configuration is frozen: "
            "pass --frozen-test-run when its predictions exist"
        )
    if args.per_group < 0:
        raise ValueError(f"--per-group must not be negative, got {args.per_group}")
    names = {"baseline": args.baseline, "model": args.model}
    stem = f"{names['model']}_vs_{names['baseline']}_{args.split}"
    folder = check_inside(args.examples, cli.REPO / "data")
    examples_path = folder / f"{stem}_examples.csv"
    page_path = folder / f"{stem}_gallery.html"
    if not examples_path.is_file():
        raise FileNotFoundError(
            f"{examples_path} does not exist: run scripts/analyze_predictions.py for this pair"
        )
    cli.refuse_existing([page_path], args.overwrite)

    with examples_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    lmdb_dir = args.lmdb if args.lmdb is not None else cli.DEFAULT_LMDB / args.split
    images = stored_images(lmdb_dir, [int(row["lmdb_index"]) for row in rows])
    sizes = {index: image_size(data) for index, data in images.items()}
    heights = {index: size[1] for index, size in sizes.items() if size is not None}
    suggested = suggest(rows, heights, args.per_group)

    title = f"{names['model']} so với {names['baseline']} trên {args.split}"
    page_path.write_text(
        gallery_html(title, rows, images, suggested, names), encoding="utf-8", newline="\n"
    )
    print(f"{stem}: {len(rows)} example words, {len(suggested)} marked as suggestions")
    for kind, counts in group_counts(rows).items():
        print(f"  {kind}: " + ", ".join(f"{name} {count}" for name, count in counts.items()))
    print(f"wrote the page (crops and labels, keep under data/) to {page_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
