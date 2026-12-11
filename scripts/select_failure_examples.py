"""Choose the failure examples of the report by a fixed rule, without anyone reading a label.
Written 11 Dec 2026.

The plan below says how many words to take per pair, direction and error category. Inside a
category the rule of dfstr.experiments.gallery.select() decides: the losing model makes that
error in every seed, the same wrong reading in every seed first, then crops at least as wide as
high, then the tallest crop. For the held-out pair only words that write a held-out combination
are taken; for the syllable-mask pair every word is taken, there being four.

Two files are written:
  results/analysis/failure_examples_<split>.json   pair, direction, category, LMDB index, crop
                                                   size: no label and no prediction, tracked
  data/interim/analysis/failure_examples_<split>.html   the chosen crops with labels and
                                                   readings, for a person to check; under data/

The rule cannot see whether a crop is legible or a label is right, so the choice is reviewed by
eye. A review file (results/analysis/failure_examples_review_<split>.json) lists the words the
reviewer rejected, each with a reason code and no text; they are left out and the rule moves on
to the next word. The script reads that file when it exists.

    uv run python scripts/select_failure_examples.py     # after analyze_predictions.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.datasets import stored_images  # noqa: E402
from dfstr.data.holdout import has_combination  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.analysis import check_inside  # noqa: E402
from dfstr.experiments.gallery import (  # noqa: E402
    image_size,
    main_outcome,
    page_html,
    section_html,
    select,
)

SPLITS = ("validation", "test")
#: Why a reviewer may reject a chosen word. Codes only: a review file holds no label.
REASONS = ("illegible", "blurry", "too_small", "mark_not_visible", "label_not_matching_image")

#: What the report needs: both directions of the main comparison, over the categories that
#: carry most of its difference; words with a held-out combination that only the three-head
#: model reads; and every stable change the syllable mask makes.
PLAN = (
    {
        "baseline": "E0_pretrained",
        "model": "E2",
        "held_out_only": False,
        "quotas": (
            ("lost", "tone_added", 1),
            ("lost", "modifier_wrong", 1),
            ("lost", "tone_wrong", 1),
            ("lost", "base_error", 1),
            ("gained", "modifier_wrong", 1),
            ("gained", "tone_wrong", 1),
            ("gained", "tone_missing", 1),
        ),
    },
    {
        "baseline": "E7_E0_pretrained",
        "model": "E7_E2",
        "held_out_only": True,
        "quotas": (
            ("gained", "modifier_wrong", 1),
            ("gained", "tone_wrong", 1),
            ("gained", "tone_missing", 1),
        ),
    },
    {
        "baseline": "E2",
        "model": "E5",
        "held_out_only": False,
        "quotas": None,  # every word of the pair
    },
)


def held_out_combinations(results: Path, experiment: str, split: str) -> frozenset[str]:
    # Input: the results folder, a hold-out experiment and a split
    # Output: the combinations that run held out, as its metrics files record them
    found = sorted((results / "metrics").glob(f"{experiment}_seed*_{split}.json"))
    if not found:
        raise FileNotFoundError(f"no metrics file of {experiment} on {split} under {results}")
    record = json.loads(found[0].read_text(encoding="utf-8"))
    if "holdout" not in record:
        raise ValueError(f"{found[0]} has no hold-out report")
    return frozenset(record["holdout"]["combinations"])


def read_review(path: Path, split: str) -> dict | None:
    # Input: the review file's path and the split; Output: its content, None when there is none
    # How: every rejection names the pair, the LMDB index and a reason code from REASONS
    if not path.is_file():
        return None
    review = json.loads(path.read_text(encoding="utf-8"))
    if review.get("split") != split:
        raise ValueError(f"{path} reviews split {review.get('split')!r}, not {split!r}")
    for item in review["rejected"]:
        if item["reason"] not in REASONS:
            raise ValueError(f"unknown reason {item['reason']!r} in {path}; known: {REASONS}")
    return review


def main(argv: list[str] | None = None) -> int:
    # Input: command-line arguments; Output: exit code 0 after both files are written
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--lmdb", type=Path, default=None, help="default: data/lmdb/<split>")
    parser.add_argument("--results", type=Path, default=cli.REPO / "results")
    parser.add_argument(
        "--examples",
        type=Path,
        default=cli.REPO / "data" / "interim" / "analysis",
        help="folder of the example files; the page is written next to them (under data/)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace files that exist")
    parser.add_argument(
        "--frozen-test-run",
        action="store_true",
        help="required with --split test: the configuration is frozen and the test run is done",
    )
    args = parser.parse_args(argv)

    split = args.split
    if split == "test" and not args.frozen_test_run:
        raise ValueError(
            "the test split is read once, after the configuration is frozen: "
            "pass --frozen-test-run when its predictions exist"
        )
    folder = check_inside(args.examples, cli.REPO / "data")
    list_path = args.results / "analysis" / f"failure_examples_{split}.json"
    page_path = folder / f"failure_examples_{split}.html"
    cli.refuse_existing([list_path, page_path], args.overwrite)
    lmdb_dir = args.lmdb if args.lmdb is not None else cli.DEFAULT_LMDB / split
    review = read_review(args.results / "analysis" / f"failure_examples_review_{split}.json", split)
    rejected = [] if review is None else review["rejected"]

    chosen: list[dict] = []
    shortfalls: list[dict] = []
    sections: list[tuple[str, str]] = []
    for pair in PLAN:
        names = {"baseline": pair["baseline"], "model": pair["model"]}
        stem = f"{names['model']}_vs_{names['baseline']}_{split}"
        examples_path = folder / f"{stem}_examples.csv"
        if not examples_path.is_file():
            raise FileNotFoundError(
                f"{examples_path} does not exist: run scripts/analyze_predictions.py for this pair"
            )
        with examples_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        out = {
            int(item["lmdb_index"])
            for item in rejected
            if (item["model"], item["baseline"]) == (names["model"], names["baseline"])
        }
        unknown = out - {int(row["lmdb_index"]) for row in rows}
        if unknown:
            raise ValueError(f"the review rejects words that are not in {stem}: {sorted(unknown)}")
        candidates = [row for row in rows if int(row["lmdb_index"]) not in out]
        allowed = None
        if pair["held_out_only"]:
            combinations = held_out_combinations(args.results, names["model"], split)
            allowed = {
                int(row["lmdb_index"])
                for row in candidates
                if has_combination(row["reference"], combinations)
            }
        images = stored_images(lmdb_dir, [int(row["lmdb_index"]) for row in rows])
        sizes = {index: image_size(data) for index, data in images.items()}
        known = {index: size for index, size in sizes.items() if size is not None}
        quotas = pair["quotas"]
        if quotas is None:
            picked = [
                {
                    "kind": row["kind"],
                    "outcome": main_outcome(row),
                    "lmdb_index": int(row["lmdb_index"]),
                    "rule": "every word of the pair",
                }
                for row in candidates
            ]
        else:
            picked = select(candidates, known, quotas, allowed)
        for kind, outcome, wanted in quotas or ():
            got = sum(1 for entry in picked if (entry["kind"], entry["outcome"]) == (kind, outcome))
            if got < wanted:
                shortfalls.append(
                    {**names, "kind": kind, "outcome": outcome, "wanted": wanted, "found": got}
                )
        for entry in picked:
            size = sizes[entry["lmdb_index"]]
            chosen.append({**names, **entry, "crop_size": None if size is None else list(size)})
        indices = {entry["lmdb_index"] for entry in picked}
        kept = [row for row in rows if int(row["lmdb_index"]) in indices]
        heading = f"{names['model']} so với {names['baseline']}: {len(kept)} từ"
        if pair["held_out_only"]:
            heading += " (chỉ từ chứa tổ hợp bị giữ lại)"
        sections.append((heading, section_html(kept, images, set(), names)))
        print(
            f"{stem}: {len(rows)} example words"
            + ("" if allowed is None else f", {len(allowed)} with a held-out combination")
            + f", {len(out)} rejected in review, {len(picked)} chosen"
        )

    payload = {
        "split": split,
        "rule": (
            "per (pair, direction, error category) quota: the losing model makes that error in "
            "every seed; the same wrong reading in every seed first; then crops at least as "
            "wide as high; then the tallest crop; ties by LMDB index. A pair without quotas "
            "gives every word. Words rejected in the review are left out before the rule runs."
        ),
        "plan": [
            {**pair, "quotas": None if pair["quotas"] is None else list(map(list, pair["quotas"]))}
            for pair in PLAN
        ],
        "chosen": chosen,
        "shortfalls": shortfalls,
        "review": review,
    }
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    note = (
        "Các từ dưới đây được chọn theo quy tắc cố định"
        + (
            ", chưa ai xem ảnh."
            if review is None
            else f"; {len(rejected)} từ đã bị loại khi xem ảnh."
        )
        + " Trước khi đưa vào báo cáo cần kiểm: ảnh đọc được, nhãn đúng, và ví dụ minh hoạ đúng "
        "loại lỗi ghi ở tiêu đề."
    )
    page_path.write_text(
        page_html(f"Ví dụ thất bại đã chọn trên {split}", note, sections),
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(chosen)} words chosen, {len(shortfalls)} quotas not filled")
    for item in shortfalls:
        print(
            f"  short: {item['model']} vs {item['baseline']} {item['kind']}/{item['outcome']}: "
            f"{item['found']} of {item['wanted']}"
        )
    print(f"wrote the list (no label, no prediction) to {list_path}")
    print(f"wrote the page (crops and labels, keep under data/) to {page_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
