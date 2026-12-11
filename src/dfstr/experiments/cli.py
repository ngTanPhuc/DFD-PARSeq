"""What scripts/train.py and scripts/evaluate.py share: arguments, guards and printed tables.
Written 10 Dec 2026 with the two scripts.
- Results are never overwritten silently. A file under results/ may be a number the report
  already uses, so an existing one stops the run unless --overwrite is given.
- A smoke test writes numbers that are not results. It must be given a work folder of its own.
- This module does not import PARSeq, so the scripts can report a bad argument before PARSeq's
  code is needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dfstr.experiments.config import ExperimentConfig, load_config, with_overrides
from dfstr.experiments.scoring import AGGREGATED_KEYS, HOLDOUT_KEYS

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CHARSET = REPO / "configs" / "charset" / "baseline.txt"
DEFAULT_PARSEQ = REPO / "third_party" / "parseq"
DEFAULT_LMDB = REPO / "data" / "lmdb"


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    # Input: a script's parser; Output: nothing, the arguments both scripts take are added
    parser.add_argument(
        "--config", type=Path, required=True, help="configs/experiment/<experiment>.yaml"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="replace one config field (YAML value), e.g. --set num_workers=0; repeatable",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None, help="run these seeds instead of the config's"
    )
    parser.add_argument(
        "--lmdb-train",
        type=Path,
        default=DEFAULT_LMDB / "train",
        help="folder of the train LMDB store (default: data/lmdb/train)",
    )
    parser.add_argument(
        "--parseq-dir",
        type=Path,
        default=DEFAULT_PARSEQ,
        help="PARSeq checkout at the pinned commit (default: third_party/parseq)",
    )
    parser.add_argument(
        "--charset",
        type=Path,
        default=DEFAULT_CHARSET,
        help="default: configs/charset/baseline.txt",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO,
        help="folder that holds outputs/ and results/ (default: the repository)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="a few batches, to test the flow; the numbers are not results; needs --work-dir",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace result files that already exist"
    )


def parse_overrides(pairs: list[str]) -> dict:
    # Input: KEY=VALUE strings from --set; Output: key -> value, each value read as YAML
    overrides: dict = {}
    for pair in pairs:
        key, separator, text = pair.partition("=")
        if not separator or not key:
            raise ValueError(f"--set takes KEY=VALUE, got {pair!r}")
        overrides[key] = yaml.safe_load(text)
    return overrides


def resolve_config(args: argparse.Namespace) -> ExperimentConfig:
    # Input: parsed arguments; Output: the configuration with --set and --seeds applied
    config = load_config(args.config)
    overrides = parse_overrides(args.overrides)
    if args.seeds is not None:
        overrides["seeds"] = list(args.seeds)
    return with_overrides(config, overrides) if overrides else config


def check_work_dir(args: argparse.Namespace) -> Path:
    # Input: parsed arguments; Output: the work folder
    # How: a smoke test may not write into the repository's own outputs/ and results/
    work = Path(args.work_dir).resolve()
    if args.smoke_test and work == REPO.resolve():
        raise ValueError("--smoke-test needs a --work-dir of its own, e.g. outputs/_smoke")
    return work


def refuse_existing(paths: list[Path], overwrite: bool) -> None:
    # Input: the result files a run is about to write, and the --overwrite switch
    # Output: nothing; raises when one exists and may not be replaced
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{len(existing)} result file(s) already exist, first: {existing[0]}; "
            "pass --overwrite to replace them, or another --work-dir"
        )


def show(value) -> str:
    # Input: a rate or None; Output: a fixed-width percentage, "n/a" for an empty denominator
    return "    n/a" if value is None else f"{100 * value:7.2f}"


def print_aggregates(summaries: dict[str, dict]) -> None:
    # Input: column name -> aggregate() result; Output: nothing, the table is printed
    print(f"{'metric':20s}" + "".join(f"{name:>20s}" for name in summaries))
    for key in AGGREGATED_KEYS:
        cells = []
        for summary in summaries.values():
            entry = summary["metrics"][key]
            cells.append(f"{show(entry['mean'])} ± {100 * entry['std']:5.2f}".rjust(20))
        print(f"{key:20s}" + "".join(cells))


def print_holdout(records: dict[int, dict], summary: dict) -> None:
    # Input: seed -> metric record with a "holdout" block, and aggregate_holdout()'s result
    # Output: nothing; counts per seed and the held-out table are printed
    for seed, record in records.items():
        held = record["holdout"]
        print(
            f"  seed {seed}: {held['words']} words with one, {held['other_words']} without; "
            f"held-out characters {held['positions']}, in words with the right base "
            f"letters {held['positions_scored']}, read right {held['positions_correct']}; "
            f"predictions that write one at all {held['predictions_writing_one']}"
        )
    print(f"{'mean ± std over seeds':42s}{'best':>20s}")
    for name, _ in HOLDOUT_KEYS:
        entry = summary[name]
        print(f"{name:42s}" + f"{show(entry['mean'])} ± {100 * entry['std']:5.2f}".rjust(20))


def print_diagnostics(records: dict[int, dict]) -> None:
    # Input: seed -> metric record of a three-head model; Output: nothing, one line per seed
    for seed, record in records.items():
        diagnostics = record["three_head_diagnostics"]
        print(
            f"  seed {seed}: base {show(diagnostics['base_accuracy'])}, "
            f"modifier {show(diagnostics['modifier_accuracy'])}, "
            f"tone {show(diagnostics['tone_accuracy'])}, "
            f"invalid combinations {show(diagnostics['invalid_combination_rate'])}"
        )
