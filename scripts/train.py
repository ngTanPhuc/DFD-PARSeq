#!/usr/bin/env python3
"""Train one experiment, seed by seed, and score every seed on validation.

The same flow as the Kaggle notebooks (notebooks/*_kaggle.ipynb): each seed is trained, its
best, last and final checkpoints are scored on validation, and the means over seeds are written
at the end. Checkpoints go to outputs/<experiment>_seed<seed>/, numbers to results/metrics/,
predictions (LMDB index and text, no label) to results/predictions/. The test split is never
read here. Decode-only experiments (E5, E6) train nothing: use scripts/evaluate.py.

Examples:
    uv run python scripts/train.py --config configs/experiment/E2.yaml
    uv run python scripts/train.py --config configs/experiment/E3.yaml --seeds 43 44
    uv run python scripts/train.py --config configs/experiment/E2.yaml --smoke-test \
        --work-dir outputs/_smoke --set num_workers=0 --set batch_size=8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

# Allow running this file directly, without installing the package (see pyproject: package = false)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.holdout import has_combination  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.config import (  # noqa: E402
    model_hparams,
    model_max_label_length,
    ordered_charset,
    parameters_record,
)
from dfstr.experiments.environment import (  # noqa: E402
    check_augmentation,
    environment_report,
    use_parseq,
)
from dfstr.experiments.scoring import (  # noqa: E402
    aggregate,
    aggregate_holdout,
    metrics_path,
    predictions_path,
    run_info_path,
    write_json,
)
from dfstr.labels.orthography import NONE  # noqa: E402

KINDS = ("best", "last", "final")


def print_holdout_setup(holdout: dict, validation_samples: int) -> None:
    # Input: what the hold-out did; Output: nothing. Characters of the charset and counts only.
    held, below = holdout["combinations"], holdout["below"]
    before, removed = holdout["train_samples_before"], holdout["train_samples_removed"]
    with_one = holdout["validation_words_with_one"]
    print(
        f"held out: {len(held)} of {holdout['train_combinations']} combinations, each seen fewer "
        f"than {below} times in the train labels (combination and its train occurrences):"
    )
    print("  " + ", ".join(f"{c} {holdout['train_occurrences'][c]}" for c in held))
    print(f"train words removed: {removed} of {before} ({100 * removed / before:.2f} %)")
    print(
        f"validation words that write a held-out combination: {with_one} of "
        f"{validation_samples} ({100 * with_one / validation_samples:.2f} %); "
        "validation is not filtered"
    )
    for kind in ("modifier", "tone"):
        left = holdout["component_support_left"][kind]
        changed = {
            name: f"{left.get(name, 0)} of {seen}"
            for name, seen in holdout["component_support_before"][kind].items()
            if name != NONE and left.get(name, 0) != seen
        }
        print(f"train characters left per {kind} class: {changed}")


def print_validation_curve(run: dict) -> None:
    # Input: train_one_seed()'s result; Output: nothing, the curve is read back from the CSV log
    print(f"\nvalidation curve, seed {run['seed']} (epoch, val_accuracy %, val_NED %, val_loss)")
    with (Path(run["run_dir"]) / "metrics.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("val_accuracy"):
                print(
                    f"  {int(row['epoch']):3d}  {float(row['val_accuracy']):7.2f}  "
                    f"{float(row['val_NED']):7.2f}  {float(row['val_loss']):8.4f}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_common_arguments(parser)
    parser.add_argument(
        "--lmdb-val",
        type=Path,
        default=cli.DEFAULT_LMDB / "validation",
        help="folder of the validation LMDB store (default: data/lmdb/validation)",
    )
    parser.add_argument(
        "--pretrained-path",
        type=Path,
        default=None,
        help="local .pt file with PARSeq's released weights, for a machine without Internet",
    )
    parser.add_argument(
        "--resume-ckpt",
        type=Path,
        default=None,
        help="checkpoint to resume the first seed from (the pretrained load is skipped)",
    )
    args = parser.parse_args(argv)

    config = cli.resolve_config(args)
    if config.source_experiment is not None:
        raise ValueError(
            f"{config.experiment} is decode-only (it reads {config.source_experiment}'s "
            "checkpoints); run scripts/evaluate.py"
        )
    work = cli.check_work_dir(args)
    results = work / "results"
    experiment = config.experiment
    seeds = list(config.seeds[:1]) if args.smoke_test else list(config.seeds)
    charset = ordered_charset(args.charset)

    # Nothing is trained into a folder that already holds checkpoints, and no number under
    # results/ is replaced without --overwrite.
    for position, seed in enumerate(seeds):
        checkpoints = work / "outputs" / f"{experiment}_seed{seed}" / "checkpoints"
        resumed = position == 0 and args.resume_ckpt is not None
        if not resumed and any(checkpoints.glob("*.ckpt")):
            raise FileExistsError(f"{checkpoints} already holds checkpoints; move the folder away")
    targets = [run_info_path(results, experiment)]
    targets += [metrics_path(results, experiment, "aggregate", "validation", k) for k in KINDS]
    for seed in seeds:
        targets += [
            metrics_path(results, experiment, f"seed{seed}", "validation", k) for k in KINDS
        ]
        targets.append(predictions_path(results, experiment, seed, "validation"))
    cli.refuse_existing(targets, args.overwrite)

    parseq_dir = use_parseq(args.parseq_dir)
    check_augmentation(config.augment, config.num_workers)
    # PARSeq's code is imported from here on.
    from dfstr.data.datasets import find_lmdb, hold_out_train, make_dataset
    from dfstr.experiments.inference import evaluate_checkpoints, pick_device
    from dfstr.experiments.training import train_one_seed

    environment = environment_report(parseq_dir, cli.REPO)
    hparams = model_hparams(config, charset, parseq_dir)
    resume = None if args.resume_ckpt is None else str(args.resume_ckpt)
    parameters = parameters_record(
        config, charset, seeds, resume_ckpt=resume, smoke_test=args.smoke_test
    )
    print(json.dumps(environment, indent=2))
    print(json.dumps(parameters, indent=2))
    print(json.dumps({k: v for k, v in hparams.items() if not k.startswith("charset")}, indent=2))
    if environment["gpu"] is None:
        print("WARNING: no GPU visible; training will run on CPU")
    if args.smoke_test:
        print("--smoke-test is on: the numbers this run prints are not results.")

    train_dataset = make_dataset(
        find_lmdb(args.lmdb_train),
        charset,
        config.img_size,
        config.max_label_length,
        config.augment,
        config.split_sequence,
    )
    val_dataset = make_dataset(
        find_lmdb(args.lmdb_val),
        charset,
        config.img_size,
        config.max_label_length,
        False,
        config.split_sequence,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("an LMDB store yielded no usable sample")

    held_out: tuple[str, ...] = ()  # the combinations kept out of the train split (E7)
    holdout = None  # what the hold-out did, for the run_info file
    if config.holdout_below is not None:
        # E7: the rule reads the train labels only and runs before any training.
        holdout = hold_out_train(train_dataset, charset, config.holdout_below)
        held_out = tuple(holdout["combinations"])
        holdout["validation_words_with_one"] = sum(
            has_combination(label, frozenset(held_out)) for label in val_dataset.nfc_labels
        )
        print_holdout_setup(holdout, len(val_dataset))

    # Aggregate counts only: no image and no transcript is printed anywhere in this script.
    steps = math.ceil(len(train_dataset) / (config.batch_size * config.accumulate_grad_batches))
    print(f"train samples:      {len(train_dataset)}")
    print(f"validation samples: {len(val_dataset)}")
    print(f"optimizer steps per epoch: {steps}, epochs: {config.max_epochs}")
    if config.split_sequence:
        longest = max(len(label) for data in (train_dataset, val_dataset) for label in data.labels)
        holds = model_max_label_length(config, charset)
        if longest > holds:
            raise ValueError(f"a split label has {longest} tokens, the model holds {holds}")
        print(f"longest split label: {longest} tokens (the model holds {holds})")

    device = pick_device()
    runs: list[dict] = []
    records: dict[int, dict[str, dict]] = {}

    def run_info() -> dict:
        # Output: everything needed to reproduce and audit this run
        return {
            "parameters": parameters,
            "hparams": hparams,
            "environment": environment,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset),
            "runs": runs,
            "source": None,
            "dictionary_forms": None,
            "holdout": holdout,
        }

    for position, seed in enumerate(seeds):
        print(f"===== {experiment} seed {seed} =====")
        run = train_one_seed(
            config,
            seed,
            hparams,
            train_dataset,
            val_dataset,
            work,
            resume_ckpt=resume if position == 0 else None,
            pretrained_path=None if args.pretrained_path is None else str(args.pretrained_path),
            smoke_test=args.smoke_test,
        )
        runs.append(run)
        records[seed] = evaluate_checkpoints(
            config,
            seed,
            run["checkpoints"],
            val_dataset,
            "validation",
            results,
            device=device,
            held_out=held_out,
            smoke_test=args.smoke_test,
        )
        # Rewritten after every seed, so a job that times out keeps what already finished.
        write_json(run_info_path(results, experiment), run_info())
        best = records[seed]["best"]
        print(
            f"seed {seed}: {run['train_seconds'] / 60:.1f} min, best checkpoint "
            f"{best['checkpoint']}: word accuracy {best['metrics']['word_accuracy']}, "
            f"DER {best['metrics']['der']}, UDER {best['metrics']['uder']}"
        )

    for run in runs:
        print_validation_curve(run)

    # Mean and sample standard deviation over seeds, one file per checkpoint kind. "best" is the
    # frozen protocol (checkpoint chosen by validation word accuracy).
    summaries: dict[str, dict] = {}
    for kind in KINDS:
        summaries[kind] = aggregate([records[seed][kind] for seed in seeds])
        if held_out:
            summaries[kind]["holdout"] = aggregate_holdout(
                [records[seed][kind]["holdout"] for seed in seeds]
            )
        write_json(
            metrics_path(results, experiment, "aggregate", "validation", kind), summaries[kind]
        )

    best_records = {seed: records[seed]["best"] for seed in seeds}
    print(f"\n{experiment} on validation, seeds {seeds}, values in % (mean ± std over seeds)")
    cli.print_aggregates(summaries)
    if held_out:
        print(
            f"\nheld-out combinations ({len(held_out)}, each seen fewer than "
            f"{config.holdout_below} times in train), best checkpoint, values in %"
        )
        cli.print_holdout(best_records, summaries["best"]["holdout"])
    if config.head == "three":
        print("\nthree-head diagnostics, best checkpoint (teacher-forced, values in %)")
        cli.print_diagnostics(best_records)
    if args.smoke_test:
        print("\n--smoke-test is on: these numbers are not results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
