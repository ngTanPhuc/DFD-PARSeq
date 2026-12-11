#!/usr/bin/env python3
"""Score trained checkpoints on one split: the best checkpoint of every seed of an experiment.

A trained experiment (E0-E4, E7) is decoded and scored. A decode-only experiment (E5, E6) reads
the checkpoints of its source experiment and decodes them again with the syllable mask or the
train-label dictionary: on validation every penalty of the config is tried and one is selected
by the fixed rule; with --penalty that one penalty is applied and nothing is selected.

The checkpoints come from --run-dir (a finished run: outputs/<experiment>_seed<seed>/checkpoints
and, when it is there, its run_info file, at any depth; default: --work-dir) or from --checkpoint.
Numbers go to results/metrics/, predictions (LMDB index and text, no label) to
results/predictions/.

The test split is read only with --frozen-test-run: the protocol allows one test run, by
member A, after the configuration is frozen. A decode-only experiment then needs --penalty, the
value selected on validation; this script never selects anything on the test split.

Examples:
    uv run python scripts/evaluate.py --config configs/experiment/E2.yaml --run-dir outputs/E2
    uv run python scripts/evaluate.py --config configs/experiment/E6.yaml --run-dir outputs/E2
    uv run python scripts/evaluate.py --config configs/experiment/E2.yaml --seeds 42 \
        --checkpoint 42=outputs/E2/best_seed42.ckpt --work-dir outputs/_check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running this file directly, without installing the package (see pyproject: package = false)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.holdout import has_combination  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.config import ordered_charset, parameters_record, penalty_label  # noqa: E402
from dfstr.experiments.decode_only import (  # noqa: E402
    MASK_KINDS,
    SELECTION_RULE,
    find_source_run,
    given_checkpoints,
    masked_record,
    reproduces,
    select_penalty,
    sweep_penalties,
)
from dfstr.experiments.environment import environment_report, use_parseq  # noqa: E402
from dfstr.experiments.scoring import (  # noqa: E402
    aggregate,
    aggregate_holdout,
    metrics_path,
    predictions_path,
    write_json,
    write_predictions,
)
from dfstr.labels.syllable import is_judged, letter_runs, syllable_fault  # noqa: E402

SPLITS = ("validation", "test")
CHECK_TEXT = {None: "not compared (no stored metrics over these words)", True: "yes", False: "NO"}


def parse_checkpoints(pairs: list[str]) -> dict[int, str]:
    # Input: SEED=PATH strings from --checkpoint; Output: seed -> path
    checkpoints: dict[int, str] = {}
    for pair in pairs:
        seed, separator, path = pair.partition("=")
        if not separator or not seed.isdigit() or not path:
            raise ValueError(f"--checkpoint takes SEED=PATH, got {pair!r}")
        if int(seed) in checkpoints:
            raise ValueError(f"--checkpoint names seed {seed} twice")
        checkpoints[int(seed)] = path
    return checkpoints


def print_syllable_rejections(name: str, labels: list[str]) -> None:
    # Input: a split's name and labels; Output: nothing. How often the syllable rules reject a
    #        label: such a word is one the mask can only damage. Counts only.
    judged = 0
    faults: dict[str, int] = {}
    for label in labels:
        for start, end in letter_runs(label):
            if not is_judged(label[start:end]):
                continue
            judged += 1
            fault = syllable_fault(label[start:end])
            if fault is not None:
                faults[fault] = faults.get(fault, 0) + 1
    rejected = sum(faults.values())
    print(
        f"syllable rules on {name} labels: {judged} syllables judged, {rejected} rejected "
        f"({100 * rejected / max(judged, 1):.2f} %) {dict(sorted(faults.items()))}"
    )


def print_sweep(sweep: dict, penalties: list[float], selected: float, strength: str) -> None:
    # Input: sweep_penalties()'s result, its penalties, the selected one and the penalty's name
    # Output: nothing; one row per penalty is printed
    print(
        f"{strength:>6s}{'word_accuracy':>18s}{'der':>16s}{'uder':>16s}"
        f"{'changed':>9s}{'fixed':>7s}{'broken':>8s}"
    )
    for penalty in penalties:
        row = sweep[penalty_label(penalty)]
        cells = "".join(
            f"{cli.show(row[key])} ± {100 * row[key + '_std']:5.2f}".rjust(
                16 if key != "word_accuracy" else 18
            )
            for key in ("word_accuracy", "der", "uder")
        )
        mark = "  <- selected" if penalty == selected else ""
        print(
            f"{penalty_label(penalty):>6s}{cells}{row['changed']:9d}{row['fixed']:7d}"
            f"{row['broken']:8d}{mark}"
        )
    print(
        "selection rule: lowest mean DER among the penalties whose mean word accuracy is not "
        f"below the model's own ({strength} 0); the smaller penalty on a tie"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_common_arguments(parser)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument(
        "--lmdb",
        type=Path,
        default=None,
        help="folder of the split's LMDB store (default: data/lmdb/<split>)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="folder of the finished run whose checkpoints are scored (default: --work-dir)",
    )
    parser.add_argument(
        "--checkpoint",
        dest="checkpoints",
        action="append",
        default=[],
        metavar="SEED=PATH",
        help="score this checkpoint for this seed instead of looking in --run-dir; repeatable",
    )
    parser.add_argument(
        "--penalty",
        type=float,
        default=None,
        help="decode-only experiments: apply this alpha/beta (inf: hard) instead of sweeping",
    )
    parser.add_argument(
        "--frozen-test-run",
        action="store_true",
        help="required with --split test: the configuration is frozen and this is the one test run",
    )
    args = parser.parse_args(argv)

    config = cli.resolve_config(args)
    work = cli.check_work_dir(args)
    results = work / "results"
    experiment, split, kind = config.experiment, args.split, config.mask_kind
    seeds = list(config.seeds[:1]) if args.smoke_test else list(config.seeds)
    charset = ordered_charset(args.charset)

    if split == "test" and not args.frozen_test_run:
        raise ValueError(
            "the test split is read once, after the configuration is frozen: "
            "pass --frozen-test-run when this is that run"
        )
    if args.penalty is not None and kind is None:
        raise ValueError(f"--penalty is for decode-only experiments; {experiment} has no mask")
    if args.penalty is not None and not args.penalty >= 0:
        raise ValueError(f"--penalty must not be negative, got {args.penalty}")
    if split == "test" and kind is not None and args.penalty is None:
        raise ValueError(
            "a decode-only experiment on the test split needs --penalty, the value selected on "
            "validation: nothing is selected on the test split"
        )
    if args.checkpoints and args.run_dir is not None:
        raise ValueError("give --run-dir or --checkpoint, not both")

    # The experiment whose checkpoints are read: the experiment itself, or its source.
    trained = experiment if kind is None else config.source_experiment
    if args.checkpoints:
        given = parse_checkpoints(args.checkpoints)
        if sorted(given) != sorted(seeds):
            raise ValueError(f"--checkpoint names seeds {sorted(given)}, the run's are {seeds}")
        source = given_checkpoints(trained, given)
        source_run_dir = None
    else:
        source_run_dir = str(work if args.run_dir is None else args.run_dir)
        source = find_source_run(source_run_dir, trained, seeds, split)

    sweeping = kind is not None and args.penalty is None
    names = None if kind is None else MASK_KINDS[kind]
    targets = [metrics_path(results, experiment, "evaluation_info", split)]
    targets.append(metrics_path(results, experiment, "aggregate", split))
    if sweeping:
        targets.append(metrics_path(results, experiment, f"{names['strength']}_sweep", split))
    for seed in seeds:
        targets.append(metrics_path(results, experiment, f"seed{seed}", split))
        targets.append(predictions_path(results, experiment, seed, split))
    cli.refuse_existing(targets, args.overwrite)

    parseq_dir = use_parseq(args.parseq_dir)
    # PARSeq's code is imported from here on.
    from dfstr.data.datasets import (
        find_lmdb,
        holdout_combinations,
        make_dataset,
        stored_samples,
    )
    from dfstr.experiments.inference import (
        decode_with_mask,
        pick_device,
        score_checkpoint,
        stamp,
    )
    from dfstr.models.dictionary import DictionaryRescorer, build_dictionary, dictionary_key
    from dfstr.models.syllable_mask import SyllableMask

    environment = environment_report(parseq_dir, cli.REPO)
    parameters = parameters_record(
        config, charset, seeds, source_run_dir=source_run_dir, smoke_test=args.smoke_test
    )
    print(json.dumps(environment, indent=2))
    print(json.dumps(parameters, indent=2))
    if args.smoke_test:
        print("--smoke-test is on: the numbers this run prints are not results.")

    lmdb_dir = find_lmdb(cli.DEFAULT_LMDB / split if args.lmdb is None else args.lmdb)
    dataset = make_dataset(
        lmdb_dir, charset, config.img_size, config.max_label_length, False, config.split_sequence
    )
    if len(dataset) == 0:
        raise ValueError("the LMDB store yielded no usable sample")
    in_store = stored_samples(lmdb_dir)
    # Aggregate counts only: no image and no transcript is printed anywhere in this script.
    print(
        f"{split} samples: {len(dataset)} of the {in_store} in the store (a label longer than "
        f"{config.max_label_length} characters, or with no character of the charset, is left out)"
    )

    # The train labels are read only by the experiments whose method is defined on them:
    # the held-out combinations of E7 and the dictionary of E6. No train image is opened.
    held_out: tuple[str, ...] = ()
    dictionary = None
    train_samples = None
    if config.holdout_below is not None or kind == "dictionary":
        train_dataset = make_dataset(
            find_lmdb(args.lmdb_train), charset, config.img_size, config.max_label_length, False
        )
        train_samples = len(train_dataset)
        if config.holdout_below is not None:
            held_out = holdout_combinations(
                train_dataset.nfc_labels, charset, config.holdout_below
            )["combinations"]
            with_one = sum(
                has_combination(label, frozenset(held_out)) for label in dataset.nfc_labels
            )
            print(
                f"held out: {len(held_out)} combinations, each seen fewer than "
                f"{config.holdout_below} times in the {train_samples} train labels; "
                f"{split} words that write one: {with_one} of {len(dataset)}"
            )
        if kind == "dictionary":
            # Sizes and coverage only: the forms are ground-truth text and are neither printed
            # nor written to a result file.
            dictionary = build_dictionary(train_dataset.labels, config.dictionary_min_count)
            keys = [
                dictionary_key(label[start:end])
                for label in dataset.labels
                for start, end in letter_runs(label)
            ]
            known = sum(key in dictionary for key in keys)
            print(
                f"dictionary from train labels: {len(dictionary)} forms (each seen at least "
                f"{config.dictionary_min_count} time(s))"
            )
            print(
                f"{split} labels: {known} of {len(keys)} runs of letters are in the dictionary "
                f"({100 * known / max(len(keys), 1):.2f} %)"
            )
    if kind == "syllable":
        print_syllable_rejections(split, dataset.labels)

    device = pick_device()
    started = time.time()
    records: dict[int, dict] = {}
    info = {
        "parameters": parameters,
        "environment": environment,
        "split": split,
        "samples": len(dataset),
        "samples_in_store": in_store,
        "train_samples": train_samples,
        "source": {key: source[key] for key in ("experiment", "checkpoints", "by")},
        "dictionary_forms": None if dictionary is None else len(dictionary),
        "holdout_combinations": list(held_out) or None,
    }

    if kind is None:
        for seed in seeds:
            print(f"===== {experiment} seed {seed} on {split} =====")
            path = source["checkpoints"][seed]
            print(f"checkpoint {Path(path).name} (from {source['by'][seed]})")
            record, predictions, dropped = score_checkpoint(
                config,
                path,
                "best",
                seed,
                dataset,
                split,
                device=device,
                held_out=held_out,
                max_batches=2 if args.smoke_test else None,
            )
            same = reproduces(record["metrics"], source["stored_metrics"].get(seed))
            metrics = record["metrics"]
            print(
                f"seed {seed}: word accuracy {metrics['word_accuracy']}, DER {metrics['der']}, "
                f"UDER {metrics['uder']}; equal to the metrics the run stored: {CHECK_TEXT[same]}"
            )
            write_json(metrics_path(results, experiment, f"seed{seed}", split), record)
            write_predictions(
                predictions_path(results, experiment, seed, split),
                dataset.filtered_index_list,
                predictions,
                None if dropped is None else {"dropped_marks": dropped},
                partial=args.smoke_test,
            )
            records[seed] = record
    else:
        mask = (
            SyllableMask(charset, config.mask_top_k)
            if kind == "syllable"
            else DictionaryRescorer(charset, dictionary)
        )
        strength = names["strength"]
        decoded: dict[int, dict] = {}
        for seed in seeds:
            print(f"===== {experiment} seed {seed} on {split}: {trained} checkpoint =====")
            print(
                f"checkpoint {Path(source['checkpoints'][seed]).name} (from {source['by'][seed]})"
            )
            began = time.time()
            decoded[seed] = decode_with_mask(
                config, seed, source, dataset, mask, device=device, smoke_test=args.smoke_test
            )
            done = decoded[seed]
            print(
                f"seed {seed}: {len(done['baseline'])} words in {time.time() - began:.0f} s, "
                f"{names['flagged_text']} {done['flagged_runs']}, {names['proposal_text']} "
                f"{done['words_with_proposal']}, {names['off_text']} metrics equal the source "
                f"run's: {CHECK_TEXT[done['reproduces_source_metrics']]}"
            )
        if sweeping:
            # One row per penalty: metrics per seed, their mean over seeds, what the method did.
            penalties = config.penalties
            sweep = sweep_penalties(decoded, penalties)
            penalty = select_penalty(sweep, penalties)
            print(f"\n{experiment}: {names['title']} on {trained}'s best checkpoints, {split},")
            print(f"seeds {seeds}, metrics in % (mean ± std over seeds), word counts summed")
            print_sweep(sweep, penalties, penalty, strength)
            if penalty == 0:
                print(
                    f"{strength} 0 is selected: on {split} the {names['title']} does not "
                    "improve on the model alone."
                )
            write_json(
                metrics_path(results, experiment, f"{strength}_sweep", split),
                {
                    "experiment": experiment,
                    "source_experiment": trained,
                    "seeds": seeds,
                    f"selected_{strength}": penalty_label(penalty),
                    "selection_rule": SELECTION_RULE.format(strength=strength),
                    "sweep": sweep,
                },
            )
            info[f"{strength}_from"] = f"selected on {split}"
        else:
            penalty = args.penalty
            info[f"{strength}_from"] = "--penalty"
        info[strength] = penalty_label(penalty)
        # The penalty in use, in the same files as every other experiment.
        for seed in seeds:
            record, predictions = masked_record(
                kind, experiment, trained, split, decoded[seed], penalty, stamp(device)
            )
            write_json(metrics_path(results, experiment, f"seed{seed}", split), record)
            changed = [
                int(a != b) for a, b in zip(predictions, decoded[seed]["baseline"], strict=True)
            ]
            write_predictions(
                predictions_path(results, experiment, seed, split),
                decoded[seed]["indices"],
                predictions,
                {names["column"]: changed},
            )
            records[seed] = record

    summary = aggregate([records[seed] for seed in seeds])
    if held_out:
        summary["holdout"] = aggregate_holdout([records[seed]["holdout"] for seed in seeds])
    write_json(metrics_path(results, experiment, "aggregate", split), summary)
    info["seconds"] = time.time() - started
    write_json(metrics_path(results, experiment, "evaluation_info", split), info)

    title = (
        experiment
        if kind is None
        else f"{experiment} ({names['strength']} {info[names['strength']]})"
    )
    print(f"\n{title} on {split}, seeds {seeds}, values in % (mean ± std over seeds)")
    cli.print_aggregates({"best": summary})
    if held_out:
        print(f"\nheld-out combinations ({len(held_out)}), best checkpoint, values in %")
        cli.print_holdout(records, summary["holdout"])
    if kind is None and config.head == "three":
        print("\nthree-head diagnostics, best checkpoint (teacher-forced, values in %)")
        cli.print_diagnostics(records)
    if args.smoke_test:
        print("\n--smoke-test is on: these numbers are not results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
