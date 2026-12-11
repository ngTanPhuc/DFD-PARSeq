#!/usr/bin/env python3
"""Compare two experiments word by word, from their prediction files.

Reads results/predictions/<experiment>_seed<seed>_<split>.csv of a baseline and of a model,
pairs them seed by seed and writes one JSON file of counts and rates:
which words one model reads and the other does not, what the loser wrote instead (base letters
wrong, or which diacritic error), DER on the words both get base-correct, the frozen metrics per
word group, and what the metric files already hold about the three heads and the held-out
combinations of E7. No model is loaded and no image is decoded.

Before anything is compared, every prediction file is scored again with the frozen metrics and
must give the numbers of its metric file: that shows labels, predictions and files line up.

The words that every seed of one model reads and no seed of the other reads are also written,
with their references, to a CSV file under data/ (never committed: it holds ground truth).

The test split is read only with --frozen-test-run, like scripts/evaluate.py.

Examples:
    uv run python scripts/analyze_predictions.py --baseline E0_pretrained --model E2 \
        --results "outputs/*/run*/results"
    uv run python scripts/analyze_predictions.py --baseline E7_E0_pretrained --model E7_E2 \
        --results outputs/E7/run_E0_pretrained/results outputs/E7/run_E2/results
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

# Allow running this file directly, without installing the package (see pyproject: package = false)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfstr.data.datasets import find_lmdb, kept_labels  # noqa: E402
from dfstr.data.holdout import combination_counts  # noqa: E402
from dfstr.evaluation.metrics import der_on_intersection, evaluate, score_words  # noqa: E402
from dfstr.experiments import cli  # noqa: E402
from dfstr.experiments.analysis import (  # noqa: E402
    GROUP_METRICS,
    OUTCOMES,
    WORD_TYPES,
    by_group,
    check_inside,
    example_rows,
    pooled,
    rarity,
    rarity_bands,
    read_predictions,
    stable,
    transitions,
    word_type,
)
from dfstr.experiments.config import ordered_charset  # noqa: E402
from dfstr.experiments.decode_only import reproduces  # noqa: E402
from dfstr.experiments.scoring import (  # noqa: E402
    aggregate_holdout,
    metrics_path,
    predictions_path,
    spread,
    write_json,
)

SPLITS = ("validation", "test")
ROLES = ("baseline", "model")
DIAGNOSTIC_KEYS = (
    "base_accuracy",
    "modifier_accuracy",
    "tone_accuracy",
    "all_three_accuracy",
    "invalid_combination_rate",
)


def result_folders(patterns: list[str]) -> list[Path]:
    # Input: folders or glob patterns; Output: the folders that exist, in order, once each
    found: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        found.extend(Path(match) for match in matches if Path(match).is_dir())
    folders = list(dict.fromkeys(path.resolve() for path in found))
    if not folders:
        raise FileNotFoundError(f"no results folder matches {patterns}")
    return folders


def find_one(folders: list[Path], make_path) -> Path:
    # Input: results folders and a function from a results folder to the wanted file
    # Output: the one such file that exists; a missing or a doubled file is an error
    found = [make_path(folder) for folder in folders if make_path(folder).is_file()]
    if len(found) != 1:
        name = make_path(Path("<results>")).as_posix()
        raise FileNotFoundError(f"expected one {name} in the results folders, found {len(found)}")
    return found[0]


def rates(per_seed: list[dict], keys) -> dict:
    # Input: one dict per seed; Output: key -> spread over the seeds
    return {key: spread([entry[key] for entry in per_seed]) for key in keys}


def group_table(names, per_seed: dict[str, list[dict]]) -> dict:
    # Input: the group names in table order and, per role, one by_group() result per seed
    # Output: group -> words and, per role, the spread of every group metric over the seeds
    table = {}
    for name in names:
        if name not in per_seed[ROLES[0]][0]:
            continue
        row = {"words": per_seed[ROLES[0]][0][name]["words"]}
        for role in ROLES:
            row[role] = rates([groups[name] for groups in per_seed[role]], GROUP_METRICS)
        table[name] = row
    return table


def holdout_comparison(records: dict[str, dict[int, dict]]) -> dict | None:
    # Input: role -> seed -> metric record; Output: the held-out summary of both models and the
    #        characters read right per combination, summed over the seeds; None without E7
    if not all("holdout" in record for role in ROLES for record in records[role].values()):
        return None
    reports = {role: [record["holdout"] for record in records[role].values()] for role in ROLES}
    if reports["baseline"][0]["combinations"] != reports["model"][0]["combinations"]:
        raise ValueError("the two experiments hold out different combinations")
    per = {}
    for combination in reports["baseline"][0]["combinations"]:
        rows = {role: [r["per_combination"][combination] for r in reports[role]] for role in ROLES}
        per[combination] = {
            "positions": sum(row["positions"] for row in rows["baseline"]),
            "baseline_correct": sum(row["correct"] for row in rows["baseline"]),
            "model_correct": sum(row["correct"] for row in rows["model"]),
        }
    return {
        "words_per_seed": reports["baseline"][0]["words"],
        "summary": {role: aggregate_holdout(reports[role]) for role in ROLES},
        "per_combination_summed_over_seeds": per,
    }


def show(entry: dict) -> str:
    # Input: a spread; Output: "mean ± std" in percent
    return f"{cli.show(entry['mean'])} ± {100 * entry['std']:5.2f}"


def print_summary(report: dict) -> None:
    # Input: the report; Output: nothing, the main tables are printed (numbers only)
    names = {role: report[role] for role in ROLES}
    total = report["pooled"]
    seeds = len(report["seeds"])
    print(f"\n{names['model']} against {names['baseline']} on {report['split']}, ")
    print(f"{report['words']} words, seeds {report['seeds']} paired, counts summed over seeds")
    for key in ("both_exact", "only_baseline_exact", "only_model_exact", "neither_exact"):
        print(f"  {key:32s}{total[key]:7d}  ({100 * total[key] / total['words']:5.2f} %)")
    same = total["neither_exact_same_prediction"]
    print(f"  {'  of which the same wrong word':32s}{same:7d}")
    print(
        f"\n{'what the other model wrote':28s}{'lost by the model':>20s}"
        f"{'gained by the model':>22s}"
    )
    for name in OUTCOMES[1:]:
        print(f"  {name:26s}{total['lost'][name]:20d}{total['gained'][name]:22d}")
    stable_counts = report["stable"]
    print(
        f"\nwords every {names['baseline']} seed reads and no {names['model']} seed reads: "
        f"{stable_counts['lost_in_every_seed']}; the reverse: "
        f"{stable_counts['gained_in_every_seed']} (of {report['words']}, {seeds} seeds each)"
    )
    der = report["der_on_intersection"]
    print(
        f"DER on the words both get base-correct: {names['baseline']} {show(der['baseline'])}, "
        f"{names['model']} {show(der['model'])}"
    )
    for title, table in report["groups"].items():
        print(f"\n{title}: word accuracy and DER in %, mean ± std over seeds")
        for group, row in table.items():
            cells = "".join(
                f"  {show(row[role]['word_accuracy'])} / {show(row[role]['der'])}" for role in ROLES
            )
            print(f"  {group:16s}{row['words']:6d} words{cells}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", required=True, help="experiment id of the reference model")
    parser.add_argument("--model", required=True, help="experiment id of the model compared")
    parser.add_argument(
        "--results",
        nargs="+",
        default=[str(cli.REPO / "results")],
        help="results folders (metrics/ and predictions/ inside); glob patterns allowed",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--lmdb", type=Path, default=None, help="default: data/lmdb/<split>")
    parser.add_argument("--lmdb-train", type=Path, default=cli.DEFAULT_LMDB / "train")
    parser.add_argument("--charset", type=Path, default=cli.DEFAULT_CHARSET)
    parser.add_argument("--max-label-length", type=int, default=25)
    parser.add_argument(
        "--rarity-bounds",
        type=int,
        nargs="+",
        default=[100, 1000],
        help="train occurrences that separate the rarity bands (default: 100 1000)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=cli.REPO / "results" / "analysis",
        help="folder of the JSON file",
    )
    parser.add_argument(
        "--examples-out",
        type=Path,
        default=cli.REPO / "data" / "interim" / "analysis",
        help="folder of the example file; it holds references and must be under data/",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace files that already exist")
    parser.add_argument(
        "--frozen-test-run",
        action="store_true",
        help="required with --split test: the configuration is frozen and the test run is done",
    )
    args = parser.parse_args(argv)

    split, seeds = args.split, list(args.seeds)
    names = {"baseline": args.baseline, "model": args.model}
    if names["baseline"] == names["model"]:
        raise ValueError("--baseline and --model name the same experiment")
    if split == "test" and not args.frozen_test_run:
        raise ValueError(
            "the test split is read once, after the configuration is frozen: "
            "pass --frozen-test-run when its predictions exist"
        )
    bands = rarity_bands(args.rarity_bounds)
    stem = f"{names['model']}_vs_{names['baseline']}_{split}"
    report_path = args.out / f"{stem}.json"
    examples_path = check_inside(args.examples_out, cli.REPO / "data") / f"{stem}_examples.csv"
    cli.refuse_existing([report_path, examples_path], args.overwrite)

    folders = result_folders(args.results)
    charset = ordered_charset(args.charset)
    lmdb_dir = find_lmdb(cli.DEFAULT_LMDB / split if args.lmdb is None else args.lmdb)
    indices, references = kept_labels(lmdb_dir, charset, args.max_label_length)
    print(f"{split}: {len(references)} words kept by the dataset's rule")

    predictions: dict[str, dict[int, list[str]]] = {role: {} for role in ROLES}
    records: dict[str, dict[int, dict]] = {role: {} for role in ROLES}
    sources: dict[str, dict[int, dict]] = {role: {} for role in ROLES}
    for role in ROLES:
        for seed in seeds:
            name = names[role]
            csv_path = find_one(folders, lambda f, n=name, s=seed: predictions_path(f, n, s, split))
            json_path = find_one(
                folders, lambda f, n=name, s=seed: metrics_path(f, n, f"seed{s}", split)
            )
            found = read_predictions(csv_path)
            if list(found) != indices:
                raise ValueError(
                    f"{csv_path.name} lists {len(found)} LMDB indices that are not the "
                    f"{len(indices)} the dataset's rule keeps in {lmdb_dir}"
                )
            record = json.loads(json_path.read_text(encoding="utf-8"))
            if not reproduces(evaluate(list(found.values()), references), record["metrics"]):
                raise ValueError(
                    f"{csv_path.name} scored again does not give the numbers of {json_path.name}"
                )
            predictions[role][seed] = list(found.values())
            records[role][seed] = record
            sources[role][seed] = {
                "predictions": csv_path.name,
                "metrics": json_path.name,
                "checkpoint": record.get("checkpoint"),
            }
    print(
        f"{len(seeds) * 2} prediction files scored again: every one gives the numbers of its "
        "metric file"
    )

    scores = {
        role: {seed: score_words(predictions[role][seed], references) for seed in seeds}
        for role in ROLES
    }
    per_seed = {}
    intersection = {role: [] for role in ROLES}
    for seed in seeds:
        per_seed[str(seed)] = transitions(scores["baseline"][seed], scores["model"][seed])
        common = der_on_intersection({role: predictions[role][seed] for role in ROLES}, references)
        per_seed[str(seed)]["intersection_words"] = common["intersection_words"]
        for role in ROLES:
            intersection[role].append(common["models"][role])
    exact = {
        role: [[score.exact for score in scores[role][seed]] for seed in seeds] for role in ROLES
    }
    stable_words = stable(exact["baseline"], exact["model"])

    train_indices, train_labels = kept_labels(
        find_lmdb(args.lmdb_train), charset, args.max_label_length
    )
    train_counts = combination_counts(train_labels, charset)
    types = [word_type(reference) for reference in references]
    rarities = [rarity(reference, train_counts, args.rarity_bounds) for reference in references]
    groups = {}
    for title, order, labels in (("word_type", WORD_TYPES, types), ("rarity", bands, rarities)):
        groups[title] = group_table(
            order,
            {
                role: [by_group(predictions[role][seed], references, labels) for seed in seeds]
                for role in ROLES
            },
        )

    report = {
        "baseline": names["baseline"],
        "model": names["model"],
        "split": split,
        "seeds": seeds,
        "words": len(references),
        "pairing": "seed by seed; counts under 'pooled' are summed over the seeds",
        "sources": {names[role]: sources[role] for role in ROLES},
        "stored_metrics_reproduced": True,
        "per_seed": per_seed,
        "pooled": pooled(list(per_seed.values())),
        "stable": {key: value for key, value in stable_words.items() if "positions" not in key},
        "der_on_intersection": {
            role: spread([entry["der"] for entry in intersection[role]]) for role in ROLES
        },
        "groups": groups,
        "rarity_rule": {
            "bounds": list(args.rarity_bounds),
            "what": "train occurrences of the word's rarest diacritic combination",
            "train_words": len(train_indices),
        },
    }
    for role in ROLES:
        seeded = list(records[role].values())
        if all("three_head_diagnostics" in record for record in seeded):
            report.setdefault("three_head_diagnostics", {})[names[role]] = {
                "positions": seeded[0]["three_head_diagnostics"]["positions"],
                **rates([record["three_head_diagnostics"] for record in seeded], DIAGNOSTIC_KEYS),
            }
    held = holdout_comparison(records)
    if held is not None:
        report["holdout"] = held

    write_json(report_path, report)
    rows = example_rows(
        "lost",
        stable_words["lost_positions"],
        indices,
        references,
        scores["baseline"],
        scores["model"],
    ) + example_rows(
        "gained",
        stable_words["gained_positions"],
        indices,
        references,
        scores["baseline"],
        scores["model"],
    )
    examples_path.parent.mkdir(parents=True, exist_ok=True)
    with examples_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0]) if rows else ["kind", "lmdb_index", "reference"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print_summary(report)
    print(f"\nwrote {report_path}")
    print(f"wrote {len(rows)} example words (with references, keep under data/) to {examples_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
