"""From aligned predictions and references to the files under results/.
Moved here from the Kaggle notebooks on 10 Dec 2026, numbers and file layout unchanged.
- Every number comes from the frozen metric code (dfstr.evaluation.metrics); this module only
  selects which words go in, averages over seeds and writes files.
- It sits outside dfstr.evaluation on purpose. The held-out report of E7 needs the model-side
  decomposition (through dfstr.data.holdout) to find the held-out characters, and the metric
  package must not import model-side code.
- Prediction files hold the LMDB index and the predicted text, never a reference.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from dfstr.data.holdout import has_combination
from dfstr.evaluation.metrics import evaluate, score_word
from dfstr.labels.orthography import tone_normalize

#: The metrics averaged over seeds in the aggregate files.
AGGREGATED_KEYS = (
    "base_accuracy",
    "der",
    "uder",
    "word_accuracy",
    "one_minus_ned",
    "modifier_accuracy",
    "tone_accuracy",
)

#: The rows of the held-out summary (E7): name, then where the value sits in holdout_report().
HOLDOUT_KEYS = (
    ("held_out_word_accuracy", ("metrics", "word_accuracy")),
    ("held_out_der", ("metrics", "der")),
    ("held_out_uder", ("metrics", "uder")),
    ("held_out_base_accuracy", ("metrics", "base_accuracy")),
    ("held_out_char_recall", ("recall",)),
    ("held_out_char_accuracy_when_base_correct", ("accuracy_when_base_correct",)),
    ("other_word_accuracy", ("other_metrics", "word_accuracy")),
    ("other_der", ("other_metrics", "der")),
)


def spread(values: list) -> dict:
    # Input: one value per seed, None for an empty denominator
    # Output: the values with their mean and sample std over the seeds that have one
    present = [value for value in values if value is not None]
    return {
        "values": values,
        "mean": statistics.mean(present) if present else None,
        "std": statistics.stdev(present) if len(present) > 1 else 0.0,
        "n_used": len(present),
    }


def aggregate(records: list[dict]) -> dict:
    # Input: per-seed records; Output: mean and sample std per metric
    # How: a metric that is None for a seed (empty denominator) is kept in "values" but left
    #      out of the mean, and the count used is reported
    return {
        "experiment": records[0]["experiment"],
        "seeds": [record["seed"] for record in records],
        "n": len(records),
        "metrics": {
            key: spread([record["metrics"][key] for record in records]) for key in AGGREGATED_KEYS
        },
    }


def holdout_report(predictions: list[str], references: list[str], combinations) -> dict:
    # Input: aligned NFC predictions and references, and the held-out combinations (E7)
    # Output: the frozen metrics on the references that write a held-out combination and on
    #         the other references, and how the held-out characters themselves were read.
    #         Counts and rates only.
    # How: strings are compared in the tone-placement convention of the diacritic metrics.
    #      A held-out character is "scored" when its word's base letters are right
    #      (score_word): only then do the prediction's characters line up one to one with
    #      the reference's. "recall" counts every held-out character, so a word with wrong
    #      base letters counts as a miss.
    held = frozenset(combinations)
    inside = [has_combination(reference, held) for reference in references]

    def block(wanted: bool) -> dict | None:
        chosen = [index for index, flag in enumerate(inside) if flag == wanted]
        if not chosen:
            return None
        return evaluate([predictions[i] for i in chosen], [references[i] for i in chosen])

    per = {combination: {"positions": 0, "scored": 0, "correct": 0} for combination in combinations}
    for prediction, reference, flag in zip(predictions, references, inside, strict=True):
        if not flag:
            continue
        target, guess = tone_normalize(reference), tone_normalize(prediction)
        aligned = score_word(prediction, reference).base_correct and len(guess) == len(target)
        for position, char in enumerate(target):
            if char.lower() not in held:
                continue
            row = per[char.lower()]
            row["positions"] += 1
            if aligned:
                row["scored"] += 1
                row["correct"] += int(guess[position] == char)
    positions, scored, correct = (
        sum(row[key] for row in per.values()) for key in ("positions", "scored", "correct")
    )
    return {
        "combinations": list(combinations),
        "words": sum(inside),
        "metrics": block(True),
        "other_words": len(inside) - sum(inside),
        "other_metrics": block(False),
        "positions": positions,
        "positions_scored": scored,
        "positions_correct": correct,
        "recall": correct / positions if positions else None,
        "accuracy_when_base_correct": correct / scored if scored else None,
        "predictions_writing_one": sum(has_combination(p, held) for p in predictions),
        "per_combination": per,
    }


def holdout_value(report: dict, path: tuple[str, ...]):
    # Input: a holdout_report() and one HOLDOUT_KEYS path; Output: the value, None if absent
    value = report
    for key in path:
        value = None if value is None else value[key]
    return value


def aggregate_holdout(reports: list[dict]) -> dict:
    # Input: one holdout_report() per seed; Output: mean and sample std of every HOLDOUT_KEYS row
    return {
        name: spread([holdout_value(report, path) for report in reports])
        for name, path in HOLDOUT_KEYS
    }


def split_sequence_report(
    predictions: list[str], references: list[str], dropped: list[int]
) -> dict:
    # Input: recomposed predictions, references and the marks dropped per prediction (E0b)
    # Output: how often compose_split() had to drop a mark, and how many of those predictions
    #         then equal their reference: without the rule they would all count as wrong
    changed = [count > 0 for count in dropped]
    return {
        "predictions_with_dropped_marks": sum(changed),
        "of_which_exact_after_dropping": sum(
            flag and prediction == reference
            for flag, prediction, reference in zip(changed, predictions, references, strict=True)
        ),
        "dropped_marks": sum(dropped),
    }


def metrics_path(results: Path, experiment: str, name: str, split: str, kind: str = "best") -> Path:
    # Input: the results folder, the experiment id, "seed42" / "aggregate" / ..., the split and
    #        the checkpoint kind; Output: the metric file's path, as the notebooks named it
    suffix = "" if kind == "best" else f"_{kind}"
    return Path(results) / "metrics" / f"{experiment}_{name}_{split}{suffix}.json"


def run_info_path(results: Path, experiment: str) -> Path:
    # Output: the file that records how a training run was made (config, versions, checkpoints)
    # How: the name ends in run_info.json, which is what find_source_run() looks for
    return Path(results) / "metrics" / f"{experiment}_run_info.json"


def predictions_path(results: Path, experiment: str, seed: int, split: str) -> Path:
    # Output: the prediction file of one seed's best checkpoint
    return Path(results) / "predictions" / f"{experiment}_seed{seed}_{split}.csv"


def write_json(path: Path, payload: dict) -> None:
    # Input: a path and a JSON-serializable dict; Output: the file, UTF-8, readable
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_predictions(
    path: Path,
    indices: list[int],
    predictions: list[str],
    extra: dict[str, list] | None = None,
    *,
    partial: bool = False,
) -> None:
    # Input: the dataset's LMDB indices, the predictions in the same order, and further columns
    #        (name -> one value per prediction); Output: the CSV file, no reference in it
    # How: every sample must have a prediction, except in a smoke test (`partial`), which
    #      decodes the first batches only
    if not partial and len(indices) != len(predictions):
        raise ValueError(f"{len(predictions)} predictions for {len(indices)} samples")
    header = ["lmdb_index", "prediction", *(extra or {})]
    columns = [indices[: len(predictions)], predictions, *(extra or {}).values()]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(zip(*columns, strict=True))
