"""Decode-only experiments (E5, E6): a finished run's checkpoints are decoded again, with the
syllable mask or the train-label dictionary. Moved here from the Kaggle notebooks on 10 Dec 2026.
- Both methods give proposals of one shape, so everything here serves both; "mask" in the names
  stands for either method and "penalty" for its alpha or beta.
- One forward pass per seed gives the model's own reading and the proposals; every penalty is
  then a cheap pass over the proposals (masked_predictions).
- The penalty to report is chosen on validation by a fixed rule (select_penalty). A test run
  takes that penalty as given: sweeping on the test split would be tuning on it.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

from dfstr.evaluation.metrics import evaluate
from dfstr.experiments.config import penalty_label
from dfstr.experiments.scoring import AGGREGATED_KEYS
from dfstr.labels.orthography import tone_normalize
from dfstr.models.syllable_mask import SyllableMask

#: Per method: the name of its penalty, of its block in the metric files, of its counter of
#: flagged letter runs, of the prediction file's last column, and the wording of the printed lines.
MASK_KINDS = {
    "syllable": {
        "strength": "alpha",
        "block": "syllable_mask",
        "flagged": "rejected_syllables",
        "column": "changed_by_mask",
        "title": "syllable mask",
        "flagged_text": "rejected syllables",
        "proposal_text": "words with a valid reading in reach",
        "off_text": "unmasked",
    },
    "dictionary": {
        "strength": "beta",
        "block": "dictionary",
        "flagged": "unknown_runs",
        "column": "changed_by_dictionary",
        "title": "train-label dictionary",
        "flagged_text": "letter runs outside the dictionary",
        "proposal_text": "words with a dictionary form in reach",
        "off_text": "model-only",
    },
}

SELECTION_RULE = "lowest mean DER with mean word accuracy >= {strength} 0; ties: smaller"


def find_source_run(folder: str | Path, experiment: str, seeds: list[int], split: str) -> dict:
    # Input: a folder that holds a finished run of `experiment` (its results/ and outputs/, at
    #        any depth), the seeds wanted, and the split about to be decoded
    # Output: per seed the best checkpoint's path and, when the run kept them, its stored
    #         metrics on that split; plus how the checkpoint was identified
    # How: the best checkpoint is the one the run's run_info file names (run_info.json in a
    #      notebook's output, <experiment>_run_info.json from scripts/train.py). File names are
    #      compared on letters and digits only, because a file host may rewrite "=" in them.
    #      Without a run_info file the highest val_accuracy in the file names decides (first
    #      epoch on ties).
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"run folder {str(folder)!r} does not exist")
    recorded: dict[int, str] = {}
    for path in sorted(root.rglob("*run_info.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("parameters", {}).get("experiment") == experiment:
            for run in info["runs"]:
                recorded[run["seed"]] = re.split(r"[\\/]", run["checkpoints"]["best"])[-1]
            break

    def canonical(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z]", "", name)

    source: dict = {"experiment": experiment, "checkpoints": {}, "stored_metrics": {}, "by": {}}
    for seed in seeds:
        folders = [
            path
            for path in sorted(root.rglob(f"{experiment}_seed{seed}"))
            if (path / "checkpoints").is_dir()
        ]
        if len(folders) != 1:
            raise ValueError(
                f"expected one {experiment}_seed{seed}/checkpoints under {str(folder)!r}, "
                f"found {len(folders)}"
            )
        files = sorted((folders[0] / "checkpoints").glob("*.ckpt"))
        if seed in recorded:
            matches = [p for p in files if canonical(p.name) == canonical(recorded[seed])]
            if len(matches) != 1:
                raise ValueError(f"seed {seed}: the run's best checkpoint is not in {folders[0]}")
            source["checkpoints"][seed] = str(matches[0])
            source["by"][seed] = "run_info.json"
        else:
            scored = []
            for path in files:
                found = re.search(r"epoch.?(\d+).*val_accuracy.?(\d+\.\d+)", path.name)
                if found:
                    scored.append((-float(found.group(2)), int(found.group(1)), str(path)))
            if not scored:
                raise ValueError(f"seed {seed}: no scored checkpoint in {folders[0]}")
            source["checkpoints"][seed] = min(scored)[2]
            source["by"][seed] = "file name (no run_info.json found)"
        stored = sorted(root.rglob(f"{experiment}_seed{seed}_{split}.json"))
        if stored:
            source["stored_metrics"][seed] = json.loads(stored[0].read_text(encoding="utf-8"))[
                "metrics"
            ]
    return source


def given_checkpoints(experiment: str, checkpoints: dict[int, str]) -> dict:
    # Input: the experiment id and seed -> checkpoint path, as typed on the command line
    # Output: the same shape find_source_run() returns, without stored metrics
    for seed, path in checkpoints.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"seed {seed}: checkpoint {path!r} does not exist")
    return {
        "experiment": experiment,
        "checkpoints": {seed: str(path) for seed, path in checkpoints.items()},
        "stored_metrics": {},
        "by": dict.fromkeys(checkpoints, "command line"),
    }


def reproduces(metrics: dict, stored: dict | None) -> bool | None:
    # Input: the model-only metrics of this decode and the ones the source run stored
    # Output: whether the word counts agree; None when there is nothing comparable
    # How: comparable only over the same words: a smoke test decodes the first batches alone
    if stored is None or stored["words"] != metrics["words"]:
        return None
    keys = ("words", "exact_words", "diacritic_errors", "base_correct_words")
    return all(metrics[key] == stored[key] for key in keys)


def masked_predictions(decoded: dict, penalty: float) -> list[str]:
    # Input: decode_with_mask()'s result and a penalty; Output: the predictions under that mask
    return [
        SyllableMask.apply(word, found, penalty)
        for word, found in zip(decoded["baseline"], decoded["proposals"], strict=True)
    ]


def mask_effect(decoded: dict, predictions: list[str]) -> dict[str, int]:
    # Input: decode_with_mask()'s result and the predictions under one penalty
    # Output: how many words the mask changed, and of those how many it fixed or broke
    # How: "right" means equal to the reference after tone-placement normalization, the regime
    #      of DER; counts only
    counts = {"changed": 0, "fixed": 0, "broken": 0}
    for before, after, reference in zip(
        decoded["baseline"], predictions, decoded["references"], strict=True
    ):
        if before == after:
            continue
        target = tone_normalize(reference)
        was_right, is_right = tone_normalize(before) == target, tone_normalize(after) == target
        counts["changed"] += 1
        counts["fixed"] += is_right and not was_right
        counts["broken"] += was_right and not is_right
    return counts


def sweep_penalties(decoded: dict[int, dict], penalties: list[float]) -> dict[str, dict]:
    # Input: per seed decode_with_mask()'s result, and the penalties
    # Output: per penalty label the metrics of every seed, their mean and sample std over the
    #         seeds, and the words changed, fixed and broken summed over the seeds
    seeds = list(decoded)
    sweep: dict[str, dict] = {}
    for penalty in penalties:
        per_seed = {}
        for seed in seeds:
            predictions = masked_predictions(decoded[seed], penalty)
            per_seed[seed] = {
                "metrics": evaluate(predictions, decoded[seed]["references"]),
                "mask_effect": mask_effect(decoded[seed], predictions),
            }
        row: dict = {"per_seed": per_seed}
        for key in AGGREGATED_KEYS:
            values = [per_seed[seed]["metrics"][key] for seed in seeds]
            present = [value for value in values if value is not None]
            row[key] = statistics.mean(present) if present else None
            row[key + "_std"] = statistics.stdev(present) if len(present) > 1 else 0.0
        for key in ("changed", "fixed", "broken"):
            row[key] = sum(per_seed[seed]["mask_effect"][key] for seed in seeds)
        sweep[penalty_label(penalty)] = row
    return sweep


def select_penalty(sweep: dict[str, dict], penalties: list[float]) -> float:
    # Input: sweep_penalties()'s result and its penalties; Output: the penalty to report
    # How: lowest mean DER among the penalties whose mean word accuracy is not below the
    #      model's own (penalty 0); the smaller penalty on a tie, so the method is kept only if
    #      it earns its place
    floor = sweep[penalty_label(0.0)]["word_accuracy"]
    allowed = [p for p in penalties if sweep[penalty_label(p)]["word_accuracy"] >= floor]

    def rank(penalty: float) -> tuple[float, float]:
        der = sweep[penalty_label(penalty)]["der"]
        return (math.inf if der is None else der, penalty)

    return min(allowed, key=rank)


def masked_record(
    kind: str,
    experiment: str,
    source_experiment: str,
    split: str,
    decoded: dict,
    penalty: float,
    stamp: dict,
) -> tuple[dict, list[str]]:
    # Input: the method ("syllable" / "dictionary"), the experiment ids, the split, one seed's
    #        decode_with_mask() result, the penalty to apply, and the fields every record
    #        carries (torch_version, device)
    # Output: the metric record of that seed, in the layout of every other experiment, and the
    #         predictions it scores
    names = MASK_KINDS[kind]
    predictions = masked_predictions(decoded, penalty)
    record = {
        "experiment": experiment,
        "seed": decoded["seed"],
        "split": split,
        "checkpoint": decoded["checkpoint"],
        "checkpoint_kind": "best",
        **stamp,
        "metrics": evaluate(predictions, decoded["references"]),
        names["block"]: {
            names["strength"]: penalty_label(penalty),
            "source_experiment": source_experiment,
            names["flagged"]: decoded["flagged_runs"],
            "words_with_proposal": decoded["words_with_proposal"],
            "reproduces_source_metrics": decoded["reproduces_source_metrics"],
            **mask_effect(decoded, predictions),
        },
    }
    return record, predictions
