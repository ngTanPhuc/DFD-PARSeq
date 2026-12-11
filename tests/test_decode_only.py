"""Tests for the decode-only sweep (E5, E6) and for finding a finished run's checkpoints.

Hand-written words and empty stand-in checkpoint files only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from conftest import nfc_words

pytest.importorskip("torch")

from dfstr.evaluation.metrics import evaluate  # noqa: E402
from dfstr.experiments.decode_only import (  # noqa: E402
    MASK_KINDS,
    find_source_run,
    given_checkpoints,
    mask_effect,
    masked_predictions,
    masked_record,
    reproduces,
    select_penalty,
    sweep_penalties,
)

RIGHT, WRONG, OTHER = nfc_words("việt viêt viết")


def decoded_words(seed: int = 42) -> dict:
    # Output: what decode_with_mask() returns for four words. The model reads the first wrong
    #         and a proposal 1.5 nats behind fixes it; it reads the second right and a
    #         proposal 3 nats behind breaks it; the last two have no proposal.
    return {
        "seed": seed,
        "checkpoint": "toy.ckpt",
        "indices": [1, 2, 3, 4],
        "references": [RIGHT, RIGHT, "nam", "shop"],
        "baseline": [WRONG, RIGHT, "nam", "shap"],
        "proposals": [[(0, 4, RIGHT, 1.5)], [(0, 4, OTHER, 3.0)], [], []],
        "flagged_runs": 2,
        "words_with_proposal": 2,
        "reproduces_source_metrics": None,
    }


def test_a_proposal_is_taken_when_its_margin_is_below_the_penalty() -> None:
    decoded = decoded_words()
    assert masked_predictions(decoded, 0.0) == decoded["baseline"]
    assert masked_predictions(decoded, 2.0) == [RIGHT, RIGHT, "nam", "shap"]
    assert masked_predictions(decoded, math.inf) == [RIGHT, OTHER, "nam", "shap"]


def test_mask_effect_counts_changed_fixed_and_broken_words() -> None:
    decoded = decoded_words()
    assert mask_effect(decoded, masked_predictions(decoded, 0.0)) == {
        "changed": 0,
        "fixed": 0,
        "broken": 0,
    }
    assert mask_effect(decoded, masked_predictions(decoded, 2.0)) == {
        "changed": 1,
        "fixed": 1,
        "broken": 0,
    }
    assert mask_effect(decoded, masked_predictions(decoded, math.inf)) == {
        "changed": 2,
        "fixed": 1,
        "broken": 1,
    }


def test_sweep_and_selection_rule() -> None:
    penalties = [0.0, 2.0, 2.5, math.inf]
    sweep = sweep_penalties({42: decoded_words(42), 43: decoded_words(43)}, penalties)
    assert list(sweep) == ["0", "2", "2.5", "hard"]
    assert sweep["0"]["word_accuracy"] == 0.5 and sweep["0"]["word_accuracy_std"] == 0.0
    assert sweep["2"]["word_accuracy"] == 0.75 and sweep["2"]["fixed"] == 2
    assert sweep["hard"]["word_accuracy"] == 0.5 and sweep["hard"]["broken"] == 2
    assert sweep["2"]["per_seed"][43]["mask_effect"] == {"changed": 1, "fixed": 1, "broken": 0}
    # 2 and 2.5 fix the same word and tie on DER: the smaller one is reported.
    assert sweep["2"]["der"] == sweep["2.5"]["der"] < sweep["0"]["der"]
    assert select_penalty(sweep, penalties) == 2.0


def test_selection_keeps_the_model_alone_when_nothing_beats_it() -> None:
    def row(word_accuracy: float, der: float | None) -> dict:
        return {"word_accuracy": word_accuracy, "der": der}

    # Lower DER but lower word accuracy than the model alone: not allowed.
    sweep = {"0": row(0.80, 0.06), "1": row(0.79, 0.05), "hard": row(0.80, 0.06)}
    assert select_penalty(sweep, [0.0, 1.0, math.inf]) == 0.0
    sweep = {"0": row(0.80, 0.06), "1": row(0.81, 0.05), "hard": row(0.82, None)}
    assert select_penalty(sweep, [0.0, 1.0, math.inf]) == 1.0


@pytest.mark.parametrize("kind", ["syllable", "dictionary"])
def test_masked_record_has_the_layout_of_every_other_experiment(kind: str) -> None:
    decoded = decoded_words()
    stamp = {"torch_version": "x", "device": "cpu"}
    record, predictions = masked_record(kind, "E6", "E2", "validation", decoded, 2.0, stamp)
    names = MASK_KINDS[kind]
    assert predictions == [RIGHT, RIGHT, "nam", "shap"]
    assert record["metrics"] == evaluate(predictions, decoded["references"])
    assert (record["experiment"], record["seed"], record["split"]) == ("E6", 42, "validation")
    assert record["checkpoint_kind"] == "best" and record["device"] == "cpu"
    assert record[names["block"]] == {
        names["strength"]: "2",
        "source_experiment": "E2",
        names["flagged"]: 2,
        "words_with_proposal": 2,
        "reproduces_source_metrics": None,
        "changed": 1,
        "fixed": 1,
        "broken": 0,
    }


def test_reproduces_compares_word_counts_over_the_same_words() -> None:
    words = nfc_words("việt nam hoà")
    metrics = evaluate(words, words)
    assert reproduces(metrics, None) is None
    assert reproduces(metrics, dict(metrics)) is True
    assert reproduces(metrics, {**metrics, "exact_words": 2}) is False
    assert reproduces(metrics, {**metrics, "words": 2}) is None  # a smoke test's subset


def make_run(root: Path, experiment: str, seed: int, files: list[str]) -> Path:
    # Output: the checkpoints folder of one seed, holding empty stand-in files
    folder = root / "outputs" / f"{experiment}_seed{seed}" / "checkpoints"
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_bytes(b"")
    return folder


BEST = "epoch=7-step=1072-val_accuracy=83.2000-val_NED=95.1000.ckpt"
LATER = "epoch=9-step=1340-val_accuracy=83.2000-val_NED=95.3000.ckpt"
WORSE = "epoch=3-step=536-val_accuracy=80.0000-val_NED=94.0000.ckpt"


def test_source_run_is_read_from_its_run_info(tmp_path: Path) -> None:
    for seed in (42, 43):
        make_run(tmp_path, "E2", seed, [BEST, LATER, WORSE, "last.ckpt", "final.ckpt"])
    make_run(tmp_path, "E7_E2", 42, [BEST])  # another experiment in the same folder
    info = {
        "parameters": {"experiment": "E2"},
        "runs": [
            # A path written on another machine, with the other path separator.
            {
                "seed": 42,
                "checkpoints": {"best": "/kaggle/working/outputs/E2_seed42/checkpoints/" + LATER},
            },
            {"seed": 43, "checkpoints": {"best": "C:\\runs\\E2_seed43\\checkpoints\\" + WORSE}},
        ],
    }
    (tmp_path / "results" / "metrics").mkdir(parents=True)
    (tmp_path / "results" / "metrics" / "E2_run_info.json").write_text(json.dumps(info), "utf-8")
    stored = {"metrics": {"words": 3}}
    (tmp_path / "results" / "metrics" / "E2_seed42_validation.json").write_text(
        json.dumps(stored), "utf-8"
    )
    source = find_source_run(tmp_path, "E2", [42, 43], "validation")
    assert Path(source["checkpoints"][42]).name == LATER
    assert Path(source["checkpoints"][43]).name == WORSE
    assert source["by"] == {42: "run_info.json", 43: "run_info.json"}
    assert source["stored_metrics"] == {42: {"words": 3}}
    # The stored metrics of another split are not offered for this one.
    assert find_source_run(tmp_path, "E2", [42], "test")["stored_metrics"] == {}


def test_source_run_without_run_info_takes_the_best_file_name(tmp_path: Path) -> None:
    # A file host may rewrite "=" in file names; ties go to the earlier epoch.
    renamed = [name.replace("=", "_") for name in (BEST, LATER, WORSE)]
    make_run(tmp_path / "deep" / "er", "E2", 42, [*renamed, "last.ckpt"])
    source = find_source_run(tmp_path, "E2", [42], "validation")
    assert Path(source["checkpoints"][42]).name == renamed[0]
    assert source["by"][42] == "file name (no run_info.json found)"


def test_source_run_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_source_run(tmp_path / "missing", "E2", [42], "validation")
    with pytest.raises(ValueError, match="expected one E2_seed42/checkpoints"):
        find_source_run(tmp_path, "E2", [42], "validation")
    make_run(tmp_path, "E2", 42, ["last.ckpt"])
    with pytest.raises(ValueError, match="no scored checkpoint"):
        find_source_run(tmp_path, "E2", [42], "validation")


def test_given_checkpoints_must_exist(tmp_path: Path) -> None:
    path = tmp_path / "best.ckpt"
    path.write_bytes(b"")
    source = given_checkpoints("E2", {42: str(path)})
    assert source["checkpoints"] == {42: str(path)} and source["by"] == {42: "command line"}
    assert source["stored_metrics"] == {}
    with pytest.raises(FileNotFoundError, match="seed 43"):
        given_checkpoints("E2", {43: str(tmp_path / "missing.ckpt")})
