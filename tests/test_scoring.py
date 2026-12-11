"""Tests for the result files and the per-seed summaries, on hand-written words only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from conftest import nfc_words

from dfstr.evaluation.metrics import evaluate
from dfstr.experiments.scoring import (
    AGGREGATED_KEYS,
    aggregate,
    aggregate_holdout,
    holdout_report,
    metrics_path,
    predictions_path,
    run_info_path,
    split_sequence_report,
    spread,
    write_json,
    write_predictions,
)

(E_NGA,) = nfc_words("ẽ")


def test_spread_leaves_a_missing_value_out_of_the_mean() -> None:
    assert spread([0.5, None, 0.7]) == {
        "values": [0.5, None, 0.7],
        "mean": pytest.approx(0.6),
        "std": pytest.approx(0.1414213562),
        "n_used": 2,
    }
    assert spread([0.5])["std"] == 0.0
    assert spread([None]) == {"values": [None], "mean": None, "std": 0.0, "n_used": 0}


def test_aggregate_averages_the_frozen_metrics_over_seeds() -> None:
    words = nfc_words("việt nam hoà")
    records = [
        {"experiment": "E2", "seed": 42, "metrics": evaluate(words, words)},
        {"experiment": "E2", "seed": 43, "metrics": evaluate(nfc_words("viêt nam hoà"), words)},
    ]
    summary = aggregate(records)
    assert (summary["experiment"], summary["seeds"], summary["n"]) == ("E2", [42, 43], 2)
    assert set(summary["metrics"]) == set(AGGREGATED_KEYS)
    assert summary["metrics"]["word_accuracy"]["values"] == [1.0, pytest.approx(2 / 3)]
    assert summary["metrics"]["word_accuracy"]["mean"] == pytest.approx(5 / 6)
    assert summary["metrics"]["der"]["values"] == [0.0, pytest.approx(1 / 3)]


def test_holdout_report_counts_held_out_characters() -> None:
    # One held-out character read right, one read wrong in a word with the right base letters,
    # one in a word with a wrong base letter; "hoà" for "hòa" is right for the diacritic
    # metrics only.
    report = holdout_report(nfc_words("mẽ ME nẽ đo hoà"), nfc_words("mẽ MẼ mẽ đo hòa"), (E_NGA,))
    counts = {
        "words": 3,
        "other_words": 2,
        "positions": 3,
        "positions_scored": 2,
        "positions_correct": 1,
        "predictions_writing_one": 2,
    }
    assert {key: report[key] for key in counts} == counts
    assert report["recall"] == pytest.approx(1 / 3)
    assert report["accuracy_when_base_correct"] == 0.5
    assert report["metrics"]["word_accuracy"] == pytest.approx(1 / 3)
    assert report["other_metrics"]["word_accuracy"] == 0.5
    assert report["other_metrics"]["der"] == 0
    assert report["per_combination"] == {E_NGA: {"positions": 3, "scored": 2, "correct": 1}}


def test_holdout_report_has_no_rate_for_an_empty_group() -> None:
    empty = holdout_report(["me"], ["me"], (E_NGA,))
    assert empty["metrics"] is None and empty["recall"] is None
    assert empty["accuracy_when_base_correct"] is None
    full = holdout_report(nfc_words("mẽ"), nfc_words("mẽ"), (E_NGA,))
    assert full["other_metrics"] is None and full["recall"] == 1.0
    summary = aggregate_holdout([full, empty])
    assert summary["held_out_char_recall"]["n_used"] == 1
    assert summary["held_out_char_recall"]["mean"] == 1.0
    assert summary["other_word_accuracy"]["values"] == [None, 1.0]


def test_split_sequence_report_counts_predictions_saved_by_dropping_a_mark() -> None:
    words = nfc_words("việt nam hoà")
    report = split_sequence_report(nfc_words("việt nam hòa"), words, [1, 0, 2])
    assert report == {
        "predictions_with_dropped_marks": 2,
        "of_which_exact_after_dropping": 1,
        "dropped_marks": 3,
    }


def test_file_names_follow_the_notebooks(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics"
    assert metrics_path(tmp_path, "E2", "seed42", "validation") == (
        metrics / "E2_seed42_validation.json"
    )
    assert metrics_path(tmp_path, "E2", "aggregate", "validation", "last") == (
        metrics / "E2_aggregate_validation_last.json"
    )
    assert metrics_path(tmp_path, "E6", "beta_sweep", "validation") == (
        metrics / "E6_beta_sweep_validation.json"
    )
    assert metrics_path(tmp_path, "E2", "seed42", "test") == metrics / "E2_seed42_test.json"
    assert run_info_path(tmp_path, "E2").name == "E2_run_info.json"
    assert predictions_path(tmp_path, "E2", 42, "validation") == (
        tmp_path / "predictions" / "E2_seed42_validation.csv"
    )


def test_prediction_file_holds_index_and_text_only(tmp_path: Path) -> None:
    path = tmp_path / "predictions" / "toy.csv"
    words = nfc_words("việt nam")
    write_predictions(path, [3, 7], words, {"dropped_marks": [0, 1]})
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [
        ["lmdb_index", "prediction", "dropped_marks"],
        ["3", words[0], "0"],
        ["7", words[1], "1"],
    ]


def test_prediction_file_wants_one_prediction_per_sample(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1 predictions for 2 samples"):
        write_predictions(tmp_path / "toy.csv", [3, 7], ["a"])
    write_predictions(tmp_path / "toy.csv", [3, 7], ["a"], partial=True)  # a smoke test
    assert (tmp_path / "toy.csv").read_text(encoding="utf-8").splitlines() == [
        "lmdb_index,prediction",
        "3,a",
    ]


def test_write_json_keeps_unicode_readable(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "file.json"
    write_json(path, {"combination": E_NGA, "rate": None})
    text = path.read_text(encoding="utf-8")
    assert E_NGA in text and json.loads(text) == {"combination": E_NGA, "rate": None}
