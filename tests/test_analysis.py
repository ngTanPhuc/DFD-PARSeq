"""The word-by-word comparison of two experiments (dfstr.experiments.analysis). Synthetic words."""

from __future__ import annotations

from pathlib import Path

import lmdb
import pytest
from conftest import nfc_words

from dfstr.data.datasets import kept_labels
from dfstr.data.holdout import combination_counts
from dfstr.evaluation.metrics import evaluate, score_words
from dfstr.experiments.analysis import (
    BASE_ERROR,
    EXACT,
    OUTCOMES,
    PLACEMENT_ONLY,
    by_group,
    check_inside,
    example_rows,
    outcome,
    pooled,
    rarity,
    rarity_bands,
    read_predictions,
    stable,
    transitions,
    word_type,
)
from dfstr.experiments.scoring import write_predictions

REFERENCES = nfc_words("bán bàn hoà đi máy abc")
BASELINE = nfc_words("bán bàn hòa di máy abd")
MODEL = nfc_words("bàn bàn hoà đi may abd")


def test_outcome_names_every_kind_of_prediction() -> None:
    references = nfc_words("bán bán hoà bán bán đi")
    predictions = nfc_words("bán ban hòa bàn bắn di")
    found = [outcome(score) for score in score_words(predictions, references)]
    assert found == [
        EXACT,
        "tone_missing",
        PLACEMENT_ONLY,
        "tone_wrong",
        "modifier_wrong",
        "d_stroke",
    ]
    assert outcome(score_words(["bánh"], ["bán"])[0]) == BASE_ERROR
    assert set(found) <= set(OUTCOMES)


def test_transitions_count_words_lost_and_gained() -> None:
    table = transitions(score_words(BASELINE, REFERENCES), score_words(MODEL, REFERENCES))
    assert table["words"] == 6
    # bàn is read by both; bán and máy only by the baseline; hoà and đi only by the model;
    # abc by neither, and both write the same wrong word.
    assert (table["both_exact"], table["only_baseline_exact"]) == (1, 2)
    assert (table["only_model_exact"], table["neither_exact"]) == (2, 1)
    assert table["neither_exact_same_prediction"] == 1
    assert table["lost"]["tone_wrong"] == 1 and table["lost"]["tone_missing"] == 1
    assert table["gained"][PLACEMENT_ONLY] == 1 and table["gained"]["d_stroke"] == 1
    assert sum(table["lost"].values()) == table["only_baseline_exact"]
    assert sum(table["gained"].values()) == table["only_model_exact"]
    assert sum(table["outcomes"]["model"].values()) == table["words"]
    assert table["outcomes"]["baseline"][EXACT] == 3


def test_transitions_refuse_words_that_do_not_line_up() -> None:
    baseline = score_words(BASELINE, REFERENCES)
    with pytest.raises(ValueError, match="5 model words"):
        transitions(baseline, score_words(MODEL[:5], REFERENCES[:5]))
    other = [*REFERENCES[:5], "abd"]
    with pytest.raises(ValueError, match="different references"):
        transitions(baseline, score_words(MODEL, other))


def test_pooled_sums_the_counts_of_every_seed() -> None:
    table = transitions(score_words(BASELINE, REFERENCES), score_words(MODEL, REFERENCES))
    total = pooled([table, table, table])
    assert total["words"] == 18
    assert total["lost"]["tone_wrong"] == 3
    assert total["outcomes"]["model"] == {
        name: 3 * count for name, count in table["outcomes"]["model"].items()
    }


def test_stable_counts_words_every_seed_agrees_on() -> None:
    baseline = [[True, True, False, False], [True, False, False, True]]
    model = [[False, True, True, False], [False, True, True, False]]
    found = stable(baseline, model)
    assert (found["lost_in_every_seed"], found["gained_in_every_seed"]) == (1, 1)
    assert (found["lost_positions"], found["gained_positions"]) == ([0], [2])
    with pytest.raises(ValueError, match="same words"):
        stable(baseline, [[True], [False]])


def test_word_type_splits_accented_plain_and_other() -> None:
    words = nfc_words("bán đi hoà abc Abc a1 12 a-b")
    assert [word_type(word) for word in words] == [
        "accented",
        "accented",
        "accented",
        "plain_letters",
        "plain_letters",
        "other",
        "other",
        "other",
    ]


def test_rarity_is_the_band_of_the_rarest_combination(charset_228: str) -> None:
    train = nfc_words("bán " * 5 + "bàn " * 2 + "đi")
    counts = combination_counts(train, charset_228)
    assert rarity_bands((2, 5)) == ("below_2", "2_to_4", "from_5")
    assert rarity("bán", counts, (2, 5)) == "from_5"
    assert rarity("BÀN", counts, (2, 5)) == "2_to_4"
    # one rare combination puts the whole word in the rare band; a combination never seen in
    # train counts as 0
    assert rarity(nfc_words("đán")[0], counts, (2, 5)) == "below_2"
    assert rarity(nfc_words("bạn")[0], counts, (2, 5)) == "below_2"
    assert rarity("abc", counts, (2, 5)) is None
    with pytest.raises(ValueError, match="ascending"):
        rarity_bands((5, 2))


def test_by_group_scores_each_group_with_the_frozen_metrics() -> None:
    groups = [word_type(word) for word in REFERENCES]
    found = by_group(MODEL, REFERENCES, groups)
    assert found["accented"]["words"] == 5 and found["plain_letters"]["words"] == 1
    accented = evaluate(MODEL[:5], REFERENCES[:5])
    assert found["accented"]["der"] == accented["der"]
    assert found["accented"]["word_accuracy"] == accented["word_accuracy"]
    assert found["plain_letters"]["word_accuracy"] == 0.0
    skipped = by_group(MODEL, REFERENCES, [None, *groups[1:]])
    assert skipped["accented"]["words"] == 4
    with pytest.raises(ValueError, match="not aligned"):
        by_group(MODEL, REFERENCES, groups[:3])


def test_example_rows_carry_every_seeds_prediction() -> None:
    baseline = {42: score_words(BASELINE, REFERENCES), 43: score_words(BASELINE, REFERENCES)}
    model = {42: score_words(MODEL, REFERENCES)}
    rows = example_rows("lost", [0, 4], [11, 12, 13, 14, 15, 16], REFERENCES, baseline, model)
    assert [row["lmdb_index"] for row in rows] == [11, 15]
    assert rows[0]["reference"] == REFERENCES[0] and rows[0]["kind"] == "lost"
    assert rows[0]["baseline_seed43"] == BASELINE[0] and rows[0]["model_seed42"] == MODEL[0]
    assert rows[0]["baseline_seed42_outcome"] == EXACT
    assert rows[0]["model_seed42_outcome"] == "tone_wrong"


def test_files_with_references_stay_inside_data(tmp_path: Path) -> None:
    data = tmp_path / "data"
    assert check_inside(data / "interim" / "analysis", data) == (data / "interim" / "analysis")
    with pytest.raises(ValueError, match="must be inside"):
        check_inside(tmp_path / "results" / "analysis", data)
    with pytest.raises(ValueError, match="must be inside"):
        check_inside(data / ".." / "results", data)


def test_read_predictions_gives_text_by_lmdb_index(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    write_predictions(path, [1, 2, 4], ["bán", "", "a,b"], {"dropped_marks": [0, 1, 0]})
    assert read_predictions(path) == {1: "bán", 2: "", 4: "a,b"}
    twice = tmp_path / "twice.csv"
    write_predictions(twice, [1, 1], ["a", "b"])
    with pytest.raises(ValueError, match="more than once"):
        read_predictions(twice)
    other = tmp_path / "other.csv"
    other.write_text("crop_id,text\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a prediction file"):
        read_predictions(other)


def write_labels(path: Path, labels: list[str], samples: int | None = None) -> None:
    # Input: a folder and labels; Output: an LMDB store with those labels and no image
    env = lmdb.open(str(path), map_size=2**20)
    with env.begin(write=True) as txn:
        for number, label in enumerate(labels, start=1):
            txn.put(f"label-{number:09d}".encode(), label.encode())
        txn.put(b"num-samples", str(len(labels) if samples is None else samples).encode())
    env.close()


def test_kept_labels_selects_samples_by_the_datasets_rule(tmp_path: Path, charset_228: str) -> None:
    labels = [*nfc_words("bán hoà"), "a b", "x中y", "中", "abcdef", "a b c d e"]
    write_labels(tmp_path / "store", labels)
    # whitespace goes before the length is measured; a character outside the charset goes
    # after it; a label with nothing left and a label that is too long are dropped
    indices, kept = kept_labels(str(tmp_path / "store"), charset_228, 5)
    assert indices == [1, 2, 3, 4, 7]
    assert kept == [labels[0], labels[1], "ab", "xy", "abcde"]
    write_labels(tmp_path / "short", labels[:2], samples=3)
    with pytest.raises(ValueError, match="no label for index 3"):
        kept_labels(str(tmp_path / "short"), charset_228, 5)
