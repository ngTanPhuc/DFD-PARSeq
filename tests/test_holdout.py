"""Tests for the held-out combinations of E7, on hand-written labels only."""

from __future__ import annotations

import unicodedata

import pytest
from conftest import nfc_words

from dfstr.data.holdout import (
    charset_combinations,
    check_holdout,
    combination_counts,
    combination_of,
    component_support,
    has_combination,
    select_holdout,
)

E_NGA, E_NANG, A_SAC, A_HUYEN, O_HUYEN, O_SAC, D_STROKE = nfc_words("ẽ ẹ á à ò ó đ")
TOY_TRAIN = nfc_words("mẹ MẸ mẽ má mà đo đó hoà hòa me")


def test_the_charset_writes_67_combinations(charset_228: str) -> None:
    combinations = charset_combinations(charset_228)
    assert len(combinations) == len(set(combinations)) == 67
    assert all(combination == combination.lower() for combination in combinations)


@pytest.mark.parametrize(
    ("char", "expected"),
    [("Ẽ", E_NGA), (E_NGA, E_NGA), ("Đ", D_STROKE), ("e", None), ("E", None), ("7", None)],
)
def test_combination_of_folds_case(char: str, expected: str | None) -> None:
    assert combination_of(char) == expected


def test_counts_fold_case_and_tone_placement(charset_228: str) -> None:
    counts = combination_counts(TOY_TRAIN, charset_228)
    seen = {E_NANG: 2, E_NGA: 1, A_SAC: 1, A_HUYEN: 3, D_STROKE: 2, O_SAC: 1}
    assert {combination: n for combination, n in counts.items() if n} == seen
    assert counts[O_HUYEN] == 0  # "hòa" is read as "hoà"
    assert len(counts) == 67


def test_select_holdout_takes_what_is_seen_fewer_times_rarest_first(charset_228: str) -> None:
    counts = combination_counts(TOY_TRAIN, charset_228)
    held = select_holdout(counts, 2)
    assert len(held) == len(counts) - 3  # all but ẹ, à and đ
    assert set(held[-3:]) == {E_NGA, A_SAC, O_SAC}
    assert not any(counts[combination] for combination in held[:-3])


@pytest.mark.parametrize("below", [0, -1, 1.5, None])
def test_select_holdout_rejects_a_bad_threshold(below) -> None:
    with pytest.raises(ValueError, match="HOLDOUT_BELOW"):
        select_holdout({E_NGA: 1}, below)


@pytest.mark.parametrize(
    ("word", "combination", "expected"),
    [("MẼ", E_NGA, True), ("me", E_NGA, False), ("hòa", A_HUYEN, True), ("hòa", O_HUYEN, False)],
)
def test_has_combination(word: str, combination: str, expected: bool) -> None:
    word = unicodedata.normalize("NFC", word)
    assert has_combination(word, frozenset({combination})) is expected


def test_component_support_counts_every_character() -> None:
    support = component_support(nfc_words("mẽ đó"))
    assert support["tone"] == {"nga": 1, "none": 2, "sac": 1}
    assert support["modifier"] == {"none": 3, "stroke": 1}


def test_check_holdout_wants_every_mark_of_a_held_out_combination_left_in_train() -> None:
    check_holdout((A_SAC,), component_support(nfc_words("mẹ đó")))  # sắc is still seen
    left = component_support(nfc_words("mẹ má mà me"))
    for combination, name in ((E_NGA, "nga"), (D_STROKE, "stroke")):
        with pytest.raises(ValueError, match=name):
            check_holdout((combination,), left)
