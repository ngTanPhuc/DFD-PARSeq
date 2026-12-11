"""Tests for the train-label dictionary rescoring (E6), on hand-written labels only."""

from __future__ import annotations

import math

import pytest
from conftest import nfc_words

pytest.importorskip("torch")

from dfstr.models.dictionary import (  # noqa: E402
    DictionaryRescorer,
    base_skeleton,
    build_dictionary,
    dictionary_key,
)

TOY_LABELS = nfc_words("Việt việt Nam, hoà hòa (đường) viết 2024")
UNKNOWN, KNOWN = nfc_words("Viêt Việt")


@pytest.fixture
def toy_dictionary() -> dict[str, int]:
    return build_dictionary(TOY_LABELS)


def test_dictionary_folds_case_and_tone_placement_and_drops_symbols(toy_dictionary) -> None:
    expected = dict(zip(nfc_words("việt nam hoà đường viết"), (2, 1, 2, 1, 1), strict=True))
    assert toy_dictionary == expected


def test_min_count_drops_rare_forms() -> None:
    assert set(build_dictionary(TOY_LABELS, min_count=2)) == set(nfc_words("việt hoà"))
    with pytest.raises(ValueError, match="min_count"):
        build_dictionary(TOY_LABELS, min_count=0)


def test_key_and_skeleton() -> None:
    (word,) = nfc_words("ĐƯỜNG")
    assert dictionary_key(word) == nfc_words("đường")[0]
    assert base_skeleton(dictionary_key(word)) == "duong"


def test_unknown_run_gets_the_best_form_with_its_base_letters(
    charset_228, fake_scores, toy_dictionary
) -> None:
    # "Viêt" is in no dictionary; "việt" is 1.5 nats behind, "viết" far behind. Case is kept.
    rescorer = DictionaryRescorer(charset_228, toy_dictionary)
    viet = nfc_words("việt")[0]
    read, proposals, unknown = rescorer.propose(fake_scores(UNKNOWN, {2: (viet[2], 1.5)}))
    assert (read, unknown) == (UNKNOWN, 1)
    assert [proposal[:3] for proposal in proposals] == [(0, 4, KNOWN)]
    assert proposals[0][3] == pytest.approx(1.5, abs=1e-3)
    for beta, expected in ((0.0, UNKNOWN), (1.0, UNKNOWN), (2.0, KNOWN)):
        assert DictionaryRescorer.apply(read, proposals, beta) == expected


@pytest.mark.parametrize(("word", "unknown_runs"), [(KNOWN, 0), ("shop", 1), ("123", 0)])
def test_words_the_dictionary_cannot_help_are_left_alone(
    charset_228, fake_scores, toy_dictionary, word: str, unknown_runs: int
) -> None:
    # A known word is never looked at; a word without a form with its base letters is left
    # alone at any beta; digits are not letters.
    rescorer = DictionaryRescorer(charset_228, toy_dictionary)
    read, proposals, unknown = rescorer.propose(fake_scores(word))
    assert proposals == [] and unknown == unknown_runs
    assert DictionaryRescorer.apply(read, proposals, math.inf) == word


def test_only_diacritics_change_and_a_far_candidate_needs_a_hard_beta(
    charset_228, fake_scores, toy_dictionary
) -> None:
    rescorer = DictionaryRescorer(charset_228, toy_dictionary)
    far, near = "(duong)", nfc_words("(đường)")[0]
    read, proposals, unknown = rescorer.propose(fake_scores(far))
    assert unknown == 1
    assert [proposal[:3] for proposal in proposals] == [(1, 6, near[1:6])]
    assert DictionaryRescorer.apply(read, proposals, 8.0) == far
    assert DictionaryRescorer.apply(read, proposals, math.inf) == near
