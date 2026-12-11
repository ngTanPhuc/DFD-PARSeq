"""Tests for the soft syllable mask (E5), on hand-written words and synthetic scores."""

from __future__ import annotations

import math

import pytest
from conftest import nfc_words

pytest.importorskip("torch")

from dfstr.models.syllable_mask import SyllableMask  # noqa: E402

WRONG, RIGHT = nfc_words("đưòng đường")


def test_rejected_syllable_gets_the_best_valid_reading_and_its_margin(charset_228, fake_scores):
    mask = SyllableMask(charset_228, top_k=4)
    read, proposals, rejected = mask.propose(fake_scores(WRONG, {2: (RIGHT[2], 1.5)}))
    assert read == WRONG
    assert rejected == 1
    assert [proposal[:3] for proposal in proposals] == [(0, 5, RIGHT)]
    assert proposals[0][3] == pytest.approx(1.5, abs=1e-3)


@pytest.mark.parametrize(
    ("alpha", "expected"), [(0.0, WRONG), (1.0, WRONG), (2.0, RIGHT), (math.inf, RIGHT)]
)
def test_a_proposal_is_taken_when_its_margin_is_below_alpha(
    charset_228, fake_scores, alpha: float, expected: str
) -> None:
    mask = SyllableMask(charset_228, top_k=4)
    read, proposals, _ = mask.propose(fake_scores(WRONG, {2: (RIGHT[2], 1.5)}))
    assert SyllableMask.apply(read, proposals, alpha) == expected


def test_word_without_a_valid_reading_in_reach_is_left_alone(charset_228, fake_scores) -> None:
    # One candidate per position is the model's own reading: nothing valid can be proposed.
    read, proposals, rejected = SyllableMask(charset_228, top_k=1).propose(fake_scores(WRONG))
    assert proposals == [] and rejected == 1
    assert SyllableMask.apply(read, proposals, math.inf) == WRONG


def test_word_outside_the_rules_is_never_touched(charset_228, fake_scores) -> None:
    mask = SyllableMask(charset_228, top_k=4)
    read, proposals, rejected = mask.propose(fake_scores("shop", {2: ("ó", 0.1)}))
    assert (read, proposals, rejected) == ("shop", [], 0)


def test_only_diacritics_change(charset_228, fake_scores) -> None:
    # Another base letter is the closest runner-up at one position; the mask may not take it.
    mask = SyllableMask(charset_228, top_k=4)
    read, proposals, _ = mask.propose(fake_scores(WRONG, {2: (RIGHT[2], 1.5), 3: ("m", 0.1)}))
    assert [proposal[:3] for proposal in proposals] == [(0, 5, RIGHT)]


def test_top_k_must_be_positive(charset_228) -> None:
    with pytest.raises(ValueError, match="top_k"):
        SyllableMask(charset_228, top_k=0)
