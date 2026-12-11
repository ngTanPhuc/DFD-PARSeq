"""Tests for the model-side split of a character into base letter, modifier and tone."""

from __future__ import annotations

import pytest

from dfstr.evaluation.components import units
from dfstr.labels.decomposition import (
    MODIFIER_CLASSES,
    STROKE,
    TONE_CLASSES,
    ComponentVocab,
    compose_char,
    decompose_char,
)
from dfstr.labels.orthography import NONE, STROKE_BASES


def test_every_charset_character_round_trips(charset_228: str) -> None:
    for char in charset_228:
        assert compose_char(*decompose_char(char)) == char, f"U+{ord(char):04X}"


def test_model_side_agrees_with_metric_side(charset_228: str) -> None:
    # The two decompositions are written separately on purpose; they must still agree.
    for char in charset_228:
        (unit,) = units(char)
        if unit.other:
            expected = (char, NONE, NONE)
        elif char in STROKE_BASES:
            expected = (STROKE_BASES[char], STROKE, NONE)
        else:
            expected = (unit.base, unit.modifier, unit.tone)
        assert decompose_char(char) == expected, f"U+{ord(char):04X}"


def test_head_sizes_are_five_modifiers_and_six_tones() -> None:
    assert len(MODIFIER_CLASSES) == 5 and MODIFIER_CLASSES[0] == NONE
    assert len(TONE_CLASSES) == 6 and TONE_CLASSES[0] == NONE
    assert MODIFIER_CLASSES[-1] == STROKE


@pytest.mark.parametrize(
    ("char", "expected"),
    [
        ("ệ", ("e", "circumflex", "nang")),  # ệ
        ("Ẵ", ("A", "breve", "nga")),  # Ẵ
        ("ư", ("u", "horn", NONE)),  # ư
        ("á", ("a", NONE, "sac")),  # á
        ("đ", ("d", STROKE, NONE)),  # đ
        ("Đ", ("D", STROKE, NONE)),  # Đ
        ("a", ("a", NONE, NONE)),
        ("7", ("7", NONE, NONE)),
        ("#", ("#", NONE, NONE)),
    ],
)
def test_decompose_char(char: str, expected: tuple[str, str, str]) -> None:
    assert decompose_char(char) == expected


def test_character_with_a_foreign_mark_stays_whole() -> None:
    assert decompose_char("ü") == ("ü", NONE, NONE)  # ü: diaeresis is no Vietnamese mark
    assert decompose_char("ç") == ("ç", NONE, NONE)  # ç: neither is the cedilla


def test_decompose_char_rejects_a_string() -> None:
    with pytest.raises(ValueError, match="one character"):
        decompose_char("ab")


@pytest.mark.parametrize(
    ("base", "modifier", "tone"),
    [
        ("a", "umlaut", NONE),  # unknown modifier name
        ("a", NONE, "rising"),  # unknown tone name
        ("b", STROKE, NONE),  # only d takes the stroke
        ("b", "circumflex", NONE),  # no such single character
    ],
)
def test_compose_char_rejects_what_is_not_a_character(base: str, modifier: str, tone: str) -> None:
    with pytest.raises(ValueError):
        compose_char(base, modifier, tone)


def test_vocab_gives_one_distinct_triple_per_character(charset_228: str) -> None:
    vocab = ComponentVocab.from_charset(charset_228)
    assert len(vocab.triples) == 228 and len(set(vocab.triples)) == 228
    for char, (base, modifier, tone) in zip(charset_228, vocab.triples, strict=True):
        assert (vocab.bases[base], MODIFIER_CLASSES[modifier], TONE_CLASSES[tone]) == (
            decompose_char(char)
        )
    assert len(vocab.bases) == len(set(vocab.bases)) < 228


def test_vocab_rejects_a_duplicate_character() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ComponentVocab.from_charset("aba")
