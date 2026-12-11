"""Tests for the split-sequence labels of the E0b baseline (base letters + separate marks)."""

from __future__ import annotations

import random
import unicodedata

import pytest

from dfstr.evaluation.components import units
from dfstr.labels.split_sequence import (
    compose_split,
    recompose,
    split_charset,
    split_expansion,
    split_text,
)

ACUTE, GRAVE, DOT, BREVE, CIRCUMFLEX, HORN = "́", "̀", "̣", "̆", "̂", "̛"


def test_every_charset_character_survives_the_split(charset_228: str) -> None:
    for char in charset_228:
        assert compose_split(split_text(char)) == (char, 0), f"U+{ord(char):04X}"


def test_split_charset_holds_base_letters_and_marks(charset_228: str) -> None:
    codes = split_charset(charset_228)
    assert len(set(codes)) == len(codes) < 228
    assert {ACUTE, GRAVE, DOT, BREVE, CIRCUMFLEX, HORN} <= set(codes)
    assert "đ" in codes  # đ has no NFD split and stays one code point
    assert split_expansion(charset_228) == 3  # a letter, a modifier and a tone


def test_split_charset_rejects_an_unknown_mark() -> None:
    with pytest.raises(ValueError, match="unknown mark"):
        split_charset("aü")  # ü carries a diaeresis


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ("a" + CIRCUMFLEX + ACUTE, ("ấ", 0)),  # one modifier and one tone: kept (ấ)
        ("u" + DOT + HORN, ("ự", 0)),  # the order of the two marks does not matter (ự)
        (ACUTE + "a", ("a", 1)),  # no letter before the mark
        ("a" + ACUTE + GRAVE, ("á", 1)),  # second tone dropped, first kept (á)
        ("a" + CIRCUMFLEX + BREVE + ACUTE, ("ấ", 1)),  # second modifier dropped
        ("o" + BREVE, ("ŏ", 0)),  # not a Vietnamese letter, but scorable: left alone
        ("đ" + ACUTE + "1", ("đ" + ACUTE + "1", 0)),  # no precomposed form: mark stays
    ],
)
def test_compose_split_keeps_the_first_mark_of_each_kind(
    tokens: str, expected: tuple[str, int]
) -> None:
    assert compose_split(tokens) == expected


def test_whatever_compose_split_returns_can_be_scored() -> None:
    # The rule exists because the frozen metric code raises on two tones or two modifiers.
    rng = random.Random(0)
    alphabet = "aouđdA1" + ACUTE + GRAVE + DOT + BREVE + CIRCUMFLEX + HORN
    for _ in range(500):
        text, _ = compose_split("".join(rng.choice(alphabet) for _ in range(8)))
        units(text)  # must not raise


def test_recompose_returns_nfc_strings_and_dropped_counts() -> None:
    word = unicodedata.normalize("NFC", "việt")  # việt
    second_tone = "vie" + DOT + CIRCUMFLEX + ACUTE + "t"  # ệ already carries a tone
    predictions, references, dropped = recompose(
        [split_text(word), second_tone], [split_text(word), split_text(word)]
    )
    assert predictions == [word, word]
    assert references == [word, word]
    assert dropped == [0, 1]
