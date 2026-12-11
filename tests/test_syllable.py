"""Tests for the rule-based validity of a written Vietnamese syllable (hand-written words only)."""

from __future__ import annotations

import unicodedata

import pytest
from conftest import nfc_words

from dfstr.labels.syllable import (
    invalid_runs,
    is_judged,
    letter_runs,
    split_tones,
    syllable_fault,
    tone_positions,
)

VALID_WORDS = nfc_words(
    "việt đường nguyễn phở nghĩa "
    "khoẻ khỏe hoà hòa thuỷ thủy quả quốc "
    "quyết già gì giếng giữa người "
    "rượu cứu muốn tuổi hiểu "
    "yêu chuyển khuỷu huế thuở luật "
    "hoặc ngoài huỳnh quýt của kìa núi "
    "được một các thích ấy uống "
    "ý kỹ Đà ĐƯỜNG ếch giỏi xuân đi"
)

INVALID_WORDS = {
    "đưòng": "shape",  # ư followed by a plain o
    "đuờng": "shape",  # plain u followed by ơ before ng
    "đừơng": "tone_position",  # tone on the ư of ươ
    "qủa": "tone_position",  # tone on the u of the onset qu
    "tòan": "tone_position",  # tone on the o of oa before a coda
    "viềc": "stop_tone",  # huyền before a stop coda
    "đươc": "stop_tone",  # no tone before a stop coda
    "mổt": "stop_tone",
    "thùỷ": "tone_count",
}


@pytest.mark.parametrize("word", VALID_WORDS)
def test_valid_syllables_are_judged_and_accepted(word: str) -> None:
    assert is_judged(word)
    assert syllable_fault(word) is None
    assert invalid_runs(word) == []


@pytest.mark.parametrize(("word", "fault"), list(INVALID_WORDS.items()))
def test_invalid_syllables_are_rejected_with_their_fault(word: str, fault: str) -> None:
    word = unicodedata.normalize("NFC", word)
    assert syllable_fault(word) == fault
    assert invalid_runs(word) == [(0, len(word))]


@pytest.mark.parametrize("word", ["the", "shop", "123", "ĐT", "BĐS", "15.000đ", "Đ", "TPHCM"])
def test_words_outside_the_rules_are_never_called_invalid(word: str) -> None:
    assert invalid_runs(unicodedata.normalize("NFC", word)) == []


def test_a_syllable_between_symbols_is_found() -> None:
    assert invalid_runs(unicodedata.normalize("NFC", "(đưòng)")) == [(1, 6)]


def test_letter_runs_split_at_digits_and_symbols() -> None:
    assert letter_runs("ab-cd12e") == [(0, 2), (3, 5), (7, 8)]
    assert letter_runs("123") == []


def test_split_tones_keeps_modifiers_and_reports_tone_positions() -> None:
    text, tones = split_tones(unicodedata.normalize("NFC", "ĐƯỜNG"))
    assert text == unicodedata.normalize("NFC", "đương")
    assert tones == [(2, "huyen")]


@pytest.mark.parametrize(
    ("rime", "positions"),
    [
        ("a", {0}),
        ("oan", {1}),  # last vowel before a consonant coda
        ("ai", {0}),  # first of two vowels in an open syllable
        ("oai", {1}),  # middle of three
        ("oa", {0, 1}),  # both conventions
        ("uy", {0, 1}),
        ("ươi", {1}),  # the last vowel that carries a modifier
        ("uyên", {2}),
    ],
)
def test_tone_positions(rime: str, positions: set[int]) -> None:
    assert tone_positions(unicodedata.normalize("NFC", rime)) == positions
