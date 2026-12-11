"""Fixtures shared by the model-side tests. Synthetic data only: no dataset text or image."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

CHARSET_FILE = Path(__file__).resolve().parents[1] / "configs" / "charset" / "baseline.txt"


def nfc_words(text: str) -> list[str]:
    # Input: hand-written words separated by spaces; Output: each word as an NFC string
    return unicodedata.normalize("NFC", text).split()


@pytest.fixture(scope="session")
def charset_228() -> str:
    # Output: the frozen charset in file order (the order fixes the model's class ids)
    # How: one character per line and a line is never stripped, space is a label character
    charset = "".join(CHARSET_FILE.read_text(encoding="utf-8").splitlines())
    assert len(charset) == 228 and len(set(charset)) == 228
    return charset


@pytest.fixture(scope="session")
def fake_scores(charset_228: str) -> Callable:
    # Output: a function building the (steps, classes) log-probabilities of one word
    torch = pytest.importorskip("torch")

    def build(word: str, runner_up: dict[int, tuple[str, float]] | None = None):
        # Input: the greedy reading wanted, and per position (character, how far behind it is)
        # Output: log-probabilities over [E] + the charset, two [E] steps after the word
        scores = torch.full((len(word) + 2, len(charset_228) + 1), -30.0)
        for position, char in enumerate(word):
            scores[position, 1 + charset_228.index(char)] = 0.0
            if runner_up and position in runner_up:
                other, gap = runner_up[position]
                scores[position, 1 + charset_228.index(other)] = -gap
        scores[len(word) :, 0] = 0.0
        return scores.log_softmax(-1)

    return build
