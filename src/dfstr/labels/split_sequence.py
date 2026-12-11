"""The split-sequence representation of the E0b baseline. PARSeq itself is unchanged: only the
labels differ. Every character is written as its base code point followed by its combining marks
(Unicode NFD), so a modifier and a tone are tokens of their own, placed right after the letter
they belong to. One character then takes up to three decoding steps instead of one.
"""

from __future__ import annotations

import unicodedata

from dfstr.labels.orthography import MODIFIER_MARKS, TONE_MARKS


def split_text(text: str) -> str:
    # Input: an NFC label; Output: the same label as base letters and separate combining marks
    return unicodedata.normalize("NFD", text)


def split_charset(charset: str) -> str:
    # Input: the NFC charset; Output: the code points its characters split into, first seen first
    # How: every character must compose back to itself, and every mark must be one the
    #      orthography tables know, or compose_split() below could not classify it
    seen: dict[str, None] = {}
    for char in charset:
        parts = split_text(char)
        if unicodedata.normalize("NFC", parts) != char:
            raise ValueError(f"U+{ord(char):04X} does not survive the NFD round trip")
        for part in parts:
            known = part in TONE_MARKS or part in MODIFIER_MARKS
            if unicodedata.combining(part) and not known:
                raise ValueError(f"U+{ord(char):04X} carries the unknown mark U+{ord(part):04X}")
            seen.setdefault(part)
    return "".join(seen)


def split_expansion(charset: str) -> int:
    # Input: the NFC charset; Output: the most code points one of its characters splits into
    return max(len(split_text(char)) for char in charset)


def compose_split(text: str) -> tuple[str, int]:
    # Input: a token string decoded by the split-sequence model (base letters and marks)
    # Output: the NFC string it stands for, and the number of marks that had to be dropped
    # How: a letter takes at most one modifier and one tone. A mark with no letter before it, and
    #      a second mark of a kind its letter already carries, cannot be attached: it is dropped
    #      and counted, the first mark of each kind is kept. Nothing else is touched: a mark on a
    #      letter that does not take it (a breve on "o") stays and is scored as the error it is.
    # Why: the frozen metric code (dfstr.evaluation.components.units) raises on a unit with two
    #      tones or two modifiers, so such a prediction could not be scored at all.
    kept: list[str] = []
    has_letter = has_modifier = has_tone = False
    dropped = 0
    for char in text:
        if not unicodedata.combining(char):
            kept.append(char)
            has_letter, has_modifier, has_tone = True, False, False
        elif not has_letter or (char in MODIFIER_MARKS and has_modifier):
            dropped += 1
        elif char in TONE_MARKS and has_tone:
            dropped += 1
        else:
            kept.append(char)
            has_modifier = has_modifier or char in MODIFIER_MARKS
            has_tone = has_tone or char in TONE_MARKS
    return unicodedata.normalize("NFC", "".join(kept)), dropped


def recompose(predictions: list[str], references: list[str]) -> tuple[list[str], list[str], list]:
    # Input: token strings of the split-sequence model and the split labels they answer
    # Output: both as NFC strings for the frozen metrics, plus the dropped-mark count of each
    #         prediction (0 for a prediction compose_split() did not have to change)
    composed = [compose_split(text) for text in predictions]
    return (
        [text for text, _ in composed],
        [unicodedata.normalize("NFC", text) for text in references],
        [dropped for _, dropped in composed],
    )
