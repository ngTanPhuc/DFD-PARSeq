"""Model-side split of a character into (base letter, modifier, tone) and back. Decided 6 Dec 2026:
the tables come from dfstr.labels.orthography (the single source), and this code does NOT import
dfstr.evaluation, so a bug here cannot change the training targets and the score together.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from dfstr.labels.orthography import MODIFIER_MARKS, NONE, STROKE_BASES, TONE_MARKS

#: Modifier class of ``đ``/``Đ``, which NFD cannot split into ``d`` plus a mark.
STROKE = "stroke"

#: Class names of the modifier head and of the tone head; the index is the class id.
MODIFIER_CLASSES: tuple[str, ...] = (NONE, *MODIFIER_MARKS.values(), STROKE)
TONE_CLASSES: tuple[str, ...] = (NONE, *TONE_MARKS.values())

_MODIFIER_MARK = {name: mark for mark, name in MODIFIER_MARKS.items()}
_TONE_MARK = {name: mark for mark, name in TONE_MARKS.items()}
_STROKED = {base: stroked for stroked, base in STROKE_BASES.items()}


def decompose_char(char: str) -> tuple[str, str, str]:
    # Input: one NFC character; Output: (base letter, modifier name, tone name)
    # How: đ/Đ use the explicit stroke map; otherwise NFD gives the base and its marks. A
    #      character whose marks are not exactly Vietnamese modifier/tone marks stays whole, as
    #      its own base, so nothing is dropped or guessed.
    if len(char) != 1:
        raise ValueError(f"expected one character, got {char!r}")
    if char in STROKE_BASES:
        return STROKE_BASES[char], STROKE, NONE
    base, *marks = unicodedata.normalize("NFD", char)
    modifiers = [mark for mark in marks if mark in MODIFIER_MARKS]
    tones = [mark for mark in marks if mark in TONE_MARKS]
    if len(modifiers) + len(tones) != len(marks) or len(modifiers) > 1 or len(tones) > 1:
        return char, NONE, NONE
    return (
        base,
        MODIFIER_MARKS[modifiers[0]] if modifiers else NONE,
        TONE_MARKS[tones[0]] if tones else NONE,
    )


def compose_char(base: str, modifier: str, tone: str) -> str:
    # Input: a base letter with a modifier name and a tone name; Output: the one NFC character
    # How: write the marks after the base and let NFC compose them. A result longer than one
    #      code point means the combination is not a character: that is an error, not repaired.
    if modifier not in MODIFIER_CLASSES or tone not in TONE_CLASSES:
        raise ValueError(f"unknown component names: modifier={modifier!r}, tone={tone!r}")
    if modifier == STROKE:
        if base not in _STROKED:
            raise ValueError(f"{base!r} takes no stroke")
        text = _STROKED[base]
    elif modifier == NONE:
        text = base
    else:
        text = base + _MODIFIER_MARK[modifier]
    if tone != NONE:
        text += _TONE_MARK[tone]
    composed = unicodedata.normalize("NFC", text)
    if len(composed) != 1:
        raise ValueError(f"({base!r}, {modifier}, {tone}) is not a single character")
    return composed


@dataclass(frozen=True)
class ComponentVocab:
    """The component classes of one charset, in the charset's own order."""

    charset: str
    #: Base letters in order of first appearance; the index is the base id.
    bases: tuple[str, ...]
    #: One (base id, modifier class, tone class) per charset character.
    triples: tuple[tuple[int, int, int], ...]

    @classmethod
    def from_charset(cls, charset: str) -> ComponentVocab:
        # Input: the charset string, one character per position; Output: its component classes
        # How: decompose every character; two characters must never share a triple, or the
        #      three heads could not tell them apart
        if len(set(charset)) != len(charset):
            raise ValueError("charset has duplicate characters")
        bases: dict[str, int] = {}
        triples: list[tuple[int, int, int]] = []
        for char in charset:
            base, modifier, tone = decompose_char(char)
            index = bases.setdefault(base, len(bases))
            triples.append((index, MODIFIER_CLASSES.index(modifier), TONE_CLASSES.index(tone)))
        if len(set(triples)) != len(triples):
            raise ValueError("two charset characters share one (base, modifier, tone) triple")
        return cls(charset=charset, bases=tuple(bases), triples=tuple(triples))
