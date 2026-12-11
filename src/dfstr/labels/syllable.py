"""Rule-based validity of a written Vietnamese syllable, for the soft syllable mask (E5). Decided
6 Dec 2026:
- The tables below are written from the orthography (onsets, rimes, where the tone mark sits,
  which tones a stop coda takes). Nothing here is read from the dataset, so the mask is not a
  dictionary of training words (that is E6).
- When a spelling is rare but exists, it is accepted: a wrongly rejected syllable can make the
  mask damage a correct prediction, a wrongly accepted one only makes the mask do nothing.
- Both tone-placement conventions of oa / oe / uy are accepted (hòa and hoà).
- Only a run of letters that carries a Vietnamese mark (a tone, a modifier or the stroke of đ)
  and has a vowel is judged. Numbers, symbols, unaccented words (English, most abbreviations)
  and vowel-less abbreviations such as "ĐT" are never called invalid.
"""

from __future__ import annotations

import unicodedata

from dfstr.labels.orthography import NONE, TONE_MARKS

VOWEL_LETTERS = frozenset("aăâeêioôơuưy")
MARKED_VOWELS = frozenset("ăâêôơư")
STOP_CODAS = ("ch", "c", "p", "t")
STOP_TONES = frozenset({"sac", "nang"})

#: Longest first, so "ngh" is tried before "ng" and "n". The empty onset is last.
ONSETS = "ngh ng nh ch gh gi kh ph qu th tr b c d đ g h k l m n p r s t v x".split() + [""]

RIMES = frozenset(
    """
    a ac ach ai am an ang anh ao ap at au ay
    ăc ăm ăn ăng ăp ăt
    âc âm ân âng âp ât âu ây
    e ec em en eng eo ep et
    ê êch êm ên ênh êp êt êu
    i ia ich iêc iêm iên iêng iêp iêt iêu im in inh ip it iu
    o oa oac oach oai oam oan oang oanh oao oap oat oay oăc oăm oăn oăng oăt
    oc oe oem oen oeo oet oi om on ong ooc oong op ot
    ô ôc ôi ôm ôn ông ôp ôt
    ơ ơi ơm ơn ơp ơt
    u ua uân uâng uât uây uc uê uêch uênh uêu ui um un ung
    uôc uôi uôm uôn uông uôt up ut uy uya uych uyên uyêt uynh uyp uyt uyu uơ
    ư ưa ưc ưi ưm ưn ưng ươc ươi ươm ươn ương ươp ươt ươu ưt ưu
    y yêm yên yêng yêt yêu
    """.split()
)

#: After "qu" the u belongs to the onset, so the rime starts at the next vowel (quả, quyết, quốc).
QU_RIMES = frozenset(
    """
    a ac ach ai am an ang anh ao ap at au ay ăc ăm ăn ăng ăp ăt ân âng ât ây
    e en eo et ê êch ên ênh êt i it y yên yêt ynh yt ơ ôc
    """.split()
)
#: After "gi" the i belongs to the onset (già, giữa, giỏi), so the rime does not start with i.
GI_RIMES = frozenset(rime for rime in RIMES if not rime.startswith("i"))
#: "g" before i only in the syllables where "gi" merged with the rime's own i (gì, gìn, giếng).
G_I_RIMES = frozenset("i in im iêc iêm iên iêng iêt".split())
G_RIMES = frozenset(rime for rime in RIMES if not rime.startswith("i")) | G_I_RIMES


def tone_positions(rime: str) -> frozenset[int]:
    # Input: a rime from the tables; Output: the letter positions where its tone mark may sit
    # How: the last vowel that carries a modifier takes the tone (ươ, uô, iê, uyê, ưa, ưu). With
    #      plain vowels only: the last vowel before a consonant coda (oàn, uýt); in an open
    #      syllable the first of two vowels (ai, ua) or the middle of three (oai, uyu). The open
    #      pairs oa, oe and uy accept both conventions.
    nucleus = 0
    while nucleus < len(rime) and rime[nucleus] in VOWEL_LETTERS:
        nucleus += 1
    marked = [index for index in range(nucleus) if rime[index] in MARKED_VOWELS]
    if marked:
        return frozenset({marked[-1]})
    if nucleus == 1:
        return frozenset({0})
    if nucleus < len(rime):
        return frozenset({nucleus - 1})
    if nucleus == 2:
        return frozenset({0, 1}) if rime in ("oa", "oe", "uy") else frozenset({0})
    return frozenset({1})


def split_tones(run: str) -> tuple[str, list[tuple[int, str]]]:
    # Input: a run of letters; Output: its lowercase letters without tone marks (modifiers and
    #        đ kept), and the (letter position, tone name) of every tone mark it carries
    letters: list[str] = []
    tones: list[tuple[int, str]] = []
    for char in run.lower():
        base, *marks = unicodedata.normalize("NFD", char)
        kept = [mark for mark in marks if mark not in TONE_MARKS]
        tones += [(len(letters), TONE_MARKS[mark]) for mark in marks if mark in TONE_MARKS]
        letters.append(unicodedata.normalize("NFC", base + "".join(kept)))
    return "".join(letters), tones


def syllable_fault(run: str) -> str | None:
    # Input: a run of letters; Output: None when it is a valid written syllable, else why not:
    #        "tone_count", "shape" (no onset + rime reading), "tone_position" or "stop_tone"
    # How: try every onset that starts the run; a reading is valid when the rest is a rime of
    #      that onset, the tone mark sits where the rime takes it, and a stop coda (c, ch, p, t)
    #      carries sắc or nặng. The most specific fault among the failed readings is reported.
    text, tones = split_tones(run)
    if len(tones) > 1:
        return "tone_count"
    fault = "shape"
    for onset in ONSETS:
        if not text.startswith(onset):
            continue
        rime = text[len(onset) :]
        rimes = {"qu": QU_RIMES, "gi": GI_RIMES, "g": G_RIMES}.get(onset, RIMES)
        if rime not in rimes:
            continue
        if tones and tones[0][0] - len(onset) not in tone_positions(rime):
            fault = "tone_position" if fault == "shape" else fault
            continue
        tone = tones[0][1] if tones else NONE
        if rime.endswith(STOP_CODAS) and tone not in STOP_TONES:
            fault = "stop_tone"
            continue
        return None
    return fault


def is_judged(run: str) -> bool:
    # Input: a run of letters; Output: whether the syllable rules apply to it at all
    # How: it must carry a Vietnamese mark and have a vowel (see the notes at the top)
    text, tones = split_tones(run)
    marked = bool(tones) or "đ" in text or any(char in MARKED_VOWELS for char in text)
    return marked and any(char in VOWEL_LETTERS for char in text)


def letter_runs(word: str) -> list[tuple[int, int]]:
    # Input: a word; Output: (start, end) of each maximal run of letters in it
    runs: list[tuple[int, int]] = []
    start = None
    for index, char in enumerate(word + " "):
        if char.isalpha():
            start = index if start is None else start
        elif start is not None:
            runs.append((start, index))
            start = None
    return runs


def invalid_runs(word: str) -> list[tuple[int, int]]:
    # Input: a word; Output: (start, end) of the letter runs that are judged and are not valid
    return [
        (start, end)
        for start, end in letter_runs(word)
        if is_judged(word[start:end]) and syllable_fault(word[start:end]) is not None
    ]
