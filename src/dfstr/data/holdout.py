"""Held-out combinations (E7). Decided 8 Dec 2026:
- A combination is a charset character that carries a modifier, a tone or the stroke of đ. Upper
  and lower case are one combination, named by its lower-case character: holding out ẽ removes
  Ẽ too, otherwise the single-softmax baseline would still be denied only one of two classes
  while the three-head model would be denied nothing new.
- The rule reads the TRAIN labels only: every combination seen fewer than HOLDOUT_BELOW times is
  held out. It is applied before training; validation and test are never filtered.
- Held out means that every train word writing such a combination is removed, so the model
  never sees the combination as a target, in any position.
- Labels are read in the train convention of tone placement (tone_normalize), the convention
  the frozen diacritic metrics use as well, so hòa and hoà hold the same combination.
- The split of a character comes from dfstr.labels.decomposition.
"""

from __future__ import annotations

from collections import Counter

from dfstr.labels.decomposition import decompose_char
from dfstr.labels.orthography import NONE, tone_normalize


def combination_of(char: str) -> str | None:
    # Input: one NFC character
    # Output: its combination (the lower-case character), None when it carries no diacritic
    _, modifier, tone = decompose_char(char)
    return None if (modifier, tone) == (NONE, NONE) else char.lower()


def charset_combinations(charset: str) -> tuple[str, ...]:
    # Input: the charset; Output: every combination it can write, in charset order
    return tuple(dict.fromkeys(c for c in map(combination_of, charset) if c is not None))


def combination_counts(labels: list[str], charset: str) -> dict[str, int]:
    # Input: NFC labels and the charset
    # Output: occurrences of every charset combination in the labels, 0 when never seen
    table = {char: combination_of(char) for char in charset}
    counts = Counter(
        table[char] for label in labels for char in tone_normalize(label) if table.get(char)
    )
    return {
        combination: counts.get(combination, 0) for combination in charset_combinations(charset)
    }


def select_holdout(counts: dict[str, int], below: int) -> tuple[str, ...]:
    # Input: combination_counts() of the train labels and the threshold
    # Output: the combinations seen fewer than `below` times, rarest first (ties: charset order)
    if not isinstance(below, int) or below < 1:
        raise ValueError(f"HOLDOUT_BELOW must be a positive whole number, got {below!r}")
    return tuple(sorted((c for c, seen in counts.items() if seen < below), key=counts.get))


def has_combination(label: str, combinations: frozenset[str]) -> bool:
    # Input: an NFC label; Output: whether it writes one of the combinations, in either case
    return any(char.lower() in combinations for char in tone_normalize(label))


def component_support(labels: list[str]) -> dict[str, dict[str, int]]:
    # Input: NFC labels; Output: occurrences of every modifier class and of every tone class
    # How: counted over characters; a character without a mark counts for the class "none"
    known: dict[str, tuple[str, str]] = {}
    support = {"modifier": Counter(), "tone": Counter()}
    for label in labels:
        for char in tone_normalize(label):
            if char not in known:
                known[char] = decompose_char(char)[1:]
            modifier, tone = known[char]
            support["modifier"][modifier] += 1
            support["tone"][tone] += 1
    return {kind: dict(sorted(counter.items())) for kind, counter in support.items()}


def check_holdout(combinations: tuple[str, ...], support_left: dict[str, dict[str, int]]) -> None:
    # Input: the held-out combinations and component_support() of the train labels that remain
    # Output: nothing; raises when a held-out combination has a modifier or a tone that no
    #         remaining train label shows: no model could then compose it, and the run would
    #         not test composition
    for combination in combinations:
        _, modifier, tone = decompose_char(combination)
        for kind, name in (("modifier", modifier), ("tone", tone)):
            if name != NONE and not support_left[kind].get(name):
                raise ValueError(
                    f"holding out {combination!r} leaves no train example of the {kind} "
                    f"{name!r}: lower HOLDOUT_BELOW"
                )
