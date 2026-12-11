"""Soft syllable mask at decode time (E5). Decided 6 Dec 2026:
- It acts on the model's final per-position log-probabilities (after PARSeq's refinement pass)
  and needs no training: the checkpoint is the one of the experiment it is compared with.
- Only a syllable the validator rejects is looked at again, and only its modifiers and tones:
  every position keeps its base letter, so the mask can change diacritics and nothing else.
- "Soft": the best valid reading replaces the model's own reading only when it costs less than
  alpha nats of log-probability. alpha = 0 is the unmasked model, alpha = inf is a hard mask.
"""

from __future__ import annotations

import itertools
import math

from torch import Tensor

from dfstr.labels.decomposition import ComponentVocab
from dfstr.labels.syllable import invalid_runs, is_judged, syllable_fault


class SyllableMask:
    """Re-decides the diacritics of syllables the validator rejects."""

    def __init__(self, charset: str, top_k: int = 4, max_candidates: int = 4096) -> None:
        # Input: the model's charset (class id = 1 + position, class 0 is [E]); how many
        #        characters to try per position; the cap on readings tried per syllable
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        self.charset = charset
        self.top_k = top_k
        self.max_candidates = max_candidates
        groups: dict[int, list[int]] = {}
        for index, (base, _, _) in enumerate(ComponentVocab.from_charset(charset).triples):
            groups.setdefault(base, []).append(index + 1)
        #: class id -> class ids of every character with the same base letter (itself included)
        self.siblings = {class_id: tuple(group) for group in groups.values() for class_id in group}

    def propose(self, log_probs: Tensor) -> tuple[str, list[tuple[int, int, str, float]], int]:
        # Input: (steps, classes) log-probabilities of one word
        # Output: the model's own reading (greedy, up to the first [E]); for each rejected
        #         syllable that has a valid reading, (start, end, best valid reading, margin),
        #         where margin >= 0 is the log-probability the model's reading has over it; and
        #         the number of rejected syllables, with or without a valid reading
        # How: per position the top_k characters sharing the greedy character's base letter;
        #      every combination inside the syllable is tried, fewer per position when the
        #      syllable is long
        ids = log_probs.argmax(-1).tolist()
        length = ids.index(0) if 0 in ids else len(ids)
        ids = ids[:length]
        word = "".join(self.charset[class_id - 1] for class_id in ids)
        rejected = invalid_runs(word)
        proposals: list[tuple[int, int, str, float]] = []
        for start, end in rejected:
            ranked = []
            for position in range(start, end):
                row = log_probs[position]
                options = sorted(
                    self.siblings[ids[position]], key=lambda class_id: -float(row[class_id])
                )
                ranked.append([(float(row[class_id]), class_id) for class_id in options])
            keep = self.top_k
            while keep > 1 and math.prod(min(keep, len(options)) for options in ranked) > (
                self.max_candidates
            ):
                keep -= 1
            own_score = sum(options[0][0] for options in ranked)
            best: tuple[float, str] | None = None
            for combination in itertools.product(*(options[:keep] for options in ranked)):
                score = sum(value for value, _ in combination)
                if best is not None and score <= best[0]:
                    continue
                reading = "".join(self.charset[class_id - 1] for _, class_id in combination)
                if is_judged(reading) and syllable_fault(reading) is not None:
                    continue
                best = (score, reading)
            if best is not None:
                proposals.append((start, end, best[1], own_score - best[0]))
        return word, proposals, len(rejected)

    @staticmethod
    def apply(word: str, proposals: list[tuple[int, int, str, float]], alpha: float) -> str:
        # Input: the model's reading, propose()'s proposals and the penalty alpha
        # Output: the word with every proposal taken whose margin is below alpha
        # How: an invalid syllable is charged alpha, so a valid reading wins when it is less
        #      than alpha behind; the comparison is strict, so alpha = 0 changes nothing
        parts = list(word)
        for start, end, reading, margin in proposals:
            if margin < alpha:
                parts[start:end] = reading
        return "".join(parts)
