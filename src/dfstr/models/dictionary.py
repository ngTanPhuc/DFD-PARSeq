"""Dictionary post-processing at decode time (E6). Decided 6 Dec 2026:
- The dictionary is every run of letters in the TRAIN labels, lowercased and tone-normalized.
  It is built at run time and is never written to a result file, because it is
  ground-truth text. The word lists shipped with VinText hold test vocabulary and are not used.
- Like the syllable mask it reads the model's final per-position log-probabilities and needs no
  training. A run of letters the dictionary does not know may be replaced by a dictionary form
  with the same base letters, upper and lower case kept: diacritics change, nothing else.
- "Soft": the best-scoring such form replaces the model's own reading only when it costs less
  than beta nats of log-probability. beta = 0 is the model alone; beta = inf takes a dictionary
  form whenever one exists.
- There is no variant that ignores the model's scores: on the stored validation predictions of
  E2 and E0_pretrained (6 Dec 2026) such a replacement broke more words than it fixed.
- Base letters come from dfstr.labels.decomposition, not from dfstr.evaluation.
"""

from __future__ import annotations

from collections import Counter

from torch import Tensor

from dfstr.labels.decomposition import decompose_char
from dfstr.labels.orthography import tone_normalize
from dfstr.labels.syllable import letter_runs
from dfstr.models.syllable_mask import SyllableMask


def dictionary_key(run: str) -> str:
    # Input: a run of letters; Output: the form under which the dictionary stores it
    return tone_normalize(run).lower()


def base_skeleton(key: str) -> str:
    # Input: a dictionary key; Output: its base letters, one per character (đ gives d)
    return "".join(decompose_char(char)[0] for char in key)


def build_dictionary(labels, min_count: int = 1) -> dict[str, int]:
    # Input: label strings (train labels only) and how often a form must occur to be kept
    # Output: dictionary key -> occurrences, over every run of letters in the labels
    if min_count < 1:
        raise ValueError(f"min_count must be at least 1, got {min_count}")
    counts = Counter(
        dictionary_key(label[start:end]) for label in labels for start, end in letter_runs(label)
    )
    return {form: count for form, count in counts.items() if count >= min_count}


class DictionaryRescorer:
    """Re-decides the diacritics of letter runs the dictionary does not know."""

    def __init__(self, charset: str, forms) -> None:
        # Input: the model's charset (class id = 1 + position, class 0 is [E]) and the
        #        dictionary's keys
        self.charset = charset
        self.class_of = {char: index + 1 for index, char in enumerate(charset)}
        self.forms = frozenset(forms)
        groups: dict[str, list[str]] = {}
        for form in sorted(self.forms):
            groups.setdefault(base_skeleton(form), []).append(form)
        #: base letters -> every dictionary form written with them
        self.by_skeleton = {skeleton: tuple(group) for skeleton, group in groups.items()}

    def propose(self, log_probs: Tensor) -> tuple[str, list[tuple[int, int, str, float]], int]:
        # Input: (steps, classes) log-probabilities of one word
        # Output: the model's own reading (greedy, up to the first [E]); for each run of letters
        #         outside the dictionary that has a dictionary form with the same base letters,
        #         (start, end, best such form, margin), where margin >= 0 is the log-probability
        #         the model's reading has over it; and the number of runs outside the dictionary,
        #         with or without such a form
        # How: every dictionary form with the run's base letters is scored position by position,
        #      written in the run's own upper and lower case; the highest score wins
        ids = log_probs.argmax(-1).tolist()
        length = ids.index(0) if 0 in ids else len(ids)
        ids = ids[:length]
        word = "".join(self.charset[class_id - 1] for class_id in ids)
        proposals: list[tuple[int, int, str, float]] = []
        unknown = 0
        for start, end in letter_runs(word):
            run = word[start:end]
            key = dictionary_key(run)
            if key in self.forms:
                continue
            unknown += 1
            if len(key) != len(run):
                continue
            own_score = sum(
                float(log_probs[position, ids[position]]) for position in range(start, end)
            )
            best: tuple[float, str] | None = None
            for form in self.by_skeleton.get(base_skeleton(key), ()):
                chars = [
                    char.upper() if model_char.isupper() else char
                    for char, model_char in zip(form, run, strict=True)
                ]
                if any(char not in self.class_of for char in chars):
                    continue
                score = sum(
                    float(log_probs[start + offset, self.class_of[char]])
                    for offset, char in enumerate(chars)
                )
                if best is None or score > best[0]:
                    best = (score, "".join(chars))
            if best is not None:
                proposals.append((start, end, best[1], own_score - best[0]))
        return word, proposals, unknown

    #: Same rule as the syllable mask: a proposal is taken when its margin is below the penalty.
    apply = staticmethod(SyllableMask.apply)
