"""Two experiments' prediction files compared word by word. Written 11 Dec 2026.
- The question: where does one model lose or gain words against another, and in which
  component (base letters, tone, modifier, the stroke of đ). The frozen metrics give each
  model's totals; totals do not say whether two models fail on the same words.
- Only decoded strings are compared, each scored by the frozen score_word(). No head output is
  read here, and nothing in dfstr.evaluation changes.
- Models are paired seed by seed (42 with 42, ...). The seeds of two experiments share nothing
  but the number, so the per-seed tables are also summed ("pooled") and the words that every
  seed of one model reads and no seed of the other reads are counted apart ("stable").
- The groups (word type, rarity of the rarest diacritic combination) are exploratory and were
  looked at on validation. The groups of the report are fixed elsewhere, by member D.
- Everything returned is a count or a rate, except example_rows(): its rows hold references and
  go to a file under data/, which is never committed (data licence).
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dfstr.data.holdout import combination_of
from dfstr.evaluation.errors import CATEGORIES
from dfstr.evaluation.metrics import WordScore, evaluate
from dfstr.labels.orthography import tone_normalize

EXACT = "exact"
#: Base letters right and no diacritic error, yet not the same string: the tone sits on another
#: vowel (hòa / hoà). Wrong for word accuracy, not counted by DER.
PLACEMENT_ONLY = "placement_only"
BASE_ERROR = "base_error"
#: What a prediction can be, in the order the tables are written.
OUTCOMES = (EXACT, PLACEMENT_ONLY, *CATEGORIES, BASE_ERROR)

WORD_TYPES = ("accented", "plain_letters", "other")
GROUP_METRICS = ("word_accuracy", "base_accuracy", "der", "uder")


def read_predictions(path: str | Path) -> dict[int, str]:
    # Input: a prediction file (columns lmdb_index, prediction, ...)
    # Output: LMDB index -> predicted text, in file order
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "lmdb_index" not in rows[0] or "prediction" not in rows[0]:
        raise ValueError(f"{str(path)!r} is not a prediction file (lmdb_index, prediction)")
    found = {int(row["lmdb_index"]): row["prediction"] for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"{str(path)!r} lists an LMDB index more than once")
    return found


def outcome(score: WordScore) -> str:
    # Input: one scored word; Output: its one outcome, a member of OUTCOMES
    if score.exact:
        return EXACT
    if not score.base_correct:
        return BASE_ERROR
    return score.error_category if score.diacritic_error else PLACEMENT_ONLY


def _table(counter: Counter) -> dict[str, int]:
    # Input: a counter over outcomes; Output: every outcome with its count, in table order
    return {name: counter.get(name, 0) for name in OUTCOMES}


def transitions(baseline: Sequence[WordScore], model: Sequence[WordScore]) -> dict:
    # Input: the same words scored for two models, aligned
    # Output: how many words both, one or neither reads exactly; for the words only the
    #         baseline reads, what the model wrote instead ("lost"); for the words only the
    #         model reads, what the baseline wrote ("gained"); each model's outcomes over all
    #         words. Counts only.
    if len(baseline) != len(model):
        raise ValueError(f"{len(baseline)} baseline words vs {len(model)} model words")
    counts: Counter = Counter()
    lost: Counter = Counter()
    gained: Counter = Counter()
    same_wrong = 0
    for old, new in zip(baseline, model, strict=True):
        if old.reference != new.reference:
            raise ValueError("the two models were scored against different references")
        counts[(old.exact, new.exact)] += 1
        if old.exact and not new.exact:
            lost[outcome(new)] += 1
        elif new.exact and not old.exact:
            gained[outcome(old)] += 1
        elif not old.exact and old.prediction == new.prediction:
            same_wrong += 1
    return {
        "words": len(baseline),
        "both_exact": counts[(True, True)],
        "only_baseline_exact": counts[(True, False)],
        "only_model_exact": counts[(False, True)],
        "neither_exact": counts[(False, False)],
        "neither_exact_same_prediction": same_wrong,
        "lost": _table(lost),
        "gained": _table(gained),
        "outcomes": {
            "baseline": _table(Counter(outcome(score) for score in baseline)),
            "model": _table(Counter(outcome(score) for score in model)),
        },
    }


def pooled(tables: Sequence[dict]) -> dict:
    # Input: dicts of the same shape whose leaves are counts; Output: the leaf-wise sum
    first = tables[0]
    if isinstance(first, dict):
        return {key: pooled([table[key] for table in tables]) for key in first}
    return sum(tables)


def stable(baseline_exact: Sequence[Sequence[bool]], model_exact: Sequence[Sequence[bool]]) -> dict:
    # Input: per seed, one flag per word (read exactly or not), for each model
    # Output: words every baseline seed reads and no model seed reads, and the reverse; the
    #         positions of both, for the example file
    words = len(baseline_exact[0])
    if any(len(flags) != words for flags in (*baseline_exact, *model_exact)):
        raise ValueError("the seeds do not cover the same words")
    lost, gained = [], []
    for position in range(words):
        old = [flags[position] for flags in baseline_exact]
        new = [flags[position] for flags in model_exact]
        if all(old) and not any(new):
            lost.append(position)
        elif all(new) and not any(old):
            gained.append(position)
    return {
        "words": words,
        "baseline_seeds": len(baseline_exact),
        "model_seeds": len(model_exact),
        "lost_in_every_seed": len(lost),
        "gained_in_every_seed": len(gained),
        "lost_positions": lost,
        "gained_positions": gained,
    }


def word_type(reference: str) -> str:
    # Input: a reference label; Output: "accented" when a character carries a modifier, a tone
    #        or the stroke of đ; else "plain_letters" when every character is a letter; else
    #        "other" (a digit or a symbol is in it)
    if any(combination_of(char) is not None for char in tone_normalize(reference)):
        return "accented"
    return "plain_letters" if reference.isalpha() else "other"


def rarity_bands(bounds: Sequence[int]) -> tuple[str, ...]:
    # Input: ascending thresholds, e.g. (100, 1000); Output: the band names, rarest first
    if list(bounds) != sorted(set(bounds)) or not bounds or bounds[0] < 1:
        raise ValueError(f"rarity bounds must be ascending positive numbers, got {list(bounds)}")
    names = [f"below_{bounds[0]}"]
    names += [f"{low}_to_{high - 1}" for low, high in zip(bounds, bounds[1:], strict=False)]
    return (*names, f"from_{bounds[-1]}")


def rarity(reference: str, train_counts: dict[str, int], bounds: Sequence[int]) -> str | None:
    # Input: a reference label, the train occurrences of every combination
    #        (dfstr.data.holdout.combination_counts) and the thresholds
    # Output: the band of the word's rarest combination; None for a word that writes none
    seen = [
        train_counts[combination]
        for combination in map(combination_of, tone_normalize(reference))
        if combination is not None
    ]
    if not seen:
        return None
    bands = rarity_bands(bounds)
    rarest = min(seen)
    return bands[sum(rarest >= bound for bound in bounds)]


def by_group(
    predictions: Sequence[str], references: Sequence[str], groups: Sequence[str | None]
) -> dict[str, dict]:
    # Input: aligned predictions and references, and each word's group (None: in no group)
    # Output: group -> the frozen metrics over that group's words (GROUP_METRICS and "words")
    if not len(predictions) == len(references) == len(groups):
        raise ValueError("predictions, references and groups are not aligned")
    found: dict[str, dict] = {}
    for group in dict.fromkeys(group for group in groups if group is not None):
        chosen = [position for position, name in enumerate(groups) if name == group]
        metrics = evaluate([predictions[i] for i in chosen], [references[i] for i in chosen])
        found[group] = {"words": len(chosen), **{key: metrics[key] for key in GROUP_METRICS}}
    return found


def example_rows(
    kind: str,
    positions: Sequence[int],
    indices: Sequence[int],
    references: Sequence[str],
    baseline: dict[int, Sequence[WordScore]],
    model: dict[int, Sequence[WordScore]],
) -> list[dict]:
    # Input: a kind ("lost" / "gained"), word positions from stable(), the LMDB indices and
    #        references in dataset order, and seed -> scored words for each model
    # Output: one row per word with the reference and every seed's prediction and outcome.
    #         These rows hold ground truth: they may only be written under data/.
    rows = []
    for position in positions:
        row = {"kind": kind, "lmdb_index": indices[position], "reference": references[position]}
        for name, scores in (("baseline", baseline), ("model", model)):
            for seed, words in scores.items():
                row[f"{name}_seed{seed}"] = words[position].prediction
                row[f"{name}_seed{seed}_outcome"] = outcome(words[position])
        rows.append(row)
    return rows


def check_inside(path: str | Path, root: str | Path) -> Path:
    # Input: a path and the folder it must be in; Output: the resolved path
    # How: files with references stay under data/; anything else is refused
    resolved, parent = Path(path).resolve(), Path(root).resolve()
    if not resolved.is_relative_to(parent):
        raise ValueError(f"{str(path)!r} holds references and must be inside {str(parent)!r}")
    return resolved
