"""Image-level paired bootstrap for the frozen primary comparisons. Written 13 Dec 2026.

Design decisions:
- Words from the same VinText image are correlated, so resampling is performed at the **image**
  level (sampling M unique images with replacement), never independently at the word level.
- The same resampled image weights are applied simultaneously to baseline and model across all
  seeds (paired), and the test statistic is the 3-seed mean difference, matching Section 4 of
  ``docs/C-freeze-proposal.md``.
- Only decoded Unicode strings and image IDs are consumed; no model-side code is imported here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from dfstr.evaluation.metrics import WordScore, score_words

#: Frozen thresholds from docs/C-freeze-proposal.md Section 4 (percentage points -> fraction).
MIN_DER_DROP = 0.003
MAX_WACC_DROP = 0.005


def _aggregate_by_image(
    scores_b: Sequence[WordScore],
    scores_m: Sequence[WordScore],
    image_indices: np.ndarray,
    num_images: int,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    # Input: aligned baseline and model WordScores for one seed, per-word image index (0..M-1),
    #        number of unique images M, and an optional boolean word mask (e.g., held-out words)
    # Output: per-image integer count arrays needed to compute DER, UDER, word accuracy and
    #         DER-on-intersection for any image resampling weights
    n = len(scores_b)
    if len(scores_m) != n or len(image_indices) != n:
        raise ValueError(
            f"length mismatch: baseline={n}, model={len(scores_m)}, "
            f"image_indices={len(image_indices)}"
        )
    if mask is not None and len(mask) != n:
        raise ValueError(f"mask length {len(mask)} != {n}")

    active = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    base_b = np.fromiter((s.base_correct for s in scores_b), dtype=bool, count=n) & active
    err_b = np.fromiter((s.diacritic_error for s in scores_b), dtype=bool, count=n) & active
    exact_b = np.fromiter((s.exact for s in scores_b), dtype=bool, count=n) & active

    base_m = np.fromiter((s.base_correct for s in scores_m), dtype=bool, count=n) & active
    err_m = np.fromiter((s.diacritic_error for s in scores_m), dtype=bool, count=n) & active
    exact_m = np.fromiter((s.exact for s in scores_m), dtype=bool, count=n) & active

    inter = base_b & base_m
    inter_err_b = err_b & inter
    inter_err_m = err_m & inter

    return {
        "words": np.bincount(image_indices, weights=active, minlength=num_images),
        "base_b": np.bincount(image_indices, weights=base_b, minlength=num_images),
        "err_b": np.bincount(image_indices, weights=err_b, minlength=num_images),
        "exact_b": np.bincount(image_indices, weights=exact_b, minlength=num_images),
        "base_m": np.bincount(image_indices, weights=base_m, minlength=num_images),
        "err_m": np.bincount(image_indices, weights=err_m, minlength=num_images),
        "exact_m": np.bincount(image_indices, weights=exact_m, minlength=num_images),
        "inter": np.bincount(image_indices, weights=inter, minlength=num_images),
        "inter_err_b": np.bincount(image_indices, weights=inter_err_b, minlength=num_images),
        "inter_err_m": np.bincount(image_indices, weights=inter_err_m, minlength=num_images),
    }


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    # Input: numerator and denominator arrays of the same shape
    # Output: num / den where den > 0, else NaN
    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _summarize_diff(
    observed_b: float,
    observed_m: float,
    diffs: np.ndarray,
    alpha: float,
) -> dict[str, object]:
    # Input: observed baseline and model rates, bootstrap replicate differences (model - baseline),
    #        and significance level alpha (0.05 -> 95% CI)
    # Output: observed difference, percentile CI, two-sided p-value, and whether 0 is excluded
    valid = diffs[~np.isnan(diffs)]
    if len(valid) == 0:
        raise ValueError("all bootstrap replicates had an empty denominator")
    lo = float(np.percentile(valid, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value around 0.
    p_le = float(np.mean(valid <= 0.0))
    p_ge = float(np.mean(valid >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "baseline": float(observed_b),
        "model": float(observed_m),
        "diff": float(observed_m - observed_b),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_two_sided,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "valid_replicates": int(len(valid)),
    }


def paired_image_bootstrap(
    baseline_by_seed: Mapping[int, Sequence[str]],
    model_by_seed: Mapping[int, Sequence[str]],
    references: Sequence[str],
    image_ids: Sequence[str],
    *,
    all_image_ids: Sequence[str] | None = None,
    word_mask: Sequence[bool] | None = None,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> dict[str, object]:
    # Input: seed -> predictions for baseline and model, aligned reference labels and image IDs,
    #        optional full list of split image IDs (including images with zero usable words),
    #        optional boolean mask (e.g. held-out words for E7), number of bootstrap resamples,
    #        significance level alpha, and RNG seed
    # Output: observed 3-seed mean metrics, 95% image-level paired bootstrap CIs for the 3-seed
    #         mean difference (model - baseline) on DER, UDER, word accuracy and intersection DER,
    #         plus per-seed CIs
    # How: aggregate word-level sufficient statistics per image and per seed, draw multinomial
    #      image weights of size M for all replicates at once, and compute matrix-multiplied ratios
    if not baseline_by_seed or set(baseline_by_seed) != set(model_by_seed):
        raise ValueError(
            f"baseline seeds {sorted(baseline_by_seed)} do not match model seeds "
            f"{sorted(model_by_seed)}"
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n_words = len(references)
    if n_words == 0 or len(image_ids) != n_words:
        raise ValueError(f"references ({n_words}) and image_ids ({len(image_ids)}) must match")

    seeds = sorted(baseline_by_seed)
    if all_image_ids is None:
        unique_images = sorted(set(image_ids))
    else:
        unique_images = sorted(set(all_image_ids))
        missing_imgs = set(image_ids) - set(unique_images)
        if missing_imgs:
            raise ValueError(f"word image_ids not in all_image_ids: {sorted(missing_imgs)[:5]}")
    image_to_idx = {img: idx for idx, img in enumerate(unique_images)}
    image_indices = np.fromiter(
        (image_to_idx[img] for img in image_ids), dtype=np.int64, count=n_words
    )
    num_images = len(unique_images)
    mask_arr = None if word_mask is None else np.asarray(word_mask, dtype=bool)

    per_seed_stats = []
    for seed in seeds:
        scores_b = score_words(baseline_by_seed[seed], references)
        scores_m = score_words(model_by_seed[seed], references)
        per_seed_stats.append(
            _aggregate_by_image(scores_b, scores_m, image_indices, num_images, mask_arr)
        )

    # Stack counts to shape (M, S) so (B, M) @ (M, S) computes all replicates and seeds at once.
    def stack(key: str) -> np.ndarray:
        return np.column_stack([stats[key] for stats in per_seed_stats])

    words_ms = stack("words")
    base_b_ms = stack("base_b")
    err_b_ms = stack("err_b")
    exact_b_ms = stack("exact_b")
    base_m_ms = stack("base_m")
    err_m_ms = stack("err_m")
    exact_m_ms = stack("exact_m")
    inter_ms = stack("inter")
    inter_err_b_ms = stack("inter_err_b")
    inter_err_m_ms = stack("inter_err_m")

    total_words = int(words_ms[:, 0].sum())
    if total_words == 0:
        raise ValueError("no active words selected for bootstrap")
    active_images = int(np.sum(words_ms[:, 0] > 0))

    # Observed per-seed rates (shape (S,)).
    obs_der_b = _safe_ratio(err_b_ms.sum(axis=0), base_b_ms.sum(axis=0))
    obs_der_m = _safe_ratio(err_m_ms.sum(axis=0), base_m_ms.sum(axis=0))
    obs_uder_b = _safe_ratio(err_b_ms.sum(axis=0), words_ms.sum(axis=0))
    obs_uder_m = _safe_ratio(err_m_ms.sum(axis=0), words_ms.sum(axis=0))
    obs_wacc_b = _safe_ratio(exact_b_ms.sum(axis=0), words_ms.sum(axis=0))
    obs_wacc_m = _safe_ratio(exact_m_ms.sum(axis=0), words_ms.sum(axis=0))
    obs_ider_b = _safe_ratio(inter_err_b_ms.sum(axis=0), inter_ms.sum(axis=0))
    obs_ider_m = _safe_ratio(inter_err_m_ms.sum(axis=0), inter_ms.sum(axis=0))

    # Draw image-level multinomial weights: shape (B, M), each row sums to M.
    rng = np.random.default_rng(rng_seed)
    probs = np.full(num_images, 1.0 / num_images, dtype=np.float64)
    weights = rng.multinomial(num_images, probs, size=n_resamples).astype(np.float64)

    boot_words = weights @ words_ms
    boot_der_b = _safe_ratio(weights @ err_b_ms, weights @ base_b_ms)
    boot_der_m = _safe_ratio(weights @ err_m_ms, weights @ base_m_ms)
    boot_uder_b = _safe_ratio(weights @ err_b_ms, boot_words)
    boot_uder_m = _safe_ratio(weights @ err_m_ms, boot_words)
    boot_wacc_b = _safe_ratio(weights @ exact_b_ms, boot_words)
    boot_wacc_m = _safe_ratio(weights @ exact_m_ms, boot_words)
    boot_inter = weights @ inter_ms
    boot_ider_b = _safe_ratio(weights @ inter_err_b_ms, boot_inter)
    boot_ider_m = _safe_ratio(weights @ inter_err_m_ms, boot_inter)

    # 3-seed mean differences (shape (B,)).
    diff_der = np.mean(boot_der_m - boot_der_b, axis=1)
    diff_uder = np.mean(boot_uder_m - boot_uder_b, axis=1)
    diff_wacc = np.mean(boot_wacc_m - boot_wacc_b, axis=1)
    diff_ider = np.mean(boot_ider_m - boot_ider_b, axis=1)

    mean_summary = {
        "der": _summarize_diff(
            float(np.mean(obs_der_b)), float(np.mean(obs_der_m)), diff_der, alpha
        ),
        "uder": _summarize_diff(
            float(np.mean(obs_uder_b)), float(np.mean(obs_uder_m)), diff_uder, alpha
        ),
        "word_accuracy": _summarize_diff(
            float(np.mean(obs_wacc_b)), float(np.mean(obs_wacc_m)), diff_wacc, alpha
        ),
        "der_on_intersection": _summarize_diff(
            float(np.mean(obs_ider_b)), float(np.mean(obs_ider_m)), diff_ider, alpha
        ),
    }

    per_seed_summary: dict[str, dict[str, object]] = {}
    for idx, seed in enumerate(seeds):
        per_seed_summary[str(seed)] = {
            "der": _summarize_diff(
                float(obs_der_b[idx]),
                float(obs_der_m[idx]),
                boot_der_m[:, idx] - boot_der_b[:, idx],
                alpha,
            ),
            "word_accuracy": _summarize_diff(
                float(obs_wacc_b[idx]),
                float(obs_wacc_m[idx]),
                boot_wacc_m[:, idx] - boot_wacc_b[:, idx],
                alpha,
            ),
            "der_on_intersection": _summarize_diff(
                float(obs_ider_b[idx]),
                float(obs_ider_m[idx]),
                boot_ider_m[:, idx] - boot_ider_b[:, idx],
                alpha,
            ),
        }

    return {
        "seeds": seeds,
        "images_total": num_images,
        "images_with_active_words": active_images,
        "words": total_words,
        "n_resamples": n_resamples,
        "confidence_level": 1.0 - alpha,
        "rng_seed": rng_seed,
        "mean_over_seeds": mean_summary,
        "per_seed": per_seed_summary,
    }


def evaluate_primary_verdict(
    bootstrap_result: Mapping[str, object],
    *,
    kind: str,
    min_der_drop: float = MIN_DER_DROP,
    max_wacc_drop: float = MAX_WACC_DROP,
) -> dict[str, object]:
    # Input: output of paired_image_bootstrap() and comparison kind ("der" for comparisons 1-3,
    #        "holdout_word_accuracy" for comparison 4)
    # Output: explicit pass/fail verdict against the frozen thresholds in docs/C-freeze-proposal.md
    mean_metrics = bootstrap_result["mean_over_seeds"]
    assert isinstance(mean_metrics, Mapping)
    if kind == "der":
        der = mean_metrics["der"]
        wacc = mean_metrics["word_accuracy"]
        assert isinstance(der, Mapping) and isinstance(wacc, Mapping)
        der_drop = -float(der["diff"])  # positive when model has lower (better) DER
        wacc_drop = -float(wacc["diff"])  # positive when model has lower (worse) word accuracy
        der_meets_threshold = der_drop >= min_der_drop
        der_stat_sig_improvement = float(der["ci_high"]) < 0.0
        wacc_within_limit = wacc_drop <= max_wacc_drop
        passed = bool(der_meets_threshold and der_stat_sig_improvement and wacc_within_limit)
        return {
            "rule": "der_drop >= 0.3 pp AND 95% CI(delta_DER) < 0 AND word_acc_drop <= 0.5 pp",
            "der_drop_pp": der_drop * 100.0,
            "wacc_drop_pp": wacc_drop * 100.0,
            "der_meets_threshold": der_meets_threshold,
            "der_stat_sig_improvement": der_stat_sig_improvement,
            "wacc_within_limit": wacc_within_limit,
            "passed": passed,
        }
    if kind == "holdout_word_accuracy":
        wacc = mean_metrics["word_accuracy"]
        assert isinstance(wacc, Mapping)
        wacc_gain = float(wacc["diff"])
        stat_sig_improvement = float(wacc["ci_low"]) > 0.0
        return {
            "rule": "95% CI(delta_word_accuracy on held-out words) excludes 0 (and > 0)",
            "wacc_gain_pp": wacc_gain * 100.0,
            "excludes_zero": bool(wacc["excludes_zero"]),
            "stat_sig_improvement": stat_sig_improvement,
            "passed": stat_sig_improvement,
        }
    raise ValueError(f"unknown primary comparison kind {kind!r}")
