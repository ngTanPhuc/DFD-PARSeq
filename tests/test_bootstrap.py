"""Unit tests for LMDB index mapping and image-level paired bootstrap. Written 13 Dec 2026."""

from __future__ import annotations

import pytest

from dfstr.data.crop_manifest import CropRecord, lmdb_index_map
from dfstr.evaluation.bootstrap import evaluate_primary_verdict, paired_image_bootstrap


def _record(crop_id: str, image_id: str, split: str, region_index: int) -> CropRecord:
    return CropRecord(
        crop_id=crop_id,
        image_id=image_id,
        split=split,
        region_index=region_index,
        width=64,
        height=32,
        orientation="horizontal",
        clamped=False,
    )


def test_lmdb_index_map_orders_deterministically_and_validates_count() -> None:
    records = [
        _record("im1502_0", "im1502", "test", 0),
        _record("im1501_1", "im1501", "test", 1),
        _record("im1501_0", "im1501", "test", 0),
        _record("im0001_0", "im0001", "train", 0),
    ]
    mapping = lmdb_index_map(records, "test", expected_count=3)
    assert list(mapping.keys()) == [1, 2, 3]
    assert [mapping[i].crop_id for i in (1, 2, 3)] == ["im1501_0", "im1501_1", "im1502_0"]

    with pytest.raises(ValueError, match="expected 4"):
        lmdb_index_map(records, "test", expected_count=4)

    with pytest.raises(ValueError, match="no records"):
        lmdb_index_map(records, "validation")


def test_paired_image_bootstrap_identical_models_gives_zero_ci() -> None:
    refs = ["hòa", "đẹp", "nhà", "phố", "việt", "nam"]
    imgs = ["im1", "im1", "im2", "im2", "im3", "im3"]
    preds = {
        42: ["hòa", "đep", "nhà", "phố", "việt", "nam"],
        43: ["hòa", "đep", "nhà", "phố", "việt", "nam"],
    }
    res = paired_image_bootstrap(preds, preds, refs, imgs, n_resamples=500, rng_seed=42)
    der = res["mean_over_seeds"]["der"]
    assert der["diff"] == pytest.approx(0.0)
    assert der["ci_low"] == pytest.approx(0.0)
    assert der["ci_high"] == pytest.approx(0.0)
    assert der["excludes_zero"] is False


def test_paired_image_bootstrap_detects_consistent_improvement_and_verdict() -> None:
    # 20 images, 2 words each: baseline always misses tone on word 1; model gets all right.
    refs = ["nhà", "phố"] * 20
    imgs = [f"im{i:02d}" for i in range(20) for _ in range(2)]
    base_preds = ["nha", "phố"] * 20
    model_preds = ["nhà", "phố"] * 20

    res = paired_image_bootstrap(
        {42: base_preds, 43: base_preds, 44: base_preds},
        {42: model_preds, 43: model_preds, 44: model_preds},
        refs,
        imgs,
        n_resamples=1000,
        rng_seed=42,
    )
    der = res["mean_over_seeds"]["der"]
    wacc = res["mean_over_seeds"]["word_accuracy"]
    assert der["baseline"] == pytest.approx(0.5)
    assert der["model"] == pytest.approx(0.0)
    assert der["ci_high"] < 0.0
    assert der["excludes_zero"] is True
    assert wacc["ci_low"] > 0.0

    verdict_der = evaluate_primary_verdict(res, kind="der")
    assert verdict_der["passed"] is True

    verdict_holdout = evaluate_primary_verdict(res, kind="holdout_word_accuracy")
    assert verdict_holdout["passed"] is True


def test_paired_image_bootstrap_determinism_and_validation() -> None:
    refs = ["nhà", "phố", "đẹp", "trời"]
    imgs = ["im1", "im1", "im2", "im2"]
    b = {42: ["nha", "phố", "đẹp", "trời"]}
    m = {42: ["nhà", "pho", "đẹp", "trời"]}
    r1 = paired_image_bootstrap(b, m, refs, imgs, n_resamples=300, rng_seed=7)
    r2 = paired_image_bootstrap(b, m, refs, imgs, n_resamples=300, rng_seed=7)
    assert r1 == r2

    with pytest.raises(ValueError, match="do not match"):
        paired_image_bootstrap({42: ["nhà"]}, {43: ["nhà"]}, ["nhà"], ["im1"])
    with pytest.raises(ValueError, match="n_resamples"):
        paired_image_bootstrap(b, m, refs, imgs, n_resamples=0)
    with pytest.raises(ValueError, match="all_image_ids"):
        paired_image_bootstrap(b, m, refs, imgs, all_image_ids=["im1"])

    with_empty = paired_image_bootstrap(
        b, m, refs, imgs, all_image_ids=["im1", "im2", "im3_empty"], n_resamples=200, rng_seed=7
    )
    assert with_empty["images_total"] == 3
    assert with_empty["images_with_active_words"] == 2
