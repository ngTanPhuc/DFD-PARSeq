"""Tests for the experiment configuration and the files under configs/experiment/."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest

from dfstr.experiments.cli import parse_overrides
from dfstr.experiments.config import (
    ExperimentConfig,
    config_from_mapping,
    load_config,
    model_charset,
    model_max_label_length,
    ordered_charset,
    parameters_record,
    penalty_label,
    with_overrides,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiment"
CHARSET_FILE = Path(__file__).resolve().parents[1] / "configs" / "charset" / "baseline.txt"

BASE = {
    "experiment": "E2",
    "head": "three",
    "img_size": [32, 128],
    "seeds": [42, 43, 44],
    "factorized_context": False,
    "split_sequence": False,
    "source_experiment": None,
    "syllable_mask_alphas": None,
    "mask_top_k": 4,
    "dictionary_betas": None,
    "dictionary_min_count": 1,
    "holdout_below": None,
    "pretrained_init": "parseq",
    "max_epochs": 20,
    "batch_size": 192,
    "accumulate_grad_batches": 1,
    "lr": None,
    "lambda_modifier": 1.0,
    "lambda_tone": 1.0,
    "max_label_length": 25,
    "num_workers": 4,
    "augment": True,
}


def config(**changes) -> ExperimentConfig:
    return config_from_mapping({**BASE, **changes})


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_experiment_file_loads_and_is_named_after_its_experiment(path: Path) -> None:
    loaded = load_config(path)
    assert loaded.experiment == path.stem
    # Frozen protocol: seeds 42, 43, 44 and PARSeq's 20 epochs.
    assert loaded.seeds == (42, 43, 44)
    assert loaded.max_epochs == 20 and loaded.max_label_length == 25


def test_the_experiments_that_were_run_have_a_file() -> None:
    assert {path.stem for path in CONFIG_DIR.glob("*.yaml")} == {
        "E0_pretrained",
        "E0b_pretrained",
        "E1_pretrained",
        "E2",
        "E3",
        "E4",
        "E5",
        "E6",
        "E6_E0_pretrained",
        "E7_E0_pretrained",
        "E7_E2",
    }


def test_pairs_that_are_compared_differ_only_where_they_should() -> None:
    def differences(left: str, right: str) -> set[str]:
        a = dataclasses.asdict(load_config(CONFIG_DIR / f"{left}.yaml"))
        b = dataclasses.asdict(load_config(CONFIG_DIR / f"{right}.yaml"))
        return {key for key in a if a[key] != b[key]} - {"experiment"}

    assert differences("E0_pretrained", "E2") == {"head"}
    assert differences("E0_pretrained", "E0b_pretrained") == {"split_sequence"}
    assert differences("E1_pretrained", "E3") == {"head"}
    assert differences("E2", "E3") == {"img_size", "batch_size", "accumulate_grad_batches"}
    assert differences("E2", "E4") == {"factorized_context"}
    assert differences("E2", "E7_E2") == {"holdout_below"}
    assert differences("E7_E0_pretrained", "E7_E2") == {"head"}
    assert differences("E6", "E6_E0_pretrained") == {"head", "source_experiment"}


def test_a_missing_or_unknown_key_is_an_error() -> None:
    with pytest.raises(ValueError, match="missing keys \\['augment'\\]"):
        config_from_mapping({key: value for key, value in BASE.items() if key != "augment"})
    with pytest.raises(ValueError, match="unknown keys \\['img_sise'\\]"):
        config_from_mapping({**BASE, "img_sise": [32, 128]})


def test_a_file_must_carry_its_experiment_name(tmp_path: Path) -> None:
    source = (CONFIG_DIR / "E2.yaml").read_text(encoding="utf-8")
    copied = tmp_path / "E9.yaml"
    copied.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="name the file after it"):
        load_config(copied)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"head": "two"}, "head must be one of"),
        ({"experiment": "E2 final"}, "experiment must be"),
        ({"img_size": [32]}, "img_size"),
        ({"seeds": []}, "seeds"),
        ({"seeds": [42, 42]}, "repeats"),
        ({"augment": 1}, "augment must be true or false"),
        ({"batch_size": 0}, "batch_size"),
        ({"num_workers": -1}, "num_workers"),
        ({"holdout_below": 0}, "holdout_below"),
        ({"head": "single", "factorized_context": True}, "factorized_context"),
        ({"split_sequence": True}, "split_sequence"),
        ({"source_experiment": "E2"}, "set both or neither"),
        ({"syllable_mask_alphas": [1]}, "set both or neither"),
        (
            {"source_experiment": "E2", "syllable_mask_alphas": [1], "dictionary_betas": [1]},
            "one decode-only method",
        ),
        (
            {"source_experiment": "E2", "dictionary_betas": [1], "holdout_below": 100},
            "trains nothing",
        ),
        ({"source_experiment": "E2", "dictionary_betas": [-1]}, "must not be negative"),
        ({"pretrained_init": "parseq_tiny"}, "pretrained_init"),
    ],
)
def test_invalid_combinations_are_refused(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config(**changes)


def test_penalties_always_include_the_model_alone() -> None:
    assert config().mask_kind is None and config().penalties is None
    masked = config(source_experiment="E2", syllable_mask_alphas=[4, 1, math.inf])
    assert masked.mask_kind == "syllable"
    assert masked.penalties == [0.0, 1.0, 4.0, math.inf]
    assert [penalty_label(p) for p in masked.penalties] == ["0", "1", "4", "hard"]
    assert config(source_experiment="E2", dictionary_betas=[0, 2]).mask_kind == "dictionary"


def test_overrides_are_validated_and_read_as_yaml() -> None:
    changed = with_overrides(config(), parse_overrides(["num_workers=0", "seeds=[43]", "lr=7e-4"]))
    assert (changed.num_workers, changed.seeds, changed.lr) == (0, (43,), 7e-4)
    assert changed.batch_size == 192
    with pytest.raises(ValueError, match="unknown config keys"):
        with_overrides(config(), {"batchsize": 8})
    with pytest.raises(ValueError, match="head must be one of"):
        with_overrides(config(), {"head": "four"})
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_overrides(["num_workers"])


def test_charset_is_read_in_file_order(charset_228: str, tmp_path: Path) -> None:
    assert ordered_charset(CHARSET_FILE) == charset_228
    repeated = tmp_path / "charset.txt"
    repeated.write_text("a\nb\na\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeats"):
        ordered_charset(repeated)


def test_a_split_sequence_model_gets_the_split_charset_and_three_times_the_length(
    charset_228: str,
) -> None:
    whole = config()
    assert model_charset(whole, charset_228) == charset_228
    assert model_max_label_length(whole, charset_228) == 25
    split = config(head="single", split_sequence=True)
    assert len(model_charset(split, charset_228)) < 228
    assert "́" in model_charset(split, charset_228)
    assert model_max_label_length(split, charset_228) == 75


def test_parameters_record_keeps_the_keys_of_the_notebooks(charset_228: str) -> None:
    record = parameters_record(config(), charset_228, [42], smoke_test=True)
    assert record["experiment"] == "E2" and record["seeds"] == [42]
    assert record["model_charset_size"] == 228 and record["smoke_test"] is True
    masked = config(source_experiment="E2", dictionary_betas=[2, math.inf])
    record = parameters_record(masked, charset_228, [42], source_run_dir="runs/E2")
    assert record["dictionary_betas"] == ["0", "2", "hard"]
    assert record["syllable_mask_alphas"] is None and record["source_run_dir"] == "runs/E2"
