"""One experiment's configuration, read from configs/experiment/<id>.yaml. Decided 10 Dec 2026:
- The fields are the parameters cell of the Kaggle notebooks (notebooks/*_kaggle.ipynb), which
  produced the validation results, under the same names in lower case. Paths, the smoke-test
  switch and the checkpoint to resume from belong to a machine, not to an experiment, and are
  command-line arguments of scripts/train.py and scripts/evaluate.py.
- A YAML file names every field. A missing or unknown key is an error, so a file is a complete
  record of its experiment and a typing mistake cannot silently fall back to a default.
- An experiment is decode-only (E5, E6) when it names a source_experiment: nothing is trained,
  the checkpoints of that experiment are decoded again with the syllable mask or the dictionary.
- PARSeq's own hyper-parameters are not retyped here: they are read from the config files of
  the PARSeq checkout, as the notebooks did.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from dfstr.labels.split_sequence import split_charset, split_expansion

HEADS = ("three", "single")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str  # experiment id, used in every output file name
    head: str  # "three": base, modifier and tone heads; "single": PARSeq's own softmax
    img_size: tuple[int, int]  # (height, width) fed to the model; the patch stays 4x8
    seeds: tuple[int, ...]  # frozen protocol seeds are 42, 43, 44
    factorized_context: bool  # E4: previous-token embedding = base + modifier + tone
    split_sequence: bool  # E0b: labels as base letters + separate marks, head "single"
    source_experiment: str | None  # decode-only: the experiment whose checkpoints are read
    syllable_mask_alphas: tuple[float, ...] | None  # E5: penalties in nats, inf is a hard mask
    mask_top_k: int  # characters tried per position when a syllable is re-decided
    dictionary_betas: tuple[float, ...] | None  # E6: penalties in nats
    dictionary_min_count: int  # times a form must occur in the train labels
    holdout_below: int | None  # E7: combinations seen fewer times in train are held out
    pretrained_init: str | None  # "parseq": PARSeq's released weights; None: from scratch
    max_epochs: int
    batch_size: int
    accumulate_grad_batches: int
    lr: float | None  # None: PARSeq's own value, scaled by batch size as usual
    lambda_modifier: float  # weight of the modifier head's loss
    lambda_tone: float  # weight of the tone head's loss
    max_label_length: int
    num_workers: int
    augment: bool

    def __post_init__(self) -> None:
        # How: the checks the notebooks ran before any GPU time was spent
        if not isinstance(self.experiment, str) or not re.fullmatch(r"\w+", self.experiment):
            raise ValueError(f"experiment must be letters, digits and '_', got {self.experiment!r}")
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {sorted(HEADS)}, got {self.head!r}")
        if len(self.img_size) != 2 or not all(_is_int(side) and side > 0 for side in self.img_size):
            raise ValueError(f"img_size must be (height, width), got {self.img_size!r}")
        if not self.seeds or not all(_is_int(seed) for seed in self.seeds):
            raise ValueError(f"seeds must be a non-empty list of integers, got {self.seeds!r}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds repeats a value: {self.seeds!r}")
        for name in ("factorized_context", "split_sequence", "augment"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false, got {getattr(self, name)!r}")
        for name in (
            "mask_top_k",
            "dictionary_min_count",
            "max_epochs",
            "batch_size",
            "accumulate_grad_batches",
            "max_label_length",
        ):
            if not _is_int(getattr(self, name)) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer, got {getattr(self, name)!r}")
        if not _is_int(self.num_workers) or self.num_workers < 0:
            raise ValueError(f"num_workers must be 0 or more, got {self.num_workers!r}")
        if self.holdout_below is not None and (
            not _is_int(self.holdout_below) or self.holdout_below < 1
        ):
            raise ValueError(
                f"holdout_below must be a positive integer, got {self.holdout_below!r}"
            )
        if self.factorized_context and self.head != "three":
            raise ValueError("factorized_context is defined for head 'three' only")
        if self.split_sequence and self.head != "single":
            raise ValueError("split_sequence is the single-head baseline E0b: set head 'single'")
        if self.syllable_mask_alphas is not None and self.dictionary_betas is not None:
            raise ValueError(
                "one decode-only method per run: syllable_mask_alphas or dictionary_betas"
            )
        if (self.source_experiment is None) != (self.mask_kind is None):
            raise ValueError(
                "source_experiment goes with syllable_mask_alphas or dictionary_betas: "
                "set both or neither"
            )
        if self.mask_kind is not None and self.split_sequence:
            raise ValueError(
                "decode-only methods read whole characters: split_sequence must be false"
            )
        if self.holdout_below is not None and self.source_experiment is not None:
            raise ValueError("holdout_below removes train words; a decode-only run trains nothing")
        if self.pretrained_init not in (None, "parseq"):
            raise ValueError(
                "pretrained_init must be 'parseq' or null: other releases differ in size"
            )
        if self.penalties is not None and (
            any(math.isnan(penalty) for penalty in self.penalties) or self.penalties[0] < 0
        ):
            raise ValueError("syllable_mask_alphas and dictionary_betas must not be negative")

    @property
    def mask_kind(self) -> str | None:
        # Output: the decode-only method of this experiment, "syllable" (E5), "dictionary" (E6)
        if self.syllable_mask_alphas is not None:
            return "syllable"
        if self.dictionary_betas is not None:
            return "dictionary"
        return None

    @property
    def penalties(self) -> list[float] | None:
        # Output: the penalties of the decode-only method in ascending order, None without one
        # How: the model alone (penalty 0) is always part of the sweep, every row refers to it
        if self.mask_kind is None:
            return None
        values = (
            self.syllable_mask_alphas if self.mask_kind == "syllable" else self.dictionary_betas
        )
        return sorted({0.0, *map(float, values)})


def _is_int(value) -> bool:
    # Input: any value; Output: whether it is an integer (True and False are not)
    return isinstance(value, int) and not isinstance(value, bool)


def config_from_mapping(values: dict) -> ExperimentConfig:
    # Input: the mapping of one YAML file; Output: the validated configuration
    # How: every field must be there and nothing else; YAML lists become tuples
    if not isinstance(values, dict):
        raise ValueError(f"an experiment config is a mapping, got {type(values).__name__}")
    names = [field.name for field in dataclasses.fields(ExperimentConfig)]
    missing = [name for name in names if name not in values]
    unknown = sorted(set(values) - set(names))
    if missing or unknown:
        raise ValueError(f"experiment config: missing keys {missing}, unknown keys {unknown}")
    cleaned = dict(values)
    for name in ("img_size", "seeds", "syllable_mask_alphas", "dictionary_betas"):
        if isinstance(cleaned[name], list):
            cleaned[name] = tuple(cleaned[name])
        elif cleaned[name] is not None:
            raise ValueError(f"{name} must be a list, got {cleaned[name]!r}")
    for name in ("lr", "lambda_modifier", "lambda_tone"):
        if cleaned[name] is not None:
            cleaned[name] = float(cleaned[name])  # YAML reads "7e-4" as text
    return ExperimentConfig(**cleaned)


def load_config(path: Path) -> ExperimentConfig:
    # Input: configs/experiment/<id>.yaml; Output: its configuration
    # How: the file is named after its experiment, so a copied file cannot keep the old id
    config = config_from_mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if Path(path).stem != config.experiment:
        raise ValueError(f"{path} holds experiment {config.experiment!r}; name the file after it")
    return config


def with_overrides(config: ExperimentConfig, overrides: dict) -> ExperimentConfig:
    # Input: a configuration and field -> value replacements; Output: the validated result
    values = dataclasses.asdict(config)
    unknown = sorted(set(overrides) - set(values))
    if unknown:
        raise ValueError(f"unknown config keys {unknown}")
    values.update(overrides)
    for name, value in values.items():
        if isinstance(value, tuple):
            values[name] = list(value)
    return config_from_mapping(values)


def ordered_charset(path: Path) -> str:
    # Input: the charset file; Output: its characters in file order
    # How: the order fixes the model's class ids, so it is read as written. One character per
    #      line and a line is never stripped: space and '#' are label characters.
    charset = "".join(Path(path).read_text(encoding="utf-8").splitlines())
    if len(set(charset)) != len(charset):
        raise ValueError(f"{path} repeats a character")
    return charset


def model_charset(config: ExperimentConfig, charset: str) -> str:
    # Input: the configuration and the 228-character charset; Output: what the model reads and
    #        writes: the charset itself, or its split code points for a split-sequence model
    return split_charset(charset) if config.split_sequence else charset


def model_max_label_length(config: ExperimentConfig, charset: str) -> int:
    # Output: the number of tokens the model must hold
    # How: samples are always selected with max_label_length characters; a split-sequence model
    #      then needs room for the longest split label
    return config.max_label_length * (split_expansion(charset) if config.split_sequence else 1)


def parseq_hparams(parseq_root: Path) -> dict:
    # Input: the PARSeq checkout; Output: the model hyper-parameters its configs define
    # How: configs/main.yaml's model block overlaid with configs/model/parseq.yaml, the way
    #      strhub.models.utils._get_config emulates Hydra. YAML reads "7e-4" as text, hence float().
    root = Path(parseq_root)
    main = yaml.safe_load((root / "configs" / "main.yaml").read_text(encoding="utf-8"))
    model = yaml.safe_load((root / "configs" / "model" / "parseq.yaml").read_text(encoding="utf-8"))
    hparams = {**main["model"], **model}
    for hydra_key in ("_convert_", "_target_", "name"):
        hparams.pop(hydra_key, None)
    hparams["lr"] = float(hparams["lr"])
    return hparams


def model_hparams(config: ExperimentConfig, charset: str, parseq_root: Path) -> dict:
    # Input: the configuration, the 228-character charset and the PARSeq checkout
    # Output: the keyword arguments of the model's constructor
    hparams = parseq_hparams(parseq_root)
    hparams.update(
        charset_train=model_charset(config, charset),
        charset_test=model_charset(config, charset),
        img_size=list(config.img_size),
        max_label_length=model_max_label_length(config, charset),
        batch_size=config.batch_size,
    )
    if config.lr is not None:
        hparams["lr"] = float(config.lr)
    patch = hparams["patch_size"]
    if config.img_size[0] % patch[0] or config.img_size[1] % patch[1]:
        raise ValueError(f"img_size {config.img_size} is not a multiple of the patch {patch}")
    return hparams


def penalty_label(penalty: float) -> str:
    # Input: a mask penalty; Output: its name in tables and JSON keys ("hard" for infinity)
    return "hard" if math.isinf(penalty) else f"{penalty:g}"


def parameters_record(
    config: ExperimentConfig,
    charset: str,
    seeds: list[int],
    *,
    source_run_dir: str | None = None,
    resume_ckpt: str | None = None,
    smoke_test: bool = False,
) -> dict:
    # Input: the configuration and what the command line added
    # Output: the "parameters" block of run_info.json, with the keys the notebooks wrote
    labels = None if config.penalties is None else [penalty_label(p) for p in config.penalties]
    return {
        "experiment": config.experiment,
        "head": config.head,
        "factorized_context": config.factorized_context,
        "split_sequence": config.split_sequence,
        "model_charset_size": len(model_charset(config, charset)),
        "model_max_label_length": model_max_label_length(config, charset),
        "source_run_dir": source_run_dir,
        "source_experiment": config.source_experiment,
        "syllable_mask_alphas": labels if config.mask_kind == "syllable" else None,
        "mask_top_k": config.mask_top_k,
        "dictionary_betas": labels if config.mask_kind == "dictionary" else None,
        "dictionary_min_count": config.dictionary_min_count,
        "holdout_below": config.holdout_below,
        "img_size": list(config.img_size),
        "seeds": list(seeds),
        "pretrained_init": config.pretrained_init,
        "max_epochs": config.max_epochs,
        "batch_size": config.batch_size,
        "accumulate_grad_batches": config.accumulate_grad_batches,
        "lr": config.lr,
        "lambda_modifier": config.lambda_modifier,
        "lambda_tone": config.lambda_tone,
        "max_label_length": config.max_label_length,
        "augment": config.augment,
        "num_workers": config.num_workers,
        "resume_ckpt": resume_ckpt,
        "smoke_test": smoke_test,
    }
