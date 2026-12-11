"""From a checkpoint and a dataset to predictions and metric records.
Moved here from the Kaggle notebooks on 10 Dec 2026, decoding unchanged:
- Greedy decoding of the model's final per-position distribution with PARSeq's own tokenizer,
  for every head. A three-head model already returns joint scores over the 228 characters, so
  nothing here knows about the heads; the head diagnostics are the one exception.
- A split-sequence model (E0b) writes base letters and separate marks. Its predictions are put
  back together (recompose) before the frozen metrics see them.
- The split is a name written into the records and file names. Which LMDB store is opened, and
  whether the test split may be touched at all, is decided by the caller (scripts/evaluate.py).
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from dfstr.data.datasets import make_loader
from dfstr.evaluation.metrics import evaluate
from dfstr.experiments.config import ExperimentConfig
from dfstr.experiments.decode_only import reproduces
from dfstr.experiments.scoring import (
    holdout_report,
    metrics_path,
    predictions_path,
    split_sequence_report,
    write_json,
    write_predictions,
)
from dfstr.experiments.training import MODEL_CLASSES
from dfstr.labels.split_sequence import recompose
from dfstr.models.three_head import component_diagnostics

EVAL_BATCH_SIZE = 128
SMOKE_BATCHES = 2  # batches decoded in a smoke test


def pick_device() -> str:
    # Output: "cuda" when a GPU is visible, else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def stamp(device: str) -> dict:
    # Output: the fields every metric record carries about the run that produced it
    return {"torch_version": torch.__version__, "device": device}


@torch.inference_mode()
def predict(model, loader, device: str, max_batches=None) -> tuple[list[str], list[str]]:
    # Input: a model and a labelled loader in dataset order
    # Output: aligned (predictions, references)
    model = model.eval().to(device)
    predictions: list[str] = []
    references: list[str] = []
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        probs = model(images.to(device)).softmax(-1)
        decoded, _ = model.tokenizer.decode(probs)
        predictions.extend(decoded)
        references.extend(labels)
    return predictions, references


def load_model(config: ExperimentConfig, path: str, device: str):
    # Input: the configuration and a checkpoint; Output: the model, in eval mode on the device
    # How: the checkpoint carries its own hyper-parameters; the image size is compared with the
    #      configuration's because the dataset resizes to the configuration's
    model = MODEL_CLASSES[config.head].load_from_checkpoint(path, map_location=device)
    if list(model.hparams.img_size) != list(config.img_size):
        raise ValueError(
            f"checkpoint was trained at {model.hparams.img_size}, the config says {config.img_size}"
        )
    return model.eval().to(device)


def score_checkpoint(
    config: ExperimentConfig,
    path: str,
    kind: str,
    seed: int,
    dataset,
    split: str,
    *,
    device: str,
    held_out: tuple[str, ...] = (),
    max_batches: int | None = None,
) -> tuple[dict, list[str], list[int] | None]:
    # Input: the configuration, a checkpoint and its kind ("best" / "last" / "final"), the
    #        seed, a dataset from make_dataset() and the name of its split; the held-out
    #        combinations of E7, if any
    # Output: the metric record, the NFC predictions in dataset order, and for a
    #         split-sequence model the marks dropped per prediction (else None)
    loader = make_loader(dataset, EVAL_BATCH_SIZE, False, config.num_workers)
    model = load_model(config, path, device)
    predictions, references = predict(model, loader, device, max_batches)
    dropped = None
    if config.split_sequence:
        # The frozen metrics score NFC strings: put the model's tokens back together.
        predictions, references, dropped = recompose(predictions, references)
    record = {
        "experiment": config.experiment,
        "seed": seed,
        "split": split,
        "checkpoint": Path(path).name,
        "checkpoint_kind": kind,
        **stamp(device),
        "metrics": evaluate(predictions, references),
    }
    if held_out:
        record["holdout"] = holdout_report(predictions, references, held_out)
    if config.head == "three":
        record["three_head_diagnostics"] = component_diagnostics(model, loader, device, max_batches)
    if dropped is not None:
        record["split_sequence"] = split_sequence_report(predictions, references, dropped)
    del model
    gc.collect()
    return record, predictions, dropped


def evaluate_checkpoints(
    config: ExperimentConfig,
    seed: int,
    checkpoints: dict[str, str],
    dataset,
    split: str,
    results: Path,
    *,
    device: str,
    held_out: tuple[str, ...] = (),
    smoke_test: bool = False,
) -> dict[str, dict]:
    # Input: one seed's checkpoints (kind -> path), the dataset of a split and results/
    # Output: one record per checkpoint kind, written under results/metrics; the best
    #         checkpoint's predictions go to results/predictions (LMDB index + text, no labels)
    max_batches = SMOKE_BATCHES if smoke_test else None
    records: dict[str, dict] = {}
    for kind, path in checkpoints.items():
        record, predictions, dropped = score_checkpoint(
            config,
            path,
            kind,
            seed,
            dataset,
            split,
            device=device,
            held_out=held_out,
            max_batches=max_batches,
        )
        write_json(metrics_path(results, config.experiment, f"seed{seed}", split, kind), record)
        if kind == "best":
            write_predictions(
                predictions_path(results, config.experiment, seed, split),
                dataset.filtered_index_list,
                predictions,
                None if dropped is None else {"dropped_marks": dropped},
                partial=smoke_test,
            )
        records[kind] = record
    return records


@torch.inference_mode()
def decode_with_mask(
    config: ExperimentConfig,
    seed: int,
    source: dict,
    dataset,
    mask,
    *,
    device: str,
    smoke_test: bool = False,
) -> dict:
    # Input: the configuration, a seed, find_source_run()'s result, the dataset of a split and
    #        the mask (a SyllableMask or a DictionaryRescorer)
    # Output: references, the model's own predictions, and per word the mask's proposals
    # How: one forward pass per batch, decoded exactly as predict() does; the model-only
    #      metrics are compared with the ones the source run stored, to show that checkpoint,
    #      data and decoding line up
    path = source["checkpoints"][seed]
    model = load_model(config, path, device)
    if model.hparams.charset_train != mask.charset:
        raise ValueError("the checkpoint's charset is not the mask's charset")
    loader = make_loader(dataset, EVAL_BATCH_SIZE, False, config.num_workers)
    max_batches = SMOKE_BATCHES if smoke_test else None
    references: list[str] = []
    baseline: list[str] = []
    proposals: list[list] = []
    flagged_runs = 0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        log_probs = model(images.to(device)).float().log_softmax(-1).cpu()
        decoded, _ = model.tokenizer.decode(log_probs.exp())
        for row, expected in zip(log_probs, decoded, strict=True):
            word, found, flagged = mask.propose(row)
            if word != expected:
                raise ValueError("the mask and the tokenizer decode a word differently")
            proposals.append(found)
            flagged_runs += flagged
        baseline.extend(decoded)
        references.extend(labels)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "seed": seed,
        "checkpoint": Path(path).name,
        "indices": dataset.filtered_index_list[: len(baseline)],
        "references": references,
        "baseline": baseline,
        "proposals": proposals,
        "flagged_runs": flagged_runs,
        "words_with_proposal": sum(bool(found) for found in proposals),
        "reproduces_source_metrics": reproduces(
            evaluate(baseline, references), source["stored_metrics"].get(seed)
        ),
    }
