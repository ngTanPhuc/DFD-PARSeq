"""Training one seed, rebuilt from PARSeq's train.py without Hydra.
Moved here from the Kaggle notebooks on 10 Dec 2026; the protocol is the one those runs used:
- seed first, then the model; OneCycle AdamW (in PARSeq's BaseSystem); stochastic weight
  averaging from 75 % of the epochs; gradient clipping at 20; mixed precision on GPU; validation
  every epoch; the three best checkpoints by validation word accuracy plus the last one.
- A third checkpoint, final.ckpt, holds the weights in memory when fit() returns, after the SWA
  callback has finished. "best" is the frozen protocol's choice.
- Head "single" is PARSeq exactly as released (strhub.models.parseq.system.PARSeq), the
  same-conditions baseline of the three-head model; its checkpoints load with that class.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, StochasticWeightAveraging
from pytorch_lightning.loggers import CSVLogger
from strhub.models.parseq.system import PARSeq

from dfstr.data.datasets import make_loader
from dfstr.experiments.config import ExperimentConfig
from dfstr.models.pretrained import fetch_pretrained_state, load_pretrained_partial
from dfstr.models.three_head import ThreeHeadPARSeq

SWA_EPOCH_START = 0.75  # as in PARSeq's train.py

#: head -> Lightning module.
MODEL_CLASSES = {"three": ThreeHeadPARSeq, "single": PARSeq}


def _annealing_cos(start, end, pct):
    # Copied from PARSeq's train.py (Apache-2.0), itself copied from OneCycleLR.
    cos_out = math.cos(math.pi * pct) + 1
    return end + (start - end) / 2.0 * cos_out


def get_swa_lr_factor(warmup_pct, swa_epoch_start, div_factor=25, final_div_factor=1e4) -> float:
    # Copied from PARSeq's train.py (Apache-2.0): the SWA LR factor under the OneCycleLR schedule.
    total_steps = 1000
    start_step = int(total_steps * warmup_pct) - 1
    end_step = total_steps - 1
    step_num = int(total_steps * swa_epoch_start) - 1
    pct = (step_num - start_step) / (end_step - start_step)
    return _annealing_cos(1, 1 / (div_factor * final_div_factor), pct)


def build_model(config: ExperimentConfig, hparams: dict) -> PARSeq:
    # Input: the configuration and the model hyper-parameters; Output: a freshly initialized model
    # How: the loss weights and factorized_context exist only in the three-head model; head
    #      "single" ignores them
    if config.head == "three":
        return ThreeHeadPARSeq(
            lambda_modifier=config.lambda_modifier,
            lambda_tone=config.lambda_tone,
            factorized_context=config.factorized_context,
            **hparams,
        )
    return PARSeq(**hparams)


def run_dir(work_dir: Path, experiment: str, seed: int) -> Path:
    # Output: the folder of one seed's checkpoints and training log
    return Path(work_dir) / "outputs" / f"{experiment}_seed{seed}"


class EpochTimer(pl.Callback):
    # Prints progress as plain stdout lines (one every `every_n_steps` training steps, one per
    # finished epoch) and keeps the epoch timings for the run_info file.
    # Why plain lines: Lightning's progress bar is switched off in train_one_seed. It does not
    #      reach the log of a background or batch job.
    # How: an epoch runs from one on_train_epoch_start to the next (to on_train_end for the last
    #      one), so its total includes writing the checkpoints; "other" is what is left after
    #      the training batches and the validation pass. "waiting for data" is the time between
    #      the end of one step and the start of the next: the loader, not the GPU, was busy.

    def __init__(self, every_n_steps: int = 50) -> None:
        self.every_n_steps = every_n_steps
        self.epochs: list[dict] = []
        self._fit_start = 0.0
        self._epoch_start = 0.0
        self._val_start = 0.0
        self._step_end = 0.0
        self._data_wait = 0.0
        self._open: dict | None = None

    def _close(self, trainer) -> None:
        if self._open is None:
            return
        now = time.time()
        row, self._open = self._open, None
        row["total_seconds"] = now - self._epoch_start
        row["other_seconds"] = row["total_seconds"] - row["train_seconds"] - row["val_seconds"]
        self.epochs.append(row)
        mean = sum(item["total_seconds"] for item in self.epochs) / len(self.epochs)
        left = (trainer.max_epochs - row["epoch"] - 1) * mean / 60
        elapsed = (now - self._fit_start) / 60
        print(
            f"epoch {row['epoch'] + 1:>2}/{trainer.max_epochs}: {row['total_seconds']:5.0f} s "
            f"(train {row['train_seconds']:.0f}, validation {row['val_seconds']:.0f}, "
            f"other {row['other_seconds']:.0f}) | val_accuracy {row['val_accuracy']:6.2f} % | "
            f"elapsed {elapsed:.1f} min, about {left:.0f} min left",
            flush=True,
        )

    def on_fit_start(self, trainer, pl_module) -> None:
        self._fit_start = time.time()

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._close(trainer)
        self._epoch_start = self._step_end = time.time()
        self._data_wait = 0.0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        self._data_wait += time.time() - self._step_end

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._step_end = time.time()
        done = batch_idx + 1
        if done % self.every_n_steps == 0:
            spent = self._step_end - self._epoch_start
            print(
                f"  epoch {trainer.current_epoch + 1:>2} step {done:>4}/"
                f"{trainer.num_training_batches}: {spent / done:.2f} s/step, "
                f"of which {self._data_wait / done:.2f} waiting for data",
                flush=True,
            )

    def on_validation_start(self, trainer, pl_module) -> None:
        self._val_start = time.time()

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        now = time.time()
        accuracy = trainer.callback_metrics.get("val_accuracy")
        self._open = {
            "epoch": trainer.current_epoch,
            "train_seconds": self._val_start - self._epoch_start,
            "data_wait_seconds": self._data_wait,
            "val_seconds": now - self._val_start,
            "val_accuracy": float("nan") if accuracy is None else float(accuracy),
        }

    def on_train_end(self, trainer, pl_module) -> None:
        self._close(trainer)


def train_one_seed(
    config: ExperimentConfig,
    seed: int,
    hparams: dict,
    train_dataset,
    val_dataset,
    work_dir: Path,
    *,
    resume_ckpt: str | None = None,
    pretrained_path: str | None = None,
    smoke_test: bool = False,
) -> dict:
    # Input: the configuration, a seed, the model hyper-parameters, the two datasets and the
    #        folder that holds outputs/; optionally a checkpoint to resume from, a local file
    #        with PARSeq's released weights, and the smoke-test switch (three train batches,
    #        two validation batches, two epochs)
    # Output: checkpoint paths (best by validation word accuracy, last, final) and timings
    # How: see the module docstring. A resumed run skips the pretrained load.
    out = run_dir(work_dir, config.experiment, seed)
    use_gpu = torch.cuda.is_available()
    pl.seed_everything(seed, workers=True)
    model = build_model(config, hparams)
    pretrained_report = None
    if config.pretrained_init is not None and resume_ckpt is None:
        state = fetch_pretrained_state(config.pretrained_init, pretrained_path)
        pretrained_report = load_pretrained_partial(model.model, state)
        print(
            f"pretrained '{config.pretrained_init}': {len(pretrained_report['loaded'])} tensors "
            f"loaded, resized {pretrained_report['resized']}, partly "
            f"{pretrained_report['partial']}, fresh {pretrained_report['fresh']}"
        )

    checkpoint = ModelCheckpoint(
        dirpath=out / "checkpoints",
        monitor="val_accuracy",
        mode="max",
        save_top_k=3,
        save_last=True,
        filename="{epoch}-{step}-{val_accuracy:.4f}-{val_NED:.4f}",
    )
    swa_lr = hparams["lr"] * get_swa_lr_factor(hparams["warmup_pct"], SWA_EPOCH_START)
    limits = {"limit_train_batches": 3, "limit_val_batches": 2} if smoke_test else {}
    if use_gpu:
        bf16 = torch.get_autocast_gpu_dtype() is torch.bfloat16
        precision = "bf16-mixed" if bf16 else "16-mixed"
    else:
        precision = "32-true"
    timer = EpochTimer(every_n_steps=1 if smoke_test else 50)
    trainer = pl.Trainer(
        max_epochs=2 if smoke_test else config.max_epochs,
        accelerator="gpu" if use_gpu else "cpu",
        devices=1,
        precision=precision,
        gradient_clip_val=20,
        accumulate_grad_batches=config.accumulate_grad_batches,
        check_val_every_n_epoch=1,
        logger=CSVLogger(str(out), name="", version=""),
        callbacks=[timer, checkpoint, StochasticWeightAveraging(swa_lr, SWA_EPOCH_START)],
        enable_model_summary=False,
        enable_progress_bar=False,  # EpochTimer prints plain lines instead
        log_every_n_steps=1 if smoke_test else 50,
        **limits,
    )
    started = time.time()
    trainer.fit(
        model,
        make_loader(train_dataset, hparams["batch_size"], True, config.num_workers),
        make_loader(val_dataset, hparams["batch_size"], False, config.num_workers),
        ckpt_path=resume_ckpt,
    )
    seconds = time.time() - started
    # The weights in memory when fit() returns, after the SWA callback has finished its work.
    final_path = out / "checkpoints" / "final.ckpt"
    trainer.save_checkpoint(final_path)
    result = {
        "seed": seed,
        "run_dir": str(out),
        "train_seconds": seconds,
        "epoch_timings": timer.epochs,
        "epochs_run": trainer.current_epoch,
        "global_step": trainer.global_step,
        "best_val_accuracy": float(checkpoint.best_model_score),
        "checkpoints": {
            "best": checkpoint.best_model_path,
            "last": checkpoint.last_model_path,
            "final": str(final_path),
        },
        "pretrained_report": pretrained_report,
    }
    del trainer, model
    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()
    return result
