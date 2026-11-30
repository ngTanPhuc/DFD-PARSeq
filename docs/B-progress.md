# Role B progress — PARSeq setup & E0 pipeline

## Setup (Phase 0)
- Added PARSeq as git submodule `third_party/parseq`, pinned to commit `1902db043c029a7e03a3818c616c06600af574be`.
- Resolved dependency conflicts (torch/numpy/opencv versions, imgaug/numpy2 incompatibility) — see `docs/dependency-conflicts.md`.
- Verified PARSeq (`strhub`) runs correctly against repo's unified dependency versions via `read.py` smoke test.

## E0 pipeline (charset, dataset, experiment config)
- Built 228-char Vietnamese charset config: `configs/charset/vietnamese_228.yaml` (extracted from `configs/charset/baseline.txt`).
- Dataset config: `configs/dataset/vintext.yaml`.
- Experiment config: `configs/experiment/E0.yaml` (img_size 128x32, max_label_length 25).
- Wrapper script `scripts/run_train.py` injects `pl.seed_everything(seed)` before calling PARSeq's unmodified `train.py` via `runpy`.
- Evaluation script `scripts/evaluate_checkpoint.py` runs inference + computes DER/UDER/word-accuracy/1-NED via `dfstr.evaluation.metrics.evaluate()` (frozen metrics owned by role D/A).

## Training environment: Kaggle GPU (moved from local CPU — too slow for deadline)
- Code + LMDB data uploaded as 2 private Kaggle datasets.
- PARSeq submodule cloned fresh inside the Kaggle notebook (pinned to same commit) since the zipped `.git` only carried the submodule pointer.
- imgaug/numpy2 incompatibility fixed via a runtime monkeypatch (recreating `np.sctypes`) — can't easily downgrade numpy on Kaggle's base image like we did locally.
- Training run as a Kaggle "Save & Run All (Commit)" (headless background execution), not an interactive session — required for true overnight/unattended runs.

## Known issues / gotchas (for anyone reproducing)
- `val_check_interval` must be ≤ steps-per-epoch (= dataset_size / batch_size). Caused a crash when `batch_size=192` dropped steps/epoch to 134 but `val_check_interval` was left at 200 (value tuned for the earlier `batch_size=16` CPU run).
- PARSeq's `load_from_checkpoint()` infers the model class from a keyword (e.g. "parseq") **in the checkpoint's file path**, not from its contents. Checkpoints downloaded from Kaggle and placed in a differently-named folder (e.g. `outputs/kaggle_E0_seed42/`) fail to load until the path contains "parseq" (renamed to `outputs/parseq_kaggle_seed42/`).
- Kaggle's log viewer can show a stale/cached view while a Commit is actually still progressing — refresh the page before concluding a run is stuck.
- Downloaded `.ckpt` files appear as `.zip` in the browser (PyTorch's checkpoint format is itself a zip container) — do **not** `unzip` them; just rename the extension back to `.ckpt`.

## E0 results — seed 42 (validation split)
Checkpoint: Kaggle GPU T4, 20 epochs, batch_size=192, ~38 min wall-clock.

| Metric | Value |
|---|---|
| word_accuracy | 0.1210 (869/7184) |
| DER | 0.0 |
| UDER | 0.0 |
| 1-NED | 0.3009 |
| modifier_accuracy | 1.0 |
| tone_accuracy | 1.0 |

Full record: `results/metrics/E0_seed42_validation_last.json`.

Note: low word accuracy is expected for a from-scratch baseline (no pretrained backbone) after only 20 epochs on ~25.7k training crops with a 228-char Vietnamese charset — this is the E0 baseline number, not a final result. DER=0 here because the model's errors are all-or-nothing at the word level (no case yet of a correct base letter with wrong diacritic).

## Next steps
- Run seeds 43, 44 on Kaggle (same pipeline, same configs, only seed changes) to complete E0's 3-seed requirement.
- Aggregate seed 42/43/44 into mean ± std (and paired bootstrap per README's evaluation protocol).
- Start E0b, E1, E6 (none started yet).
