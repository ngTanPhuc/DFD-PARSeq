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

## Critical bug found and fixed (2026-12-03)

`data.normalize_unicode` defaulted to `true` in PARSeq's `configs/main.yaml`, which runs
`unicodedata.normalize('NFKD', label).encode('ascii', 'ignore').decode()` on every label —
this **strips all Vietnamese diacritics** before the label is used for training AND for
ground-truth comparison during evaluation. The initial E0 run (seeds 42/43/44, see git
history) was trained and evaluated entirely on diacritic-stripped labels, which is why
DER/UDER were exactly 0.0 and modifier/tone accuracy were exactly 1.0 for every seed —
there were no diacritics left to get wrong on either side of the comparison.

Fix: added `normalize_unicode: false` to `configs/experiment/E0.yaml`'s `data:` block, and
changed the same flag in `scripts/evaluate_checkpoint.py`. Re-ran all 3 seeds after the fix.
Confirmed working: sample counts in the data loader changed slightly (25713→25722 train,
7184→7191 validation) since fewer labels now get entirely emptied out by the stripping step,
and error_categories are no longer uniformly zero.

## E0 results — validation split (seeds 42, 43, 44), post-fix

Training: Kaggle GPU T4, 20 epochs, batch_size=192, ~38-42 min per seed.

| Metric | Mean | Std |
|---|---|---|
| Word accuracy | 3.99% | ±3.63% |
| DER | 13.02% | ±7.03% |
| UDER | 0.79% | ±0.71% |
| 1-NED | 14.04% | ±6.33% |
| Modifier accuracy | 95.73% | ±3.73% |
| Tone accuracy | 88.07% | ±6.23% |

Per-seed base_accuracy: seed42=8.93%, seed43=5.13%, seed44=0.28%. Seed 44's training run
converged much worse than the other two (confirmed via Kaggle log: completed cleanly, 20
epochs, exit code 0, no NaN/crash — this is genuine training instability for that seed, not
a pipeline bug). This is reported as-is; it is not excluded, and the high std reflects a
real finding about this baseline's training stability with only 20 epochs from scratch.

Full per-seed records: `results/metrics/E0_seed{42,43,44}_validation_fixed.json`.
Aggregate: `results/metrics/E0_aggregate_validation_fixed.json`.

Superseded (invalid, kept only for the record of the bug): the original
`E0_seed{42,43,44}_validation*.json` and `E0_aggregate_validation.json` files have been
removed from the repo; see git history (commit fixing `normalize_unicode`) for their values
and the finding above for why they are invalid.


## Next steps
- Start E0b, E1, E6 (none started yet).
