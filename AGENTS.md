# AGENTS.md

Standing instructions for every AI agent session on this repository. Read this file first. Then read `README.md` (setup, phases) and the files in `docs/` (proposal, frozen decisions). If this file and the proposal PDF disagree, stop and ask the user; do not guess.

## 1. Project summary

- Course: CO3133 Deep Learning and Applications (HCMUT), 40% of the grade. Deadline: Sunday 13 Dec 2026.
- Task: scene text **recognition** only. Input: one-word crop. Output: Vietnamese Unicode string with diacritics. Detection is out of scope.
- Base model: PARSeq (`baudm/parseq`, Apache-2.0). Reused **unmodified** in `third_party/parseq/`.
- Idea: replace PARSeq's single per-position softmax with **three parallel heads** (base letter, modifier/variant, tone); optional factorized previous-token embeddings; optional soft syllable-validity mask at decode.
- Dataset: VinText (CVPR 2021), 2,000 images, ~56k text instances. The splits are the release's folders, by image, not a resampling: `train_images` → train, `test_image` → validation, `unseen_test_images` → test.
- Metrics: DER (main), UDER, DER on intersection, word accuracy, 1-NED. Frozen definitions: `README.md` § "Evaluation protocol (frozen)".
- Deliverables: English LNCS report + reproducible codebase.

## 2. Repository map

| Path | Purpose | Owner |
|---|---|---|
| `configs/charset/` | Charset definitions (228-char baseline; component vocabs) | B, C |
| `configs/experiment/` | One YAML per experiment: `E0_pretrained`, `E0b_pretrained`, `E1_pretrained`, `E2`–`E6`, `E6_E0_pretrained`, `E7_E0_pretrained`, `E7_E2` | B, C |
| `data/raw/` | Original VinText download (ignored) | A |
| `data/interim/` | Word crops and intermediate files (ignored) | A |
| `data/processed/` | Training-ready data (ignored) | A |
| `data/lmdb/<split>/` | LMDB per split in PARSeq's layout (ignored through `*.mdb`) | A |
| `data/splits/` | Split manifests, near-dup groups, rare-combo holdouts (tracked) | A |
| `docs/` | Decision records, hand-over notes, analysis write-ups (files are prefixed with the role that wrote them) | all |
| `notebooks/` | The executed Kaggle notebooks of the validation runs (self-contained, with outputs). New logic goes to `src/` | C |
| `outputs/` | Hydra runs, checkpoints, logs (ignored) | B |
| `reports/figures/`, `reports/paper/` | Report assets and LNCS source | D |
| `results/metrics/` | Per-run and aggregated metrics (tracked) | A |
| `results/predictions/` | Per-word predictions (tracked, no GT), keyed by LMDB index until the `crop_id` mapping exists | A |
| `results/analysis/` | Word-by-word comparison counts and the list of failure examples (tracked, no GT) | C, D |
| `scripts/`, `scripts/slurm/` | CLI entry points; no Slurm job exists yet | B |
| `src/dfstr/data/` | Crop gen, label I/O, datasets, split utilities | A |
| `src/dfstr/labels/` | VN decomposition, `đ` mapping, syllable rules | C |
| `src/dfstr/models/` | Three heads, factorized embeddings, loss, decoding, syllable mask, dictionary | C |
| `src/dfstr/experiments/` | Run layer: config, training, inference, scoring, decode-only sweep, analysis | B, C |
| `src/dfstr/evaluation/` | Metrics, error categories (the paired bootstrap is not written yet) | A |
| `tests/` | Unit tests for frozen definitions | A, C |
| `third_party/` | External code (PARSeq goes in `third_party/parseq/`) | B |

## 3. Hard rules (never break; ask the user if a task seems to require it)

1. **No git commands.** The agent edits files; the user commits. Code may read the commit hash for logging, nothing else.
2. **The agent writes code; the user launches runs.** Provide the exact command (and Slurm script when relevant). Do not start training or evaluation jobs unless the user explicitly asks.
3. **Data license.** Never commit, copy outside `data/`, upload, or paste into prompts/documents: VinText images, crops, LMDB files, or ground-truth transcripts. `results/predictions/` and `results/analysis/` contain predictions, counts and indices only — no GT text. Files that do hold crops or labels (the example CSVs and the gallery pages of section 5) are written under `data/` only; do not open or quote them.
4. **Test set discipline.** Do not read, evaluate on, or tune with the test split until the user declares the configuration frozen. The test run happens once, by member A. The configuration is frozen only when the confirmation table in `docs/C-freeze-proposal.md` is complete. The dictionaries shipped with VinText (`general_dict.txt`, `vn_dictionary.txt`) contain test vocabulary: never use them; the E6 dictionary is built from train labels.
5. **Frozen definitions.** Change only with explicit user approval and a note in `docs/`: NFC normalization and the chosen tone-mark convention (`hòa` vs `hoà`); the 228-character baseline charset; the definition of "base letters"; DER, UDER, DER-on-intersection; error-category priority order; split manifests; seeds 42/43/44; checkpoint-selection rule.
6. **Do not modify `third_party/parseq/`.** Extend by wrapping/subclassing in `src/dfstr/`. If a patch is truly unavoidable, document it in `docs/` and tell the user.
7. **No invented facts.** Never fabricate results, numbers, citations, URLs, or dataset statistics. Mark unverified claims as unverified. Measured values must come from files in `results/`.
8. **Ask before** adding a dependency, changing the split or charset, deviating from the PARSeq training protocol, or changing the experiment matrix.

## 4. Environment and commands

```bash
uv sync                          # core + dev
uv sync --group data             # gdown for VinText
uv sync --group analysis         # matplotlib/seaborn/jupyterlab
uv run pytest                    # tests
uv run ruff check . && uv run ruff format --check .
```

- `dfstr` is not installed (`package = false`): tests find it through `pythonpath = ["src"]`, and every script prepends `src/` to `sys.path`.
- PARSeq: `git submodule update --init`, then install its code only (`uv pip install -e . --no-deps` inside `third_party/parseq`). README Setup step 4 is superseded by `docs/dependency-conflicts.md`; `pyproject.toml` is the only source of versions.
- Tests that need `strhub` are skipped when PARSeq is not importable.

Training and evaluation (give these to the user; rule 2):

```bash
uv run python scripts/train.py    --config configs/experiment/E2.yaml
uv run python scripts/evaluate.py --config configs/experiment/E2.yaml --run-dir <finished run>
uv run python scripts/evaluate.py --config configs/experiment/E6.yaml --run-dir <finished E2 run>   # decode-only
uv run python scripts/analyze_predictions.py --baseline E0_pretrained --model E2
```

`scripts/evaluate.py --split test` runs only with `--frozen-test-run`; a decode-only experiment then also needs `--penalty`. Result files are not overwritten without `--overwrite`.

## 5. State on 11 Dec 2026

- **Done:** data pipeline, orthography tables, metrics (unit-tested); the three-head model, factorized context, syllable mask, dictionary and hold-out code in `src/dfstr/`; validation results of 11 experiments × seeds 42/43/44 in `results/` (trained on Kaggle, copied unchanged).
- **Not done:** the test run; the paired bootstrap; the LMDB index → `crop_id` mapping; Slurm scripts; the table-building script; the evaluation group by text height.
- **Baselines of the report:** `E0_pretrained`, `E0b_pretrained`, `E1_pretrained` (initialised from the released PARSeq weights, as the proposal requires). This is member C's decision of 11 Dec 2026; member B's confirmation is pending. The from-scratch E0/E0b/E1 runs on the branch `feat/e0-pipeline` are not used for comparison.
- **Where to read:** `docs/C-team-tasks.md` (what each member still has to do), `docs/C-freeze-proposal.md` (main comparisons, thresholds, confirmation table), `docs/C-test-handover.md` (checkpoints, rehearsal on validation, test commands), `docs/C-three-head-analysis.md` (validation analysis and failure examples), `docs/A-summarize.md` (audit, split, crop and metric decisions).
- **Notebooks and `src/`:** the notebooks carry their own inlined copy of the model code. A change to the model, the decode-time methods, the hold-out or the training flow goes into both, or the copy that is ahead is named.
- **Stale references:** the README, some module docstrings, `docs/A-summarize.md` and `scripts/a_data_eval.sh` still point to files removed in commit `6d5e7a9` (`docs/data-audit.md`, `docs/crop-pipeline.md`, `docs/evaluation-protocol.md`, `docs/freeze.md`, `scripts/make_charset.py`).

## 6. Conventions

- Refer to team members by role (A, B, C, D), not by name.
- A function carries a leading `# Input: … Output: … How: …` comment block instead of a docstring; a module docstring explains the design decision and its date.
- Validation raises `ValueError` (or a subclass) with the offending value; nothing is silently repaired.
- The metrics score decoded Unicode strings only and do not import model-side code.
- A version conflict is recorded with its resolution in `docs/dependency-conflicts.md`, never resolved silently.
- A reference is added to `reports/paper/references.bib` only with fields copied from a source (rule 7).