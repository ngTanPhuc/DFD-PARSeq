"""Evaluate a PARSeq checkpoint on a split (default: validation), writing DER/UDER/word
accuracy and the diacritic error-category breakdown to results/metrics/.

PARSeq's own train.py/read.py are reused unmodified; this script only wires them to
dfstr's frozen metrics (src/dfstr/evaluation/metrics.py), per README "Evaluation protocol".

Usage:
    uv run python scripts/evaluate_checkpoint.py \
        --checkpoint outputs/parseq/.../checkpoints/last.ckpt \
        --split validation \
        --seed 42 \
        --experiment E0 \
        --out results/metrics/E0_seed42_validation.json
"""

from __future__ import annotations

import argparse
import json
import unicodedata
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
PARSEQ_DIR = REPO_ROOT / "third_party" / "parseq"
sys.path.insert(0, str(PARSEQ_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from strhub.data.dataset import LmdbDataset  # noqa: E402
from strhub.data.module import SceneTextDataModule  # noqa: E402
from strhub.models.utils import load_from_checkpoint  # noqa: E402

from dfstr.evaluation.metrics import evaluate  # noqa: E402


def git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def run_inference(model, dataset, device: str, batch_size: int = 128) -> tuple[list[str], list[str]]:
    # Input: a loaded PARSeq LightningModule and an LmdbDataset
    # Output: aligned (predictions, references) over the whole dataset, in dataset order
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    predictions: list[str] = []
    references: list[str] = []
    model = model.eval().to(device)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            probs = model(images).softmax(-1)
            preds, _ = model.tokenizer.decode(probs)
            predictions.extend(preds)
            references.extend(labels)
    return predictions, references


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to a PARSeq .ckpt file")
    parser.add_argument(
        "--lmdb-root",
        default=str(REPO_ROOT / "data" / "lmdb_parseq"),
        help="Root holding train/val/test LMDB stores (see configs/dataset/vintext.yaml)",
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--experiment", default="E0")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", required=True, help="Where to write the metrics JSON")
    args = parser.parse_args()

    if args.experiment == "E0b":
        from dfstr.data.nfd_patch import apply

        apply()

    model = load_from_checkpoint(args.checkpoint)
    transform = SceneTextDataModule.get_transform(model.hparams.img_size)

    split_dir = "val" if args.split == "validation" else "test"
    dataset = LmdbDataset(
        str(Path(args.lmdb_root) / split_dir),
        model.hparams.charset_test,
        model.hparams.max_label_length,
        min_image_dim=0,
        remove_whitespace=True,
        normalize_unicode=args.experiment == "E0b",
        transform=transform,
    )
    print(f"Loaded {len(dataset)} samples from {split_dir}")

    predictions, references = run_inference(model, dataset, args.device, args.batch_size)
    if args.experiment == "E0b":
        predictions = [unicodedata.normalize("NFC", p) for p in predictions]
        references = [unicodedata.normalize("NFC", r) for r in references]
    metrics = evaluate(predictions, references)

    record = {
        "experiment": args.experiment,
        "seed": args.seed,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "commit_hash": git_commit_hash(),
        "torch_version": torch.__version__,
        "device": args.device,
        "metrics": metrics,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
