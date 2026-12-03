"""Thin wrapper to set a reproducible seed before invoking PARSeq's train.py.

PARSeq's train.py (third_party/parseq/) has no seed handling of its own, and the
README requires PARSeq to stay unmodified. This script sets the seed first, then
runs train.py in-process so the seed applies before model weight init.

Usage: uv run python scripts/run_train.py <seed> -- <hydra overrides...>
Example: uv run python scripts/run_train.py 42 -- +experiment=E0 trainer.accelerator=cpu trainer.devices=1
"""

import runpy
import sys
from pathlib import Path

import pytorch_lightning as pl

PARSEQ_DIR = Path(__file__).resolve().parent.parent / "third_party" / "parseq"
PARSEQ_TRAIN = PARSEQ_DIR / "train.py"


def main():
    if len(sys.argv) < 2:
        print("Usage: run_train.py <seed> -- <hydra overrides...>", file=sys.stderr)
        sys.exit(1)

    seed = int(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "--":
        hydra_args = sys.argv[3:]
    else:
        hydra_args = sys.argv[2:]

    pl.seed_everything(seed, workers=True)

    # train.py does `from strhub...`, which only resolves if PARSEQ_DIR is on sys.path
    # (normally true when running `python third_party/parseq/train.py` directly).
    sys.path.insert(0, str(PARSEQ_DIR))
    if any(arg == "+experiment=E0b" or arg == "experiment=E0b" for arg in hydra_args):
        from dfstr.data.nfd_patch import apply

        apply()
    sys.argv = ["train.py", *hydra_args]
    runpy.run_path(str(PARSEQ_TRAIN), run_name="__main__")


if __name__ == "__main__":
    main()
