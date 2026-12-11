"""What a run needs from the machine: PARSeq's code, a device, and a record of both.
Moved here from the environment cell of the Kaggle notebooks on 10 Dec 2026.
- Nothing is installed or downloaded here. The notebooks installed missing packages and cloned
  PARSeq themselves; in the repository that is the job of `uv sync` and of the submodule at
  third_party/parseq (docs/dependency-conflicts.md).
- RandAugment needs imgaug, which still reads np.sctypes; NumPy 2.0 removed it. The notebooks
  put the attribute back before training and so does patch_numpy_for_imgaug(). The patch lives
  in the process that applies it: DataLoader workers inherit it when they are forked (Linux)
  and lose it when they are spawned (Windows, macOS), which workers_keep_numpy_patch() reports.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import platform
import subprocess
import sys
from pathlib import Path

PARSEQ_COMMIT = "1902db043c029a7e03a3818c616c06600af574be"  # pinned in the project README


def checked_out_commit(path: Path) -> str:
    # Input: a folder; Output: the commit of the git checkout rooted exactly there, else "unknown"
    path = Path(path)
    try:
        top = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if Path(top).resolve() != path.resolve():
            return "unknown"
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def use_parseq(parseq_dir: Path) -> Path:
    # Input: the PARSeq checkout; Output: the same folder, with `strhub` importable
    # How: an installed strhub (uv pip install -e . --no-deps) is used as it is; otherwise the
    #      checkout goes on sys.path. The checkout is needed either way: PARSeq's
    #      hyper-parameters are read from its configs/ folder.
    root = Path(parseq_dir)
    if not (root / "configs" / "main.yaml").is_file() or not (root / "strhub").is_dir():
        raise FileNotFoundError(
            f"{str(root)!r} is not a PARSeq checkout (no configs/main.yaml or strhub/); "
            "run `git submodule update --init` or pass --parseq-dir"
        )
    if importlib.util.find_spec("strhub") is None:
        sys.path.insert(0, str(root.resolve()))
    return root


def patch_numpy_for_imgaug() -> bool:
    # Output: whether np.sctypes had to be put back (it is there afterwards either way)
    import numpy as np

    if hasattr(np, "sctypes"):
        return False
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void],
    }
    return True


def workers_keep_numpy_patch() -> bool:
    # Output: whether DataLoader workers see what patch_numpy_for_imgaug() did in this process
    return multiprocessing.get_start_method() == "fork"


def check_augmentation(augment: bool, num_workers: int) -> None:
    # Input: the run's augmentation switch and worker count
    # Output: nothing; np.sctypes is patched when augmentation needs it
    # How: a run whose workers would lose the patch is refused instead of failing in a worker
    if not augment:
        return
    if importlib.util.find_spec("imgaug") is None:
        raise ModuleNotFoundError(
            "augment is on and PARSeq's RandAugment needs imgaug, which is not installed "
            "(docs/dependency-conflicts.md, 10 Dec 2026)"
        )
    if patch_numpy_for_imgaug() and num_workers > 0 and not workers_keep_numpy_patch():
        raise ValueError(
            "this NumPy has no np.sctypes and DataLoader workers are spawned on this platform, "
            f"so the {num_workers} workers would not see the patch imgaug needs: "
            "run with num_workers=0 here, or train on Linux"
        )


def environment_report(parseq_dir: Path, repo_root: Path) -> dict:
    # Input: the PARSeq checkout and the repository root
    # Output: library versions, hardware and the two commits, for run_info.json
    import numpy as np
    import pytorch_lightning as pl
    import timm
    import torch
    import torchvision

    use_gpu = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pytorch_lightning": pl.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "parseq_commit": checked_out_commit(parseq_dir),
        "source_commit": checked_out_commit(repo_root),
        "gpu": torch.cuda.get_device_name(0) if use_gpu else None,
        "gpu_count": torch.cuda.device_count() if use_gpu else 0,
    }
