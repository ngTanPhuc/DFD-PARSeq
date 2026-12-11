"""Datasets and loaders for training and evaluation, over PARSeq's own LmdbDataset.
Moved here from the Kaggle notebooks on 10 Dec 2026, behaviour unchanged:
- Samples are selected the same way in every experiment, by PARSeq's own rule: whitespace
  removed, no ASCII folding, a label longer than max_label_length dropped, characters outside
  the 228-character charset removed from the label (the sample goes only when nothing is left).
  That is the label handling of E0. A split-sequence model (E0b) gets its labels rewritten only
  after that selection, so every experiment scores the same words.
- PARSeq's dataset class is used as it is (third_party/parseq is not modified). Its label list
  and LMDB index list are plain attributes; the split rewrite and the hold-out of E7 replace
  them after the dataset is built.
- PARSeq is imported only where a dataset is built, so the hold-out filter can be used and
  tested without it.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from torch.utils.data import DataLoader

from dfstr.data.holdout import (
    check_holdout,
    combination_counts,
    component_support,
    has_combination,
    select_holdout,
)
from dfstr.labels.split_sequence import split_text


def find_lmdb(folder: str | Path) -> str:
    # Input: a folder; Output: the one folder inside it (or itself) that holds a data.mdb
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"LMDB folder {str(folder)!r} does not exist")
    stores = sorted(path.parent for path in root.rglob("data.mdb"))
    if len(stores) != 1:
        raise ValueError(f"expected one data.mdb under {str(folder)!r}, found {len(stores)}")
    return str(stores[0])


def stored_samples(lmdb_dir: str) -> int:
    # Input: an LMDB folder; Output: the number of samples the store says it holds
    # How: PARSeq's `num-samples` entry; nothing else is read
    import lmdb

    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            return int(txn.get(b"num-samples"))
    finally:
        env.close()


def kept_labels(lmdb_dir: str, charset: str, max_label_length: int) -> tuple[list[int], list[str]]:
    # Input: an LMDB folder, the charset and the longest label kept
    # Output: the 1-based LMDB indices make_dataset() keeps and their labels, as it hands them
    #         to a model (its filtered_index_list and nfc_labels)
    # How: the selection rule of the module docstring, written out: whitespace removed, a label
    #      longer than max_label_length dropped, characters outside the charset removed, a label
    #      with nothing left dropped. Only labels are read, so no image is decoded and PARSeq is
    #      not needed. A prediction file lists the same indices; comparing them is the check
    #      that this copy of the rule and PARSeq's agree.
    import lmdb

    known = set(charset)
    indices, labels = [], []
    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            for index in range(1, int(txn.get(b"num-samples")) + 1):
                stored = txn.get(f"label-{index:09d}".encode())
                if stored is None:
                    raise ValueError(f"the store has no label for index {index}")
                label = "".join(stored.decode().split())
                if len(label) > max_label_length:
                    continue
                label = "".join(char for char in label if char in known)
                if label:
                    indices.append(index)
                    labels.append(label)
    finally:
        env.close()
    return indices, labels


def stored_images(lmdb_dir: str, indices) -> dict[int, bytes]:
    # Input: an LMDB folder and 1-based sample indices
    # Output: index -> the stored image file's bytes (the encoded crop, not decoded)
    import lmdb

    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin() as txn:
            found = {int(index): txn.get(f"image-{int(index):09d}".encode()) for index in indices}
    finally:
        env.close()
    missing = [index for index, data in found.items() if data is None]
    if missing:
        raise ValueError(f"the store has no image for index {missing[0]}")
    return found


def make_dataset(
    lmdb_dir: str,
    charset: str,
    img_size,
    max_label_length: int,
    augment: bool,
    split_sequence: bool = False,
):
    # Input: an LMDB folder and the label/charset settings; Output: PARSeq's LmdbDataset
    # How: resizing to img_size happens here, in the transform. With split_sequence the kept
    #      labels are rewritten as split sequences. The NFC labels stay available as
    #      dataset.nfc_labels, whatever the model's own labels are.
    from strhub.data.dataset import LmdbDataset
    from strhub.data.module import SceneTextDataModule

    dataset = LmdbDataset(
        lmdb_dir,
        charset,
        max_label_length,
        min_image_dim=0,
        remove_whitespace=True,
        normalize_unicode=False,
        transform=SceneTextDataModule.get_transform(tuple(img_size), augment),
    )
    dataset.nfc_labels = list(dataset.labels)
    if split_sequence:
        split_labels = [split_text(label) for label in dataset.labels]
        for position, (label, split) in enumerate(zip(dataset.labels, split_labels, strict=True)):
            if unicodedata.normalize("NFC", split) != label:
                raise ValueError(
                    f"label at position {position} does not survive the NFD round trip"
                )
        dataset.labels = split_labels
    return dataset


def apply_holdout(dataset, combinations: frozenset[str]) -> int:
    # Input: a dataset from make_dataset() and the held-out combinations (E7)
    # Output: the number of samples removed; the dataset keeps the labels that write none
    # How: the label lists and the LMDB index list are filtered together, and PARSeq's own
    #      sample count is updated; the dataset class itself is not touched
    keep = [not has_combination(label, combinations) for label in dataset.nfc_labels]
    for name in ("labels", "nfc_labels", "filtered_index_list"):
        values = getattr(dataset, name)
        if len(values) != len(keep):
            raise ValueError(f"dataset.{name} has {len(values)} entries for {len(keep)} labels")
        setattr(dataset, name, [value for value, kept in zip(values, keep, strict=True) if kept])
    dataset.num_samples = len(dataset.labels)
    if len(dataset) != len(dataset.labels):
        raise ValueError("the dataset does not count its samples the way apply_holdout expects")
    return keep.count(False)


def holdout_combinations(train_labels: list[str], charset: str, below: int) -> dict:
    # Input: the NFC train labels before any hold-out, the charset and the threshold of E7
    # Output: the held-out combinations (rarest first) and the train occurrences of every
    #         combination. Characters of the charset and counts, no transcript.
    # How: the rule reads the train labels only
    counts = combination_counts(train_labels, charset)
    held = select_holdout(counts, below)
    if not held:
        raise ValueError(f"no combination is seen fewer than {below} times in train")
    return {"combinations": held, "counts": counts}


def hold_out_train(train_dataset, charset: str, below: int) -> dict:
    # Input: the train dataset, the charset and the threshold of E7
    # Output: what the hold-out did, for run_info.json; the dataset loses the words that write
    #         a held-out combination
    # How: a threshold that leaves no train example of a held-out combination's modifier or
    #      tone is refused (check_holdout), as is one that empties the train split
    before = len(train_dataset)
    chosen = holdout_combinations(train_dataset.nfc_labels, charset, below)
    held = chosen["combinations"]
    support_before = component_support(train_dataset.nfc_labels)
    removed = apply_holdout(train_dataset, frozenset(held))
    support_left = component_support(train_dataset.nfc_labels)
    check_holdout(held, support_left)
    if any(has_combination(label, frozenset(held)) for label in train_dataset.nfc_labels):
        raise ValueError("a held-out combination is still in the train labels")
    if len(train_dataset) == 0:
        raise ValueError("the hold-out removed every train sample")
    return {
        "below": below,
        "combinations": list(held),
        "train_occurrences": {combination: chosen["counts"][combination] for combination in held},
        "train_combinations": len(chosen["counts"]),
        "train_samples_before": before,
        "train_samples_removed": removed,
        "component_support_before": support_before,
        "component_support_left": support_left,
    }


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    # Input: a dataset; Output: a loader configured like SceneTextDataModule's
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=True,
    )
