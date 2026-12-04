"""Monkeypatch PARSeq's LmdbDataset label preprocessing for the E0b "split-sequence"
experiment: instead of PARSeq's default normalize_unicode behavior (NFKD + strip to ASCII,
which destroys Vietnamese diacritics), decompose each label into NFD (base letter +
separate combining modifier/tone marks) and keep every character. PARSeq's own code in
third_party/parseq/ is not modified; this patches the class at runtime, called explicitly
by scripts/run_train.py / the Kaggle training script for the E0b experiment only.
"""
from __future__ import annotations

import io
import unicodedata

from PIL import Image


def _preprocess_labels_nfd(self, charset, remove_whitespace, normalize_unicode, max_label_len, min_image_dim):
    from strhub.data.utils import CharsetAdapter  # same helper PARSeq itself uses

    charset_adapter = CharsetAdapter(charset)
    with self._create_env() as env, env.begin() as txn:
        num_samples = int(txn.get('num-samples'.encode()))
        if self.unlabelled:
            return num_samples
        for index in range(num_samples):
            index += 1  # lmdb starts with 1
            label_key = f'label-{index:09d}'.encode()
            label = txn.get(label_key).decode()
            if remove_whitespace:
                label = ''.join(label.split())
            if normalize_unicode:
                # NFD split: base letter + combining modifier/tone marks as separate
                # tokens, nothing discarded (unlike PARSeq's default NFKD+ascii strip).
                label = unicodedata.normalize('NFD', label)
            if len(label) > max_label_len:
                continue
            label = charset_adapter(label)
            if not label:
                continue
            if min_image_dim > 0:
                img_key = f'image-{index:09d}'.encode()
                buf = io.BytesIO(txn.get(img_key))
                w, h = Image.open(buf).size
                if w < self.min_image_dim or h < self.min_image_dim:
                    continue
            self.labels.append(label)
            self.filtered_index_list.append(index)
    return len(self.labels)


def apply():
    """Call once, before building the datamodule/trainer, to activate NFD-split labels."""
    from strhub.data.dataset import LmdbDataset

    LmdbDataset._preprocess_labels = _preprocess_labels_nfd
    print("NFD label patch applied (E0b: split-sequence baseline).")
