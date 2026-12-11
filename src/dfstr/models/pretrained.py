"""Partial load of PARSeq's released weights. PARSeq's own loader is strict, so it fails as soon as
the charset (hence the output head and the token embedding) differs from the 94-character one.
This loader is not specific to the three-head model: the 228-character baseline can use it too.
PARSeq (strhub) is imported only where the released weights are fetched, so the loading
rules can be used and tested without it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

#: Input size of the released "parseq" weights; with the 4x8 patch that is an 8x16 grid.
PRETRAINED_IMG_SIZE = (32, 128)


def resize_pos_embed(
    pos_embed: Tensor, old_grid: tuple[int, int], new_grid: tuple[int, int]
) -> Tensor:
    # Input: (1, old_h * old_w, C) position embeddings; Output: (1, new_h * new_w, C)
    # How: lay the tokens back on their 2-D grid and interpolate bicubically
    channels = pos_embed.shape[-1]
    if pos_embed.shape[1] != old_grid[0] * old_grid[1]:
        raise ValueError(
            f"pos_embed has {pos_embed.shape[1]} tokens, grid {old_grid} expects another"
        )
    grid = pos_embed.reshape(1, old_grid[0], old_grid[1], channels).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=new_grid, mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], channels)


def load_pretrained_partial(
    model: nn.Module,
    state_dict: dict[str, Tensor],
    *,
    skip_prefixes: tuple[str, ...] = ("head.", "text_embed."),
    pretrained_img_size: tuple[int, int] = PRETRAINED_IMG_SIZE,
) -> dict[str, list[str]]:
    # Input: the inner PARSeq module (system.model) and a released state dict
    # Output: which keys were loaded, resized, skipped, and left at their fresh initialization
    # How: everything outside skip_prefixes must match by name and shape. Two tensors may adapt:
    #      encoder.pos_embed is interpolated to the new patch grid, and pos_queries (one query per
    #      decoding step) keeps the pretrained rows of the steps both models have when
    #      max_label_length differs, the further steps staying fresh. Any other mismatch is an
    #      error, never silently skipped.
    own = model.state_dict()
    report: dict[str, list[str]] = {
        "loaded": [],
        "resized": [],
        "partial": [],
        "skipped": [],
        "fresh": [],
    }
    selected: dict[str, Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith(skip_prefixes):
            report["skipped"].append(key)
            continue
        if key not in own:
            raise ValueError(f"pretrained key {key!r} does not exist in the model")
        if value.shape != own[key].shape:
            if key == "encoder.pos_embed":
                patch = model.encoder.patch_embed.patch_size
                old_grid = (pretrained_img_size[0] // patch[0], pretrained_img_size[1] // patch[1])
                value = resize_pos_embed(
                    value, old_grid, tuple(model.encoder.patch_embed.grid_size)
                )
                report["resized"].append(key)
            elif key == "pos_queries":
                steps = min(value.shape[1], own[key].shape[1])
                merged = own[key].clone()
                merged[:, :steps] = value[:, :steps]
                value = merged
                report["partial"].append(f"{key} (first {steps} of {own[key].shape[1]} steps)")
        if value.shape != own[key].shape:
            raise ValueError(
                f"{key!r}: pretrained shape {tuple(value.shape)} vs model {tuple(own[key].shape)}"
            )
        selected[key] = value
        report["loaded"].append(key)
    report["fresh"] = [key for key in own if key not in selected]
    unexpected = [key for key in report["fresh"] if not key.startswith(skip_prefixes)]
    if unexpected:
        raise ValueError(f"model keys with no pretrained value: {unexpected}")
    model.load_state_dict(selected, strict=False)
    return report


def fetch_pretrained_state(name: str, path: str | None = None) -> dict[str, Tensor]:
    # Input: a PARSeq release name ("parseq") and an optional local file
    # Output: the released state dict, from the file if given, else downloaded with a hash check
    if path is not None:
        return torch.load(path, map_location="cpu", weights_only=True)
    from strhub.models.utils import get_pretrained_weights

    return get_pretrained_weights(name)
