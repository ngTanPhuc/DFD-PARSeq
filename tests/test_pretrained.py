"""Tests for the partial load of PARSeq's released weights, on a small stand-in module.

The stand-in has the members load_pretrained_partial() reads from PARSeq's inner module:
``encoder.pos_embed``, ``encoder.patch_embed.patch_size`` / ``grid_size``, ``pos_queries``, and
the two parts that are never loaded, ``head`` and ``text_embed``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from dfstr.models.pretrained import (  # noqa: E402
    fetch_pretrained_state,
    load_pretrained_partial,
    resize_pos_embed,
)

PATCH = (4, 8)
WIDTH = 8


class PatchEmbed(nn.Module):
    def __init__(self, img_size: tuple[int, int]) -> None:
        super().__init__()
        self.patch_size = PATCH
        self.grid_size = (img_size[0] // PATCH[0], img_size[1] // PATCH[1])


class Encoder(nn.Module):
    def __init__(self, img_size: tuple[int, int]) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(img_size)
        tokens = self.patch_embed.grid_size[0] * self.patch_embed.grid_size[1]
        self.pos_embed = nn.Parameter(torch.randn(1, tokens, WIDTH))
        self.block = nn.Linear(WIDTH, WIDTH)


class Inner(nn.Module):
    # Input: image size, decoding steps and output classes of the stand-in model
    def __init__(self, img_size=(32, 128), steps: int = 26, classes: int = 95) -> None:
        super().__init__()
        self.encoder = Encoder(img_size)
        self.decoder = nn.Linear(WIDTH, WIDTH)
        self.pos_queries = nn.Parameter(torch.randn(1, steps, WIDTH))
        self.head = nn.Linear(WIDTH, classes)
        self.text_embed = nn.Embedding(classes + 2, WIDTH)


def released_state(**kwargs) -> dict:
    # Output: the state dict of a "released" model, every tensor filled with 0.5
    return {key: torch.full_like(value, 0.5) for key, value in Inner(**kwargs).state_dict().items()}


def test_resize_pos_embed_gives_the_new_grid() -> None:
    resized = resize_pos_embed(torch.randn(1, 8 * 16, WIDTH), (8, 16), (16, 32))
    assert resized.shape == (1, 16 * 32, WIDTH)
    same = torch.randn(1, 8 * 16, WIDTH)
    assert torch.allclose(resize_pos_embed(same, (8, 16), (8, 16)), same, atol=1e-5)


def test_resize_pos_embed_rejects_a_wrong_grid() -> None:
    with pytest.raises(ValueError, match="pos_embed has"):
        resize_pos_embed(torch.randn(1, 100, WIDTH), (8, 16), (16, 32))


def test_everything_but_head_and_token_embedding_is_loaded() -> None:
    model = Inner(classes=229)  # another charset than the released one
    head_before = model.head.weight.detach().clone()
    report = load_pretrained_partial(model, released_state())
    assert sorted(report["skipped"]) == ["head.bias", "head.weight", "text_embed.weight"]
    assert sorted(report["fresh"]) == ["head.bias", "head.weight", "text_embed.weight"]
    assert report["resized"] == [] and report["partial"] == []
    assert bool((model.encoder.pos_embed == 0.5).all()) and bool(
        (model.decoder.weight == 0.5).all()
    )
    assert torch.equal(model.head.weight, head_before)


def test_position_embedding_is_interpolated_for_a_larger_image() -> None:
    model = Inner(img_size=(64, 256))
    report = load_pretrained_partial(model, released_state())
    assert report["resized"] == ["encoder.pos_embed"]
    assert model.encoder.pos_embed.shape == (1, 16 * 32, WIDTH)
    # Interpolating a constant grid gives the same constant.
    assert torch.allclose(model.encoder.pos_embed, torch.full((1, 16 * 32, WIDTH), 0.5), atol=1e-5)


def test_position_queries_are_loaded_for_the_steps_both_models_have() -> None:
    model = Inner(steps=76)
    fresh = model.pos_queries.detach().clone()
    report = load_pretrained_partial(model, released_state(steps=26))
    assert report["partial"] == ["pos_queries (first 26 of 76 steps)"]
    assert bool((model.pos_queries[:, :26] == 0.5).all())
    assert torch.equal(model.pos_queries[:, 26:], fresh[:, 26:])


def test_any_other_mismatch_is_an_error() -> None:
    state = released_state()
    state["decoder.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="decoder.weight"):
        load_pretrained_partial(Inner(), state)
    state = released_state()
    state["encoder.extra"] = torch.zeros(1)
    with pytest.raises(ValueError, match="does not exist in the model"):
        load_pretrained_partial(Inner(), state)
    state = released_state()
    del state["decoder.bias"]
    with pytest.raises(ValueError, match="no pretrained value"):
        load_pretrained_partial(Inner(), state)


def test_fetch_pretrained_state_reads_a_local_file(tmp_path) -> None:
    path = tmp_path / "weights.pt"
    torch.save(released_state(), path)
    state = fetch_pretrained_state("parseq", str(path))
    assert set(state) == set(Inner().state_dict())
