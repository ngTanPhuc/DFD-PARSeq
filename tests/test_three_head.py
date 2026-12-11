"""Tests for the three-head PARSeq on a tiny, randomly initialized model and random images.

They need PARSeq's code (``strhub``, the submodule at third_party/parseq installed as described
in docs/dependency-conflicts.md) and are skipped when it is not importable.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("strhub")

from dfstr.labels.decomposition import (  # noqa: E402
    MODIFIER_CLASSES,
    TONE_CLASSES,
    ComponentVocab,
    decompose_char,
)
from dfstr.models.three_head import (  # noqa: E402
    IGNORE_INDEX,
    ThreeHead,
    ThreeHeadPARSeq,
    class_components,
    token_components,
)

EMBED_DIM = 48
IMG_SIZE = (32, 128)


def tiny_hparams(charset: str) -> dict:
    # Output: PARSeq's hyper-parameters (configs/main.yaml + configs/model/parseq.yaml) with a
    #         one-layer, 48-wide encoder and decoder so the tests run in seconds on CPU
    return dict(
        charset_train=charset,
        charset_test=charset,
        max_label_length=25,
        batch_size=4,
        lr=7e-4,
        warmup_pct=0.075,
        weight_decay=0.0,
        img_size=list(IMG_SIZE),
        patch_size=[4, 8],
        embed_dim=EMBED_DIM,
        enc_num_heads=2,
        enc_mlp_ratio=4,
        enc_depth=1,
        dec_num_heads=2,
        dec_mlp_ratio=4,
        dec_depth=1,
        perm_num=6,
        perm_forward=True,
        perm_mirrored=True,
        decode_ar=True,
        refine_iters=1,
        dropout=0.1,
    )


@pytest.fixture
def batch(charset_228: str):
    # Output: four random images and four random labels of 1, 3, 5 and 8 charset characters
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(4, 3, *IMG_SIZE, generator=generator)
    labels = [
        "".join(
            charset_228[int(i)] for i in torch.randint(len(charset_228), (n,), generator=generator)
        )
        for n in (1, 3, 5, 8)
    ]
    return images, labels


@pytest.fixture
def model(charset_228: str) -> ThreeHeadPARSeq:
    torch.manual_seed(0)
    return ThreeHeadPARSeq(**tiny_hparams(charset_228))


def test_class_components_follow_the_tokenizer_order(charset_228: str) -> None:
    vocab = ComponentVocab.from_charset(charset_228)
    table = class_components(vocab)
    assert table.shape == (229, 3)
    assert table[0].tolist() == [0, 0, 0]  # [E]: base class 0, no modifier, no tone
    for index, char in enumerate(charset_228):
        base, modifier, tone = (int(value) for value in table[1 + index])
        assert (vocab.bases[base - 1], MODIFIER_CLASSES[modifier], TONE_CLASSES[tone]) == (
            decompose_char(char)
        )


def test_token_components_give_b_and_p_base_rows_of_their_own(charset_228: str) -> None:
    vocab = ComponentVocab.from_charset(charset_228)
    table = token_components(vocab, 231)
    special = table[229:]
    assert special[0, 0] != special[1, 0]
    assert int(special[:, 0].min()) > int(table[:229, 0].max())
    assert not special[:, 1:].any()
    with pytest.raises(ValueError, match=r"\[B\] and \[P\]"):
        token_components(vocab, 230)


def test_joint_score_is_the_sum_of_the_three_heads(charset_228: str) -> None:
    vocab = ComponentVocab.from_charset(charset_228)
    head = ThreeHead(EMBED_DIM, class_components(vocab))
    assert head.sizes == (1 + len(vocab.bases), 5, 6)
    hidden = torch.randn(2, 5, EMBED_DIM)
    joint = head(hidden)
    assert joint.shape == (2, 5, 229)
    base, modifier, tone = (logits.log_softmax(-1) for logits in head.component_logits(hidden))
    for class_id in (0, 1, 114, 228):
        b, m, t = (int(value) for value in head.components[class_id])
        manual = base[..., b] + modifier[..., m] + tone[..., t]
        assert torch.allclose(joint[..., class_id], manual, atol=1e-5)


def test_the_model_keeps_parseq_and_replaces_only_the_head(model: ThreeHeadPARSeq) -> None:
    assert isinstance(model.model.head, ThreeHead)
    assert len(model.tokenizer) == 231  # [E] + 228 characters + [B] + [P]
    state = model.state_dict()
    assert "model.head.components" in state  # persistent: part of every checkpoint
    assert "target_components" not in state  # rebuilt from the charset, never stored
    assert model.target_components[model.bos_id].tolist() == [IGNORE_INDEX] * 3
    assert model.target_components[model.pad_id].tolist() == [IGNORE_INDEX] * 3


def test_loss_is_finite_and_reaches_every_head(model: ThreeHeadPARSeq, batch) -> None:
    images, labels = batch
    loss, parts = model.train().compute_loss(images, labels)
    assert torch.isfinite(loss)
    assert set(parts) == {"loss_base", "loss_modifier", "loss_tone"}
    expected = parts["loss_base"] + parts["loss_modifier"] + parts["loss_tone"]
    assert torch.allclose(loss.detach(), expected, atol=1e-5)  # both loss weights are 1
    loss.backward()
    gradients = model.model.head.weight.grad.split(list(model.model.head.sizes), dim=0)
    for name, gradient in zip(("base", "modifier", "tone"), gradients, strict=True):
        assert bool(gradient.abs().sum() > 0), f"the {name} head received no gradient"


def test_loss_weights_scale_their_heads(charset_228: str, batch) -> None:
    images, labels = batch
    weighted = ThreeHeadPARSeq(lambda_modifier=2.0, lambda_tone=0.5, **tiny_hparams(charset_228))
    torch.manual_seed(1)  # the permutations and dropout are drawn inside compute_loss
    loss, parts = weighted.eval().compute_loss(images, labels)
    expected = parts["loss_base"] + 2.0 * parts["loss_modifier"] + 0.5 * parts["loss_tone"]
    assert torch.allclose(loss.detach(), expected, atol=1e-5)


def test_decoding_stays_inside_the_charset(model: ThreeHeadPARSeq, batch, charset_228: str) -> None:
    images, _ = batch
    with torch.inference_mode():
        scores = model.eval()(images)
        decoded, _ = model.tokenizer.decode(scores.softmax(-1))
    assert scores.shape[0] == 4 and scores.shape[-1] == 229
    assert scores.shape[1] <= 26
    assert all(char in charset_228 for word in decoded for char in word)


def test_factorized_context_sums_three_embeddings(charset_228: str, batch) -> None:
    images, labels = batch
    model = ThreeHeadPARSeq(factorized_context=True, **tiny_hparams(charset_228))
    embed = model.model.text_embed
    tokens = torch.arange(len(model.tokenizer))
    rows = embed.components
    manual = math.sqrt(EMBED_DIM) * (
        embed.base.weight[rows[:, 0]]
        + embed.modifier.weight[rows[:, 1]]
        + embed.tone.weight[rows[:, 2]]
    )
    assert embed(tokens).shape == (231, EMBED_DIM)
    assert torch.allclose(embed(tokens), manual, atol=1e-6)
    loss, _ = model.train().compute_loss(images, labels)
    loss.backward()
    for name in ("base", "modifier", "tone"):
        gradient = getattr(embed, name).weight.grad
        assert gradient is not None and bool(gradient.abs().sum() > 0), name


@pytest.mark.parametrize("factorized", [False, True])
def test_checkpoint_round_trip(tmp_path, charset_228: str, batch, factorized: bool) -> None:
    # A checkpoint holds the state dict and the constructor arguments; loading it must give the
    # same model back without being told the charset, the loss weights or the context option.
    images, _ = batch
    model = ThreeHeadPARSeq(
        lambda_modifier=2.0, factorized_context=factorized, **tiny_hparams(charset_228)
    ).eval()
    path = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        path,
    )
    loaded = ThreeHeadPARSeq.load_from_checkpoint(path, map_location="cpu").eval()
    assert loaded.lambda_modifier == 2.0 and loaded.factorized_context is factorized
    with torch.inference_mode():
        assert torch.equal(loaded(images), model(images))
