"""PARSeq with three parallel output heads. Decided 6 Dec 2026:
- Only model.head is replaced; encoder, decoder and the previous-token embedding stay PARSeq's.
- factorized_context=True (experiment E4, off by default) also replaces the previous-token
  embedding: one embedding per character becomes the sum of a base, a modifier and a tone
  embedding, so characters that share a component share that part of their context vector.
- The head's forward() returns one score per PARSeq class ([E] + the charset): the sum of the
  three heads' log-probabilities for that character. Greedy decoding over these scores picks the
  best *valid* character, and PARSeq's own decoding, refinement and validation loops run as is.
- Training uses three cross-entropies, L = L_base + lambda_m * L_mod + lambda_t * L_tone, over
  the same permutations as PARSeq's training_step.
- Moved here from the Kaggle notebooks on 10 Dec 2026 with the class names, the
  constructor arguments and the state-dict layout unchanged (ThreeHead, ThreeHeadPARSeq,
  lambda_modifier, lambda_tone, factorized_context, the head's buffer `components`), so
  the checkpoints trained in the notebooks load with ThreeHeadPARSeq.load_from_checkpoint.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from strhub.models.parseq.system import PARSeq
from strhub.models.utils import init_weights
from torch import Tensor, nn

from dfstr.labels.decomposition import MODIFIER_CLASSES, TONE_CLASSES, ComponentVocab

#: Target value of positions that carry no loss ([P], and [B], which is never a target).
IGNORE_INDEX = -100


def class_components(vocab: ComponentVocab) -> Tensor:
    # Input: the component vocabulary; Output: (1 + len(charset), 3) class ids per PARSeq class
    # How: row 0 is [E] (base class 0, no modifier, no tone); row 1 + i is charset[i], whose
    #      base class is 1 + base id. This is the order of PARSeq's Tokenizer ids.
    rows = [(0, 0, 0)] + [(1 + base, modifier, tone) for base, modifier, tone in vocab.triples]
    return torch.tensor(rows, dtype=torch.long)


class ThreeHead(nn.Linear):
    """Three linear heads over the decoder state, stored as one weight matrix split in three."""

    def __init__(self, embed_dim: int, components: Tensor) -> None:
        # Input: decoder width and the (classes, 3) table from class_components()
        sizes = (int(components[:, 0].max()) + 1, len(MODIFIER_CLASSES), len(TONE_CLASSES))
        super().__init__(embed_dim, sum(sizes))
        self.sizes = sizes
        self.register_buffer("components", components.clone())

    def component_logits(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Input: decoder states (..., embed_dim); Output: base, modifier and tone logits
        return super().forward(hidden).split(self.sizes, dim=-1)

    def forward(self, hidden: Tensor) -> Tensor:
        # Input: decoder states (..., embed_dim); Output: (..., classes) joint log-scores
        # How: log P(base) + log P(modifier) + log P(tone) of each class's own triple
        base, modifier, tone = (logits.log_softmax(-1) for logits in self.component_logits(hidden))
        table = self.components
        return base[..., table[:, 0]] + modifier[..., table[:, 1]] + tone[..., table[:, 2]]


def token_components(vocab: ComponentVocab, num_tokens: int) -> Tensor:
    # Input: the component vocabulary and the tokenizer size; Output: (num_tokens, 3) ids, one
    #        row per token id, for the factorized previous-token embedding
    # How: [E] and the charset reuse class_components(). [B] and [P] are never predicted, only
    #      read as context, so each gets a base row of its own after the output base classes and
    #      the empty modifier and tone (class 0 of both).
    classes = class_components(vocab)
    extra = num_tokens - classes.shape[0]
    if extra != 2:
        raise ValueError(f"expected [B] and [P] after the output classes, found {extra} tokens")
    first = int(classes[:, 0].max()) + 1
    special = torch.tensor([(first + index, 0, 0) for index in range(extra)], dtype=torch.long)
    return torch.cat([classes, special])


class FactorizedTokenEmbedding(nn.Module):
    """Previous-token embedding as the sum of base, modifier and tone embeddings (E4)."""

    #: Standard deviation PARSeq's init_weights gives an nn.Embedding.
    PARSEQ_EMBEDDING_STD = 0.02

    def __init__(self, embed_dim: int, components: Tensor) -> None:
        # Input: decoder width and the (tokens, 3) table from token_components()
        # How: each table starts at 1/sqrt(3) of PARSeq's embedding std, so the sum of three has
        #      the variance of the single embedding it replaces
        super().__init__()
        self.embed_dim = embed_dim
        self.base = nn.Embedding(int(components[:, 0].max()) + 1, embed_dim)
        self.modifier = nn.Embedding(len(MODIFIER_CLASSES), embed_dim)
        self.tone = nn.Embedding(len(TONE_CLASSES), embed_dim)
        self.register_buffer("components", components.clone())
        for table in (self.base, self.modifier, self.tone):
            nn.init.trunc_normal_(table.weight, std=self.PARSEQ_EMBEDDING_STD / math.sqrt(3))

    def forward(self, tokens: Tensor) -> Tensor:
        # Input: token ids (...); Output: (..., embed_dim), scaled like PARSeq's TokenEmbedding
        ids = self.components[tokens]
        summed = self.base(ids[..., 0]) + self.modifier(ids[..., 1]) + self.tone(ids[..., 2])
        return math.sqrt(self.embed_dim) * summed


class ThreeHeadPARSeq(PARSeq):
    """PARSeq whose single softmax is replaced by base, modifier and tone heads."""

    def __init__(
        self,
        *,
        lambda_modifier: float = 1.0,
        lambda_tone: float = 1.0,
        factorized_context: bool = False,
        **kwargs,
    ) -> None:
        # Input: PARSeq's own hyper-parameters as keywords, the two loss weights, and whether
        #        the previous-token embedding is factorized (E4). The default keeps E2's model,
        #        so checkpoints saved before this option existed load unchanged.
        super().__init__(**kwargs)
        self.save_hyperparameters()
        self.lambda_modifier = lambda_modifier
        self.lambda_tone = lambda_tone
        self.factorized_context = factorized_context
        self.vocab = ComponentVocab.from_charset(kwargs["charset_train"])
        components = class_components(self.vocab)
        if components.shape[0] != len(self.tokenizer) - 2:
            raise ValueError(
                f"{components.shape[0]} component rows for {len(self.tokenizer) - 2} output classes"
            )
        self.model.head = ThreeHead(kwargs["embed_dim"], components)
        init_weights(self.model.head)
        if factorized_context:
            self.model.text_embed = FactorizedTokenEmbedding(
                kwargs["embed_dim"], token_components(self.vocab, len(self.tokenizer))
            )
        # Token id -> component targets; [B] and [P] sit after the output classes and are ignored.
        targets = torch.full((len(self.tokenizer), 3), IGNORE_INDEX, dtype=torch.long)
        targets[: components.shape[0]] = components
        self.register_buffer("target_components", targets, persistent=False)

    def compute_loss(self, images: Tensor, labels: list[str]) -> tuple[Tensor, dict[str, Tensor]]:
        # Input: an image batch and its label strings
        # Output: the weighted loss and the three unweighted parts (base, modifier, tone)
        # How: PARSeq's training_step, with the single cross-entropy replaced by one per head
        tgt = self.tokenizer.encode(labels, self._device)
        memory = self.model.encode(images)
        tgt_perms = self.gen_tgt_perms(tgt)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        # The [EOS] token is not depended upon by any other token in any permutation ordering
        tgt_padding_mask = (tgt_in == self.pad_id) | (tgt_in == self.eos_id)

        loss = 0
        parts = [0, 0, 0]
        loss_numel = 0
        n = (tgt_out != self.pad_id).sum().item()
        for i, perm in enumerate(tgt_perms):
            tgt_mask, query_mask = self.generate_attn_masks(perm)
            out = self.model.decode(
                tgt_in, memory, tgt_mask, tgt_padding_mask, tgt_query_mask=query_mask
            )
            targets = self.target_components[tgt_out]
            step = [
                F.cross_entropy(
                    logits.flatten(end_dim=1),
                    targets[..., head].flatten(),
                    ignore_index=IGNORE_INDEX,
                )
                for head, logits in enumerate(self.model.head.component_logits(out))
            ]
            loss += n * (step[0] + self.lambda_modifier * step[1] + self.lambda_tone * step[2])
            parts = [total + n * value.detach() for total, value in zip(parts, step, strict=True)]
            loss_numel += n
            # After the second iteration (i.e. done with canonical and reverse orderings),
            # remove the [EOS] tokens for the succeeding perms
            if i == 1:
                tgt_out = torch.where(tgt_out == self.eos_id, self.pad_id, tgt_out)
                n = (tgt_out != self.pad_id).sum().item()
        names = ("loss_base", "loss_modifier", "loss_tone")
        return loss / loss_numel, {
            name: total / loss_numel for name, total in zip(names, parts, strict=True)
        }

    def training_step(self, batch, batch_idx):
        images, labels = batch
        loss, parts = self.compute_loss(images, labels)
        self.log("loss", loss)
        self.log_dict(parts)
        return loss


@torch.inference_mode()
def component_diagnostics(model: ThreeHeadPARSeq, loader, device: str, max_batches=None) -> dict:
    # Input: a trained model and a labelled loader; Output: per-head accuracy and the rate of
    #        positions where the three heads' separate argmaxes form no charset character
    # How: one teacher-forced pass in the canonical left-to-right order; counts only, no text
    model = model.eval().to(device)
    head = model.model.head
    valid = torch.zeros(head.sizes, dtype=torch.bool, device=device)
    table = head.components.to(device)
    valid[table[:, 0], table[:, 1], table[:, 2]] = True
    positions = 0
    correct = [0, 0, 0]
    all_correct = 0
    invalid = 0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        tgt = model.tokenizer.encode(labels, device)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        length = tgt_in.shape[1]
        mask = torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), 1)
        padding = (tgt_in == model.pad_id) | (tgt_in == model.eos_id)
        memory = model.model.encode(images.to(device))
        out = model.model.decode(tgt_in, memory, mask, padding, tgt_query_mask=mask)
        predicted = torch.stack([logits.argmax(-1) for logits in head.component_logits(out)], -1)
        targets = model.target_components[tgt_out]
        keep = targets[..., 0] != IGNORE_INDEX
        hits = (predicted == targets) & keep.unsqueeze(-1)
        positions += int(keep.sum())
        for index in range(3):
            correct[index] += int(hits[..., index].sum())
        all_correct += int(hits.all(-1).sum())
        invalid += int(
            (~valid[predicted[..., 0], predicted[..., 1], predicted[..., 2]] & keep).sum()
        )
    if positions == 0:
        raise ValueError("component_diagnostics saw no target position")
    return {
        "mode": "teacher-forced, canonical order",
        "positions": positions,
        "base_accuracy": correct[0] / positions,
        "modifier_accuracy": correct[1] / positions,
        "tone_accuracy": correct[2] / positions,
        "all_three_accuracy": all_correct / positions,
        "invalid_combination_rate": invalid / positions,
    }
