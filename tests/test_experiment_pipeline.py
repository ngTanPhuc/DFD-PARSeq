"""Tests for datasets, training and inference on a synthetic LMDB store.

The store holds random-noise images with labels drawn at random from the charset: no dataset
image and no transcript. The tests that build PARSeq's dataset or a model need PARSeq's code
(``strhub``) and are skipped when it is not importable.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import pytest
from conftest import nfc_words

torch = pytest.importorskip("torch")

from dfstr.data.datasets import (  # noqa: E402
    apply_holdout,
    find_lmdb,
    hold_out_train,
    holdout_combinations,
    make_dataset,
    stored_samples,
)
from dfstr.data.holdout import charset_combinations  # noqa: E402
from dfstr.experiments.config import config_from_mapping  # noqa: E402
from dfstr.labels.split_sequence import split_text  # noqa: E402

E_NGA, D_STROKE = nfc_words("ẽ đ")
TOY_TRAIN = nfc_words("mẹ MẸ mẽ má mà đo đó hoà hòa me")
IMG_SIZE = (32, 128)


class ToyDataset:
    # The four members of PARSeq's LmdbDataset that apply_holdout() relies on.
    def __init__(self, labels: list[str]) -> None:
        self.labels = list(labels)
        self.nfc_labels = list(labels)
        self.filtered_index_list = list(range(1, len(labels) + 1))
        self.num_samples = len(labels)

    def __len__(self) -> int:
        return self.num_samples


def test_apply_holdout_filters_labels_and_lmdb_indices_together() -> None:
    data = ToyDataset(TOY_TRAIN)
    assert apply_holdout(data, frozenset({E_NGA, D_STROKE})) == 3
    assert len(data) == 7
    assert data.filtered_index_list == [1, 2, 4, 5, 8, 9, 10]
    assert data.labels == data.nfc_labels == [TOY_TRAIN[i - 1] for i in data.filtered_index_list]


def test_apply_holdout_refuses_lists_out_of_step() -> None:
    data = ToyDataset(TOY_TRAIN)
    data.filtered_index_list.pop()
    with pytest.raises(ValueError, match="filtered_index_list"):
        apply_holdout(data, frozenset({E_NGA}))


# Two words for every mark, so each tone and modifier keeps a train example when the rare
# combinations go; "mẽ" is the one word that writes a combination seen once.
KEPT = nfc_words("mẹ mẹ mà mà má má mả mả mã mã mâ mâ mă mă mơ mơ đo đo")


def test_hold_out_train_reports_what_it_removed(charset_228: str) -> None:
    data = ToyDataset([*KEPT, *nfc_words("mẽ me")])
    report = hold_out_train(data, charset_228, 2)
    assert report["below"] == 2 and report["train_combinations"] == 67
    assert len(report["combinations"]) == 67 - 9  # all but ẹ à á ả ã â ă ơ đ
    assert report["combinations"][-1] == E_NGA and report["train_occurrences"][E_NGA] == 1
    assert (report["train_samples_before"], report["train_samples_removed"]) == (20, 1)
    assert report["component_support_before"]["tone"]["nga"] == 3
    assert report["component_support_left"]["tone"]["nga"] == 2
    assert data.labels == [*KEPT, "me"] and len(data) == 19


def test_hold_out_train_refuses_a_threshold_that_removes_a_whole_tone(charset_228: str) -> None:
    # Without the two "mã" the only word with a ngã is the held-out one.
    labels = [label for label in KEPT if label != nfc_words("mã")[0]]
    with pytest.raises(ValueError, match="nga"):
        hold_out_train(ToyDataset([*labels, *nfc_words("mẽ me")]), charset_228, 2)


def test_a_threshold_that_holds_nothing_out_is_refused(charset_228: str) -> None:
    seen_once = list(charset_combinations(charset_228))
    with pytest.raises(ValueError, match="no combination is seen fewer than 1 times"):
        holdout_combinations(seen_once, charset_228, 1)


def write_store(path: Path, charset: str, samples: int, seed: int, extra: list[str] = ()) -> Path:
    # Input: a folder, the charset, a sample count and a seed; `extra` labels are appended
    # Output: the folder, now a store in PARSeq's layout with random images and random labels
    lmdb = pytest.importorskip("lmdb")
    np = pytest.importorskip("numpy")
    from PIL import Image

    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    letters = [char for char in charset if not char.isspace()]
    labels = [
        "".join(rng.choice(letters) for _ in range(rng.randint(1, 9))) for _ in range(samples)
    ]
    labels += list(extra)
    path.mkdir(parents=True)
    env = lmdb.open(str(path), map_size=32 * 2**20)
    with env.begin(write=True) as txn:
        for index, label in enumerate(labels, start=1):
            pixels = noise.integers(0, 256, (rng.randint(12, 40), rng.randint(20, 90), 3))
            buffer = io.BytesIO()
            Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="PNG")
            txn.put(f"image-{index:09d}".encode(), buffer.getvalue())
            txn.put(f"label-{index:09d}".encode(), label.encode("utf-8"))
        txn.put(b"num-samples", str(len(labels)).encode())
    env.close()
    return path


def test_find_lmdb_wants_exactly_one_store(tmp_path: Path, charset_228: str) -> None:
    with pytest.raises(FileNotFoundError):
        find_lmdb(tmp_path / "missing")
    with pytest.raises(ValueError, match="found 0"):
        find_lmdb(tmp_path)
    store = write_store(tmp_path / "a" / "train", charset_228, 2, 0)
    assert Path(find_lmdb(tmp_path)) == store and Path(find_lmdb(store)) == store
    assert stored_samples(str(store)) == 2
    write_store(tmp_path / "b", charset_228, 2, 0)
    with pytest.raises(ValueError, match="found 2"):
        find_lmdb(tmp_path)


def test_make_dataset_selects_samples_the_same_way_for_every_label_form(
    tmp_path: Path, charset_228: str
) -> None:
    # PARSeq's rule, unchanged: a label longer than the limit is dropped; characters outside
    # the charset are removed from a label, and the sample goes only when nothing is left.
    pytest.importorskip("strhub")
    extra = ["xüy", "ü", "a" * 26]
    store = str(write_store(tmp_path / "train", charset_228, 12, 1, extra))
    assert stored_samples(store) == 15
    whole = make_dataset(store, charset_228, IMG_SIZE, 25, False)
    split = make_dataset(store, charset_228, IMG_SIZE, 25, False, split_sequence=True)
    assert len(whole) == len(split) == 13
    assert whole.labels[-1] == "xy"
    assert whole.labels == whole.nfc_labels == split.nfc_labels
    assert whole.filtered_index_list == split.filtered_index_list == list(range(1, 14))
    assert split.labels == [split_text(label) for label in whole.labels]
    image, label = whole[0]
    assert image.shape == (3, *IMG_SIZE) and label == whole.labels[0]


def tiny_hparams(charset: str) -> dict:
    # Output: PARSeq's hyper-parameters with a one-layer, 48-wide encoder and decoder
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
        embed_dim=48,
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


def experiment(**changes):
    values = {
        "experiment": "T2",
        "head": "three",
        "img_size": list(IMG_SIZE),
        "seeds": [42],
        "factorized_context": False,
        "split_sequence": False,
        "source_experiment": None,
        "syllable_mask_alphas": None,
        "mask_top_k": 4,
        "dictionary_betas": None,
        "dictionary_min_count": 1,
        "holdout_below": None,
        "pretrained_init": None,
        "max_epochs": 2,
        "batch_size": 4,
        "accumulate_grad_batches": 1,
        "lr": None,
        "lambda_modifier": 1.0,
        "lambda_tone": 1.0,
        "max_label_length": 25,
        "num_workers": 0,
        "augment": False,
    }
    return config_from_mapping({**values, **changes})


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("head", ["three", "single"])
def test_train_score_and_decode_again(tmp_path: Path, charset_228: str, head: str) -> None:
    # One seed of a tiny model through the whole flow: train, score its checkpoints, find the
    # run again from its folder, and decode it with the dictionary. The model-only reading of
    # the second pass must reproduce the stored metrics of the first.
    pytest.importorskip("strhub")
    from dfstr.experiments.decode_only import find_source_run, masked_predictions
    from dfstr.experiments.inference import decode_with_mask, evaluate_checkpoints
    from dfstr.experiments.training import train_one_seed
    from dfstr.models.dictionary import DictionaryRescorer, build_dictionary

    config = experiment(head=head)
    train = make_dataset(
        str(write_store(tmp_path / "lmdb" / "train", charset_228, 16, 1)),
        charset_228,
        IMG_SIZE,
        25,
        False,
    )
    validation = make_dataset(
        str(write_store(tmp_path / "lmdb" / "validation", charset_228, 10, 2)),
        charset_228,
        IMG_SIZE,
        25,
        False,
    )
    work = tmp_path / "work"
    run = train_one_seed(
        config, 42, tiny_hparams(charset_228), train, validation, work, smoke_test=True
    )
    assert set(run["checkpoints"]) == {"best", "last", "final"}
    assert all(Path(path).is_file() for path in run["checkpoints"].values())
    assert run["pretrained_report"] is None and run["global_step"] == 6

    records = evaluate_checkpoints(
        config, 42, run["checkpoints"], validation, "validation", work / "results", device="cpu"
    )
    assert set(records) == {"best", "last", "final"}
    best = records["best"]
    assert best["metrics"]["words"] == 10 and best["split"] == "validation"
    assert ("three_head_diagnostics" in best) is (head == "three")
    metrics = work / "results" / "metrics"
    assert sorted(path.name for path in metrics.iterdir()) == [
        "T2_seed42_validation.json",
        "T2_seed42_validation_final.json",
        "T2_seed42_validation_last.json",
    ]
    lines = (work / "results" / "predictions" / "T2_seed42_validation.csv").read_text("utf-8")
    assert lines.splitlines()[0] == "lmdb_index,prediction" and len(lines.splitlines()) == 11

    source = find_source_run(work, "T2", [42], "validation")
    assert source["checkpoints"][42] == run["checkpoints"]["best"]
    assert source["stored_metrics"][42] == best["metrics"]
    masked = experiment(head=head, experiment="T6", source_experiment="T2", dictionary_betas=[2])
    rescorer = DictionaryRescorer(charset_228, build_dictionary(train.labels))
    decoded = decode_with_mask(masked, 42, source, validation, rescorer, device="cpu")
    assert decoded["reproduces_source_metrics"] is True
    assert decoded["indices"] == validation.filtered_index_list
    assert masked_predictions(decoded, 0.0) == decoded["baseline"]


def test_a_checkpoint_of_another_image_size_is_refused(tmp_path: Path, charset_228: str) -> None:
    pytest.importorskip("strhub")
    from dfstr.experiments.inference import load_model
    from dfstr.models.three_head import ThreeHeadPARSeq

    model = ThreeHeadPARSeq(**tiny_hparams(charset_228))
    path = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        path,
    )
    assert load_model(experiment(), str(path), "cpu").training is False
    with pytest.raises(ValueError, match="checkpoint was trained at"):
        load_model(experiment(img_size=[64, 256]), str(path), "cpu")
