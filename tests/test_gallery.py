"""Tests of the example page (synthetic words and a synthetic store only)."""

from __future__ import annotations

import struct
import zlib

import lmdb
import pytest

from dfstr.data.datasets import stored_images
from dfstr.experiments.gallery import (
    gallery_html,
    group_counts,
    image_size,
    main_outcome,
    page_html,
    section_html,
    select,
    suggest,
)

SEEDS = (42, 43)


def png(width: int, height: int) -> bytes:
    # Input: a size; Output: a valid one-colour grayscale PNG of that size
    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def row(kind: str, index: int, reference: str, wrong: list[tuple[str, str]]) -> dict:
    # Input: a kind, an LMDB index, a reference and the losing model's (reading, outcome) per seed
    # Output: one example row, the winning model exact in every seed
    loser, winner = ("model", "baseline") if kind == "lost" else ("baseline", "model")
    out = {"kind": kind, "lmdb_index": str(index), "reference": reference}
    for seed, (reading, outcome) in zip(SEEDS, wrong, strict=True):
        out[f"{winner}_seed{seed}"] = reference
        out[f"{winner}_seed{seed}_outcome"] = "exact"
        out[f"{loser}_seed{seed}"] = reading
        out[f"{loser}_seed{seed}_outcome"] = outcome
    return out


ROWS = [
    row("lost", 1, "bố", [("bó", "modifier_wrong"), ("bô", "tone_missing")]),
    row("lost", 2, "mẹ", [("me", "tone_missing"), ("me", "tone_missing")]),
    row("lost", 3, "cá", [("ca", "tone_missing"), ("ca", "tone_missing")]),
    row("lost", 4, "<b>", [("b", "base_error"), ("", "base_error")]),
    row("gained", 5, "gà", [("ga", "tone_missing"), ("ga", "tone_missing")]),
]


def test_image_size_reads_png_header_only() -> None:
    assert image_size(png(40, 12)) == (40, 12)
    assert image_size(b"\xff\xd8\xff\xe0 not a png") is None


def test_main_outcome_is_the_losing_models_most_frequent_outcome() -> None:
    assert main_outcome(ROWS[1]) == "tone_missing"
    assert main_outcome(ROWS[3]) == "base_error"
    # One seed each: the category listed first in the tables wins the tie.
    assert main_outcome(ROWS[0]) == "tone_missing"


def test_suggest_takes_consistent_rows_tallest_first_per_group() -> None:
    heights = {1: 90, 2: 20, 3: 50, 4: 10, 5: 30}
    assert suggest(ROWS, heights, per_group=1) == {3, 4, 5}
    # Row 1 has two different outcomes over the seeds, so it is never suggested.
    assert suggest(ROWS, heights, per_group=5) == {2, 3, 4, 5}
    assert suggest(ROWS, heights, per_group=0) == set()


def test_group_counts_hold_numbers_only() -> None:
    assert group_counts(ROWS) == {
        "lost": {"tone_missing": 3, "base_error": 1},
        "gained": {"tone_missing": 1},
    }


def test_gallery_html_embeds_crops_marks_suggestions_and_escapes_text() -> None:
    images = {index: png(30, 10 + index) for index in range(1, 6)}
    page = gallery_html("thử", ROWS, images, {3}, {"baseline": "E0", "model": "E2"})
    assert page.count("<img src='data:image/png;base64,") == len(ROWS)
    assert page.count("class='pick'") == 1
    assert "&lt;b&gt;" in page and "<b><b></b>" not in page
    assert "(rỗng)" in page
    assert "30×13" in page


def test_stored_images_returns_bytes_and_refuses_a_missing_index(tmp_path) -> None:
    env = lmdb.open(str(tmp_path), map_size=2**20)
    with env.begin(write=True) as txn:
        txn.put(b"num-samples", b"2")
        txn.put(b"image-000000001", png(8, 4))
        txn.put(b"image-000000002", png(6, 5))
    env.close()
    found = stored_images(tmp_path, [2, 1])
    assert {index: image_size(data) for index, data in found.items()} == {2: (6, 5), 1: (8, 4)}
    with pytest.raises(ValueError, match="no image for index 3"):
        stored_images(tmp_path, [3])


def test_select_fills_quotas_same_reading_first_then_tallest() -> None:
    rows = [
        *ROWS,
        # Same category in both seeds but two different wrong readings: taken after the others.
        row("lost", 6, "cỏ", [("co", "tone_missing"), ("cò", "tone_missing")]),
    ]
    sizes = {1: (200, 90), 2: (80, 20), 3: (120, 50), 4: (40, 10), 5: (90, 30), 6: (300, 99)}
    chosen = select(rows, sizes, [("lost", "tone_missing", 3), ("gained", "tone_missing", 2)])
    assert [(entry["kind"], entry["lmdb_index"]) for entry in chosen] == [
        ("lost", 3),
        ("lost", 2),
        ("lost", 6),
        ("gained", 5),
    ]
    assert chosen[0]["rule"] == "same reading in every seed"
    assert chosen[2]["rule"] == "same category in every seed"
    # Row 1 mixes two categories over the seeds, so no quota takes it.
    assert 1 not in {entry["lmdb_index"] for entry in chosen}


def test_select_respects_allowed_and_never_takes_a_word_twice() -> None:
    sizes = {2: (80, 20), 3: (120, 50)}
    quotas = [("lost", "tone_missing", 1), ("lost", "tone_missing", 5)]
    assert [entry["lmdb_index"] for entry in select(ROWS, sizes, quotas)] == [3, 2]
    assert [entry["lmdb_index"] for entry in select(ROWS, sizes, quotas, allowed={2})] == [2]
    # A crop higher than wide (a word written top to bottom) comes after the others.
    upright = {2: (80, 20), 3: (50, 120)}
    assert [entry["lmdb_index"] for entry in select(ROWS, upright, quotas)] == [2, 3]
    with pytest.raises(ValueError, match="must not be negative"):
        select(ROWS, sizes, [("lost", "tone_missing", -1)])


def test_page_html_joins_sections_of_several_pairs() -> None:
    images = {index: png(30, 10 + index) for index in range(1, 6)}
    names = {"baseline": "E0", "model": "E2"}
    first = section_html(ROWS[:4], images, {2, 3}, names)
    second = section_html(ROWS[4:], images, {5}, names)
    page = page_html("đã chọn", "ghi chú <x>", [("cặp một", first), ("cặp hai", second)])
    assert page.count("<img src='data:image/png;base64,") == len(ROWS)
    assert page.count("class='pick'") == 3
    assert "ghi chú &lt;x&gt;" in page
    assert page.count("<h2>") == 2
