"""A local page for choosing failure examples by eye. Written 11 Dec 2026.
- The example files of scripts/analyze_predictions.py list the words that every seed of one
  model reads and no seed of the other reads. Choosing which of them go in the report needs a
  person to look at the crop next to the two models' readings; this module lays them out.
- The page holds VinText crops and reference labels. It is written under data/ only, which is
  never committed (data licence), and nothing here prints a label or a prediction.
- A few rows are marked as suggestions, by a rule that reads no text: the losing model makes the
  same kind of error in every seed, and among those the tallest crops come first (a tall crop
  is the easiest to read in print). It is a starting point, not a selection.
"""

from __future__ import annotations

import base64
import html
import struct
from collections import Counter
from collections.abc import Sequence

from dfstr.experiments.analysis import OUTCOMES

KINDS = {
    "lost": "Baseline đúng ở mọi seed, mô hình sai ở mọi seed",
    "gained": "Mô hình đúng ở mọi seed, baseline sai ở mọi seed",
}
#: The model whose readings are wrong in rows of each kind.
LOSER = {"lost": "model", "gained": "baseline"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def image_size(data: bytes) -> tuple[int, int] | None:
    # Input: an encoded image; Output: (width, height) of a PNG, None for another format
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", data[16:24])


def seeds_of(row: dict, name: str) -> list[str]:
    # Input: an example row and "baseline" / "model"; Output: its seed columns, e.g. model_seed42
    return [key for key in row if key.startswith(f"{name}_seed") and not key.endswith("_outcome")]


def loser_outcomes(row: dict) -> list[str]:
    # Input: an example row; Output: the outcome of the losing model in every seed
    return [row[f"{column}_outcome"] for column in seeds_of(row, LOSER[row["kind"]])]


def main_outcome(row: dict) -> str:
    # Input: an example row; Output: the losing model's most frequent outcome (ties: table order)
    counts = Counter(loser_outcomes(row))
    return max(OUTCOMES, key=lambda name: (counts.get(name, 0), -OUTCOMES.index(name)))


def suggest(rows: Sequence[dict], heights: dict[int, int], per_group: int = 3) -> set[int]:
    # Input: example rows, crop height by LMDB index, and how many to mark per group
    # Output: the LMDB indices marked as suggestions
    # How: a group is (kind, outcome). Only rows whose losing model has that one outcome in
    #      every seed qualify; the tallest crops are taken first, ties by LMDB index.
    groups: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        outcomes = set(loser_outcomes(row))
        if len(outcomes) == 1:
            groups.setdefault((row["kind"], outcomes.pop()), []).append(int(row["lmdb_index"]))
    chosen: set[int] = set()
    for indices in groups.values():
        indices.sort(key=lambda index: (-heights.get(index, 0), index))
        chosen.update(indices[:per_group])
    return chosen


def loser_readings(row: dict) -> list[str]:
    # Input: an example row; Output: what the losing model wrote in every seed
    return [row[column] for column in seeds_of(row, LOSER[row["kind"]])]


def select(
    rows: Sequence[dict],
    sizes: dict[int, tuple[int, int]],
    quotas: Sequence[tuple[str, str, int]],
    allowed: set[int] | None = None,
) -> list[dict]:
    # Input: example rows, crop (width, height) by LMDB index, (kind, outcome, how many) quotas
    #        in the order they are filled, and optionally the only LMDB indices that may be taken
    # Output: one entry per chosen word: kind, outcome, lmdb_index and the rule that took it
    # How: a word qualifies for a quota when the losing model has that outcome in every seed.
    #      Words where it also wrote the same wrong reading in every seed come first ("same
    #      reading in every seed"), the others after ("same category in every seed"); inside
    #      each, crops at least as wide as high first (a word written top to bottom is a poor
    #      figure), then the tallest crop, ties by LMDB index. No word is taken twice. A quota
    #      that cannot be filled takes what there is: nothing is invented.
    taken: set[int] = set()
    chosen: list[dict] = []
    for kind, outcome, count in quotas:
        if count < 0:
            raise ValueError(f"a quota must not be negative, got {count} for {kind}/{outcome}")
        pool = []
        for row in rows:
            index = int(row["lmdb_index"])
            if row["kind"] != kind or index in taken:
                continue
            if allowed is not None and index not in allowed:
                continue
            if set(loser_outcomes(row)) != {outcome}:
                continue
            same = len(set(loser_readings(row))) == 1
            width, height = sizes.get(index, (0, 0))
            pool.append((not same, width < height, -height, index))
        for relaxed, _, _, index in sorted(pool)[:count]:
            taken.add(index)
            rule = "same category in every seed" if relaxed else "same reading in every seed"
            chosen.append({"kind": kind, "outcome": outcome, "lmdb_index": index, "rule": rule})
    return chosen


def group_counts(rows: Sequence[dict]) -> dict[str, dict[str, int]]:
    # Input: example rows; Output: kind -> main outcome -> number of rows (counts only)
    counts: dict[str, Counter] = {}
    for row in rows:
        counts.setdefault(row["kind"], Counter())[main_outcome(row)] += 1
    return {
        kind: {name: found[name] for name in OUTCOMES if found[name]}
        for kind, found in counts.items()
    }


def _readings(row: dict, name: str) -> str:
    # Input: an example row and a model; Output: its readings, one line per seed
    cells = []
    for column in seeds_of(row, name):
        seed = column.rsplit("seed", 1)[1]
        text = html.escape(row[column]) or "<i>(rỗng)</i>"
        kind = row[column + "_outcome"]
        cells.append(f"<small>{seed}</small> <b>{text}</b> <small>{kind}</small>")
    return "<br>".join(cells)


STYLE = (
    "<style>body{font-family:sans-serif;margin:1.5rem}table{border-collapse:collapse}"
    "td,th{border:1px solid #bbb;padding:.3rem .6rem;vertical-align:middle;text-align:left}"
    "img{height:64px;image-rendering:auto}tr.pick{background:#fff6cc}"
    "small{color:#666}h2{margin-top:2rem}</style>"
)
NOTICE = (
    "<p><b>Trang này chứa ảnh cắt và nhãn của VinText.</b> Chỉ để xem trên máy, không "
    "commit, không chép ra ngoài <code>data/</code>.</p>"
)


def section_html(
    rows: Sequence[dict], images: dict[int, bytes], marked: set[int], names: dict[str, str]
) -> str:
    # Input: the example rows of one pair, the encoded crop by LMDB index, the indices to
    #        highlight and the experiment ids of "baseline" and "model"
    # Output: the tables of that pair (crops embedded), grouped by kind and outcome
    parts = [
        f"<p>Baseline: <code>{html.escape(names['baseline'])}</code>. Mô hình: "
        f"<code>{html.escape(names['model'])}</code>.</p>"
    ]
    for kind, heading in KINDS.items():
        chosen = [row for row in rows if row["kind"] == kind]
        if not chosen:
            continue
        parts.append(f"<h3>{heading} ({len(chosen)} từ)</h3>")
        for outcome in OUTCOMES:
            group = [row for row in chosen if main_outcome(row) == outcome]
            if not group:
                continue
            group.sort(
                key=lambda row: (int(row["lmdb_index"]) not in marked, -_height(row, images))
            )
            parts.append(f"<h4>{outcome} ({len(group)})</h4><table>")
            parts.append(
                "<tr><th>Ảnh</th><th>LMDB</th><th>Kích thước</th><th>Nhãn</th>"
                f"<th>{html.escape(names['baseline'])}</th><th>{html.escape(names['model'])}</th></tr>"
            )
            for row in group:
                index = int(row["lmdb_index"])
                data = images[index]
                size = image_size(data)
                mime = "png" if size is not None else "jpeg"
                source = f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"
                mark = " class='pick'" if index in marked else ""
                parts.append(
                    f"<tr{mark}><td><img src='{source}' alt=''></td><td>{index}</td>"
                    f"<td>{'?' if size is None else f'{size[0]}×{size[1]}'}</td>"
                    f"<td><b>{html.escape(row['reference'])}</b></td>"
                    f"<td>{_readings(row, 'baseline')}</td><td>{_readings(row, 'model')}</td></tr>"
                )
            parts.append("</table>")
    return "\n".join(parts)


def page_html(title: str, note: str, sections: Sequence[tuple[str, str]]) -> str:
    # Input: a page title, one sentence on what the highlight means, and (heading, body) per
    #        section, the bodies from section_html()
    # Output: one self-contained HTML page
    parts = [
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>{STYLE}</head><body>",
        f"<h1>{html.escape(title)}</h1>",
        NOTICE,
        f"<p>{html.escape(note)}</p>",
    ]
    for heading, body in sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        parts.append(body)
    parts.append("</body></html>")
    return "\n".join(parts)


def gallery_html(
    title: str,
    rows: Sequence[dict],
    images: dict[int, bytes],
    suggested: set[int],
    names: dict[str, str],
) -> str:
    # Input: a page title, example rows, the encoded crop by LMDB index, the suggested indices
    #        and the experiment ids of "baseline" and "model"
    # Output: one self-contained HTML page for one pair, rows grouped by kind and outcome
    note = (
        "Dòng tô vàng là gợi ý theo quy tắc không đọc nội dung chữ: bên sai mắc cùng một loại "
        "lỗi ở mọi seed, ưu tiên ảnh cao."
    )
    body = section_html(rows, images, suggested, names)
    return page_html(title, note, [(f"{len(rows)} từ", body)])


def _height(row: dict, images: dict[int, bytes]) -> int:
    # Input: an example row and the crops; Output: the crop's height, 0 when unknown
    size = image_size(images[int(row["lmdb_index"])])
    return 0 if size is None else size[1]
