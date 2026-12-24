"""CORD v2 (Park et al., 2019; CC BY 4.0): fetch the labels, rebuild the page text, split.

python -m secondlook.data
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from secondlook.schema import Item, Receipt

REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
DATA = Path("data")
SEED = 11
CALIBRATION, TEST = 100, 300

_SCALAR_KEYS = {
    ("sub_total", "subtotal_price"): "subtotal",
    ("sub_total", "discount_price"): "discount",
    ("sub_total", "service_price"): "service",
    ("sub_total", "tax_price"): "tax",
    ("total", "total_price"): "total",
    ("total", "cashprice"): "cash",
    ("total", "creditcardprice"): "card",
    ("total", "changeprice"): "change",
}


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    target: Receipt


def page_text(lines: list[dict[str, Any]]) -> str:
    """Lay the OCR words out by position only.

    The dataset also stores a row number and a label for every word. Using either would leak
    the answer, so the rows are rebuilt from the boxes, as they would be from raw OCR output.
    """
    words = []
    for line in lines:
        for word in line["words"]:
            q = word["quad"]
            top, bottom = min(q["y1"], q["y2"]), max(q["y3"], q["y4"])
            left, right = min(q["x1"], q["x4"]), max(q["x2"], q["x3"])
            words.append(((top + bottom) / 2, left, right, bottom - top, word["text"]))
    if not words:
        return ""
    words.sort(key=lambda w: (w[0], w[1]))
    height = median(w[3] for w in words) or 1
    rows: list[list[tuple[float, float, float, float, str]]] = [[words[0]]]
    for word in words[1:]:
        centre = sum(w[0] for w in rows[-1]) / len(rows[-1])
        if word[0] - centre > 0.6 * height:
            rows.append([])
        rows[-1].append(word)
    out = []
    for row in rows:
        row.sort(key=lambda w: w[1])
        text, edge = row[0][4], row[0][2]
        for _, left, right, _, token in row[1:]:
            text += ("   " if left - edge > 1.5 * height else " ") + token
            edge = right
        out.append(text)
    return "\n".join(out)


def _text(value: Any) -> str | None:
    """CORD stores a repeated field as a list; the last one printed is the final amount."""
    if isinstance(value, list):
        value = next((v for v in reversed(value) if isinstance(v, str) and v.strip()), None)
    return value.strip() if isinstance(value, str) and value.strip() else None


def target(gt: dict[str, Any]) -> Receipt:
    menu = gt.get("menu", [])
    items = []
    for row in menu if isinstance(menu, list) else [menu]:
        if not isinstance(row, dict):
            continue
        item = Item(
            name=_text(row.get("nm")),
            quantity=_text(row.get("cnt")),
            unit_price=_text(row.get("unitprice")),
            price=_text(row.get("price")),
        )
        if item != Item():
            items.append(item)
    scalars = {}
    for (section, key), name in _SCALAR_KEYS.items():
        block = gt.get(section, {})
        scalars[name] = _text(block.get(key)) if isinstance(block, dict) else None
    return Receipt(items=items, **scalars)


def load() -> dict[str, list[Example]]:
    """600 to train, 100 to calibrate, 300 to test.

    The official test split has 100 receipts, too few to tell a 5 point difference from noise.
    All 1,000 are pooled and split again, keeping receipts with identical text together.
    """
    groups: dict[str, list[Example]] = {}
    for split in ("train", "validation", "test"):
        rows = (DATA / f"{split}.jsonl").read_text("utf-8").splitlines()
        for number, line in enumerate(rows):
            row = json.loads(line)
            text = page_text(row["valid_line"])
            example = Example(f"{split}-{number:03d}", text, target(row["gt_parse"]))
            groups.setdefault(text, []).append(example)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    out: dict[str, list[Example]] = {"test": [], "calibration": [], "train": []}
    for key in keys:
        name = "train"
        if len(out["test"]) < TEST:
            name = "test"
        elif len(out["calibration"]) < CALIBRATION:
            name = "calibration"
        out[name].extend(groups[key])
    return out


def fetch() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    # Reads one column over HTTP ranges: 5 MB of labels instead of 2 GB of photographs.
    fs = HfFileSystem()
    root = f"datasets/naver-clova-ix/cord-v2@{REVISION}/data/"
    DATA.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        with (DATA / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for path in sorted(fs.glob(f"{root}{split}*.parquet")):
                with fs.open(path, block_size=2**20) as handle:
                    table = pq.ParquetFile(handle).read(columns=["ground_truth"])
                out.writelines(row + "\n" for row in table["ground_truth"].to_pylist())


def familiarity(text: str, seen: list[frozenset[str]]) -> float:
    """Best overlap (Jaccard) with any training receipt, on words that hold no digits."""
    mine = _words(text)
    return max(len(mine & other) / (len(mine | other) or 1) for other in seen)


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in text.lower().split() if not any(c.isdigit() for c in w))


def seen_words(examples: list[Example]) -> list[frozenset[str]]:
    return [_words(e.text) for e in examples]


if __name__ == "__main__":
    if not (DATA / "test.jsonl").exists():
        fetch()
    for name, examples in load().items():
        items = sum(len(e.target.items) for e in examples)
        print(f"{name:12} {len(examples):4} receipts  {items:5} items")
