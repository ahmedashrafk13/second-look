"""Exact, model-free scoring: which fields are right, and is the whole receipt right?"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from secondlook.schema import ITEM_FIELDS, SCALARS, Receipt


def canonical(field: str, value: str) -> str:
    """Amounts compare by their digits, so "Rp 12.000" equals "12,000" but not "1,200"."""
    if field == "name":
        folded = unicodedata.normalize("NFKC", value).casefold()
        return re.sub(r"[\W_]+", "", folded)
    digits = re.sub(r"\D", "", value)
    if field == "quantity":
        return digits.lstrip("0") or "0"
    return digits


def fields(receipt: Receipt) -> Counter[tuple[str, str]]:
    """The receipt as a bag of facts. An item field is tied to the item it belongs to, by
    name and by its position among items with that name, so a price that is correct but on the
    wrong line does not count."""
    bag: Counter[tuple[str, str]] = Counter()
    for name in SCALARS:
        value = getattr(receipt, name)
        if value is not None and canonical(name, value):
            bag[name, canonical(name, value)] += 1
    seen: Counter[str] = Counter()
    for item in receipt.items:
        key = canonical("name", item.name or "")
        seen[key] += 1
        for field in ITEM_FIELDS:
            value = getattr(item, field)
            if value is not None:
                bag[f"item.{field}", f"{key}#{seen[key]}:{canonical(field, value)}"] += 1
    return bag


@dataclass(frozen=True)
class Score:
    true_positive: int
    predicted: int
    expected: int

    @property
    def exact(self) -> bool:
        return self.true_positive == self.predicted == self.expected


def score(predicted: Receipt | None, expected: Receipt) -> Score:
    """An unreadable reply scores as an empty one, which costs recall on every field."""
    want = fields(expected)
    got = fields(predicted) if predicted else Counter[tuple[str, str]]()
    return Score((want & got).total(), got.total(), want.total())


def f1(scores: Sequence[Score]) -> float:
    hits = sum(s.true_positive for s in scores)
    total = sum(s.predicted + s.expected for s in scores)
    return 2 * hits / total if total else 1.0


def _amount(value: str | None) -> int | None:
    digits = re.sub(r"\D", "", value or "")
    return int(digits) if digits else None


def arithmetic(receipt: Receipt) -> dict[str, bool]:
    """Checks a receipt against itself. Needs no label, so it can run in production.

    Only the checks whose inputs are present are returned. Rounding is common on these
    receipts, so a check allows a difference of 1%.
    """

    def close(a: int, b: int) -> bool:
        return abs(a - b) <= max(abs(a), abs(b)) * 0.01

    out: dict[str, bool] = {}
    prices = [_amount(item.price) for item in receipt.items]
    known = [p for p in prices if p is not None]
    subtotal, total = _amount(receipt.subtotal), _amount(receipt.total)
    if known and len(known) == len(prices) and (subtotal or total):
        out["items_sum"] = close(sum(known), subtotal or total or 0)
    if subtotal and total:
        extra = (_amount(receipt.tax) or 0) + (_amount(receipt.service) or 0)
        discount = _amount(receipt.discount) or 0
        # Some shops print prices with tax included, so both readings are accepted.
        out["total_adds_up"] = any(
            close(subtotal + e - d, total) for e in (extra, 0) for d in (discount, 0)
        )
    cash, change = _amount(receipt.cash), _amount(receipt.change)
    if cash and total and change is not None:
        out["change_adds_up"] = close(cash - total, change)
    for item in receipt.items:
        q, unit, price = _amount(item.quantity), _amount(item.unit_price), _amount(item.price)
        if q and unit and price:
            out["lines_multiply"] = out.get("lines_multiply", True) and close(q * unit, price)
    return out
