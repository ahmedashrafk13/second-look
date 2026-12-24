"""The target structure and the exact text the model is trained to write."""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str | None = None
    quantity: str | None = None
    unit_price: str | None = None
    price: str | None = None


class Receipt(BaseModel):
    """Amounts stay exactly as printed. Turning them into numbers is a separate step, so a
    parsing choice (is 1.500 one and a half or fifteen hundred?) never hides inside a model."""

    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[Item] = []
    subtotal: str | None = None
    discount: str | None = None
    service: str | None = None
    tax: str | None = None
    total: str | None = None
    cash: str | None = None
    card: str | None = None
    change: str | None = None

    def dump(self) -> str:
        return json.dumps(self.model_dump(exclude_none=True), ensure_ascii=False)


SCALARS = ("subtotal", "discount", "service", "tax", "total", "cash", "card", "change")
ITEM_FIELDS = ("name", "quantity", "unit_price", "price")


def parse(text: str) -> Receipt | None:
    """Reads a model reply. Returns None unless it is one valid receipt object."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data: Any = json.loads(text)
        return Receipt.model_validate(data)
    except (json.JSONDecodeError, ValidationError, RecursionError):
        return None


INSTRUCTIONS = """\
Extract this receipt as JSON.
Keys: items (list of objects with name, quantity, unit_price, price), subtotal, discount, \
service, tax, total, cash, card, change.
Copy values exactly as printed. Leave out keys that are not on the receipt. Reply with JSON only."""


def prompt(receipt_text: str) -> str:
    return f"{INSTRUCTIONS}\n\n{receipt_text}"
