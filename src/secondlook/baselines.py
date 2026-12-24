"""Scores each model alone, once as written and once with the format forgiven.

    python -m secondlook.baselines

A model that was never shown the target format can read a receipt correctly and still write JSON
that a program would reject. The second score separates the two kinds of failure.
"""

import json
from pathlib import Path
from typing import Any

from secondlook.data import load
from secondlook.schema import ITEM_FIELDS, SCALARS, Item, Receipt, parse
from secondlook.scoring import f1, score

RUNS = {
    "Qwen2.5-0.5B, not fine-tuned": "local-base",
    "Qwen2.5-0.5B, fine-tuned": "local-lora-600",
    "gpt-4.1-mini, no examples": "gpt-4.1-mini-0shot",
    "gpt-4.1-mini, 8 examples": "gpt-4.1-mini-8shot",
}


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, bool | dict | list):
        return None
    text = str(value).strip()
    return None if text.casefold() in {"", "none", "null", "n/a"} else text


def forgiving(reply: str) -> Receipt | None:
    """Takes the first JSON value in the reply, unwraps a list, turns numbers into text and
    ignores unknown keys."""
    starts = [i for i in (reply.find("{"), reply.find("[")) if i >= 0]
    if not starts:
        return None
    try:
        data: Any = json.JSONDecoder().raw_decode(reply[min(starts) :])[0]
    except (json.JSONDecodeError, RecursionError):
        return None
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return None
    rows = data.get("items")
    items = [
        Item(**{k: _text(row.get(k)) for k in ITEM_FIELDS})
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
    ]
    return Receipt(items=items, **{k: _text(data.get(k)) for k in SCALARS})


def main() -> None:
    targets = {e.id: e.target for e in load()["test"]}
    out: dict[str, Any] = {}
    for name, run in RUNS.items():
        rows = map(json.loads, Path(f"results/{run}.jsonl").read_text("utf-8").splitlines())
        replies = [(targets[r["id"]], r["reply"]) for r in rows if r["split"] == "test"]
        entry: dict[str, Any] = {"receipts": len(replies)}
        for how, read in (("as written", parse), ("format forgiven", forgiving)):
            read_out = [(read(reply), target) for target, reply in replies]
            scores = [score(got, target) for got, target in read_out]
            entry[how] = {
                "readable": round(sum(got is not None for got, _ in read_out) / len(replies), 4),
                "exact": round(sum(s.exact for s in scores) / len(scores), 4),
                "f1": round(f1(scores), 4),
            }
        out[name] = entry
        print(name, entry)
    text = json.dumps(out, indent=2) + "\n"
    Path("results/baselines.json").write_text(text, "utf-8", newline="\n")


if __name__ == "__main__":
    main()
