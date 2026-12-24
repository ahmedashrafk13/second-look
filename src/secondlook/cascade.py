"""When should the small model hand a receipt to the large one?

    python -m secondlook.cascade --local results/local-lora-600.jsonl

Everything is fitted on the 100 calibration receipts. The 300 test receipts are only scored.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from secondlook.data import SEED, familiarity, load, seen_words
from secondlook.schema import Receipt, parse
from secondlook.scoring import Score, arithmetic, f1, score

Floats = NDArray[np.float64]

# US dollars per million tokens (input, output), Azure global list prices, December 2026.
PRICES = {"gpt-4.1-mini": (0.40, 1.60)}
RESAMPLES = 2000


@dataclass(frozen=True)
class Reply:
    receipt: Receipt | None
    score: Score
    row: dict[str, Any]


def signals(receipt: Receipt | None, row: dict[str, Any]) -> list[float]:
    """What is known about a reply without its label: how sure the model was of its tokens, and
    whether the numbers it read agree with each other."""
    checks = arithmetic(receipt).values() if receipt else []
    return [
        # Log scale, because the useful differences are among replies that are nearly certain.
        float(np.log(max(-row["min_logprob"], 1e-4))),
        float(np.log(max(-row["mean_logprob"], 1e-5))),
        float(sum(not ok for ok in checks)),
        float(sum(checks)),
        float(receipt is None),
    ]


class Logistic:
    """L2-regularised logistic regression by Newton's method: five inputs, 100 examples."""

    def __init__(self, x: Floats, y: Floats, penalty: float = 1.0) -> None:
        self.mean, self.scale = x.mean(0), np.where(x.std(0) > 0, x.std(0), 1.0)
        z = self._design(x)
        ridge = np.diag([0.0] + [penalty] * x.shape[1])
        self.w = np.zeros(z.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-z @ self.w))
            gradient = z.T @ (p - y) + ridge @ self.w
            hessian = (z * (p * (1 - p))[:, None]).T @ z + ridge + 1e-9 * np.eye(len(self.w))
            step = np.linalg.solve(hessian, gradient)
            self.w -= step
            if np.abs(step).max() < 1e-8:
                break

    def _design(self, x: Floats) -> Floats:
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.scale])

    def __call__(self, x: Floats) -> Floats:
        return np.asarray(1 / (1 + np.exp(-self._design(x) @ self.w)), dtype=np.float64)


def replies(path: Path) -> dict[str, dict[str, Reply]]:
    targets = {e.id: e.target for split in load().values() for e in split}
    out: dict[str, dict[str, Reply]] = {"calibration": {}, "test": {}}
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        receipt = parse(row["reply"])
        out[row["split"]][row["id"]] = Reply(receipt, score(receipt, targets[row["id"]]), row)
    return out


def auroc(confidence: Floats, right: Floats) -> float:
    """Chance that a correct reply gets a higher confidence than an incorrect one."""
    good, bad = confidence[right == 1], confidence[right == 0]
    return float(np.mean((good[:, None] > bad) + 0.5 * (good[:, None] == bad)))


def measure(chosen: Sequence[Score]) -> dict[str, float]:
    return {
        "exact": round(sum(s.exact for s in chosen) / len(chosen), 4),
        "f1": round(f1(chosen), 4),
    }


def curve(
    small: Sequence[Score], large: Sequence[Score], order: NDArray[np.int64]
) -> list[dict[str, float]]:
    """Quality as more receipts are handed over, least confident first, in steps of 5%."""
    points = []
    for percent in range(0, 101, 5):
        moved = set(order[: round(len(order) * percent / 100)].tolist())
        mixed = [large[i] if i in moved else small[i] for i in range(len(small))]
        points.append({"escalated": percent / 100, **measure(mixed)})
    return points


def interval(a: Sequence[Score], b: Sequence[Score]) -> dict[str, Any]:
    """Paired bootstrap of a minus b over receipts."""
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(a), (RESAMPLES, len(a)))

    def table(scores: Sequence[Score]) -> tuple[Floats, Floats, Floats]:
        return (
            np.array([s.true_positive for s in scores], dtype=np.float64),
            np.array([s.predicted + s.expected for s in scores], dtype=np.float64),
            np.array([s.exact for s in scores], dtype=np.float64),
        )

    (hit_a, all_a, ok_a), (hit_b, all_b, ok_b) = table(a), table(b)
    f1_gap = 2 * hit_a[draws].sum(1) / all_a[draws].sum(1)
    f1_gap -= 2 * hit_b[draws].sum(1) / all_b[draws].sum(1)
    exact_gap = (ok_a - ok_b)[draws].mean(1)
    return {
        "exact": round(float((ok_a - ok_b).mean()), 4),
        "exact_ci95": [round(float(v), 4) for v in np.quantile(exact_gap, [0.025, 0.975])],
        "f1": round(f1(a) - f1(b), 4),
        "f1_ci95": [round(float(v), 4) for v in np.quantile(f1_gap, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--large", type=Path, default=Path("results/gpt-4.1-mini-8shot.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/cascade.json"))
    args = parser.parse_args()
    local, api = replies(args.local), replies(args.large)

    def features(split: str) -> Floats:
        return np.array([signals(r.receipt, r.row) for r in local[split].values()])

    ids = {split: list(local[split]) for split in local}
    small = {s: [local[s][i].score for i in ids[s]] for s in ids}
    large = {s: [api[s][i].score for i in ids[s]] for s in ids}
    right = {s: np.array([x.exact for x in small[s]], dtype=np.float64) for s in ids}

    x, x_test = features("calibration"), features("test")
    model = Logistic(x, right["calibration"])
    p = model(x_test)
    # Hand over when the small model is less likely to be right than the large one is on average.
    threshold = sum(s.exact for s in large["calibration"]) / len(large["calibration"])
    handed = p < threshold
    mixed = [b if h else a for a, b, h in zip(small["test"], large["test"], handed, strict=True)]

    # Three ways to rank receipts by confidence, to see which signal does the work.
    rankings = {
        "token probability": -x_test[:, 0],
        "arithmetic": -x_test[:, 2] - 10 * x_test[:, 4] + 0.01 * x_test[:, 3],
        "both": p,
    }
    rng = np.random.default_rng(SEED)
    gain = np.array(
        [
            (b.exact - a.exact, b.true_positive - a.true_positive)
            for a, b in zip(small["test"], large["test"], strict=True)
        ]
    )
    best = np.lexsort((-gain[:, 1], -gain[:, 0]))
    shuffled = [curve(small["test"], large["test"], rng.permutation(len(p))) for _ in range(200)]
    curves = {
        name: curve(small["test"], large["test"], np.argsort(c, kind="stable"))
        for name, c in rankings.items()
    }
    curves["perfect knowledge"] = curve(small["test"], large["test"], best)
    curves["random"] = [
        {k: round(float(np.mean([run[i][k] for run in shuffled])), 4) for k in shuffled[0][i]}
        for i in range(len(shuffled[0]))
    ]

    name = args.large.name.rsplit("-", 1)[0]
    price_in, price_out = PRICES[name]

    def dollars(rows: Sequence[Reply]) -> float:
        spent = sum(
            r.row["input_tokens"] * price_in + r.row["output_tokens"] * price_out for r in rows
        )
        return round(spent / 1e6 / len(ids["test"]) * 1000, 3)

    every = [api["test"][i] for i in ids["test"]]
    moved = [r for r, h in zip(every, handed, strict=True) if h]
    bins = np.clip((p * 5).astype(int), 0, 4)
    # Receipts from a shop seen in training are easier for the fine-tuned model.
    split = load()
    seen = seen_words(split["train"])
    texts = {e.id: e.text for e in split["test"]}
    known = np.array([familiarity(texts[i], seen) for i in ids["test"]])
    thirds = np.quantile(known, [1 / 3, 2 / 3])
    group = np.searchsorted(thirds, known, side="right")

    def pick(scores: Sequence[Score], g: int) -> list[Score]:
        return [s for s, own in zip(scores, group, strict=True) if own == g]

    result = {
        "test_receipts": len(p),
        "small": measure(small["test"]),
        "large": {**measure(large["test"]), "usd_per_1000": dollars(every)},
        "cascade": {
            **measure(mixed),
            "escalated": round(float(handed.mean()), 4),
            "threshold": round(threshold, 4),
            "usd_per_1000": dollars(moved),
            "kept_exact": measure([s for s, h in zip(small["test"], handed, strict=True) if not h]),
            "escalated_small": measure(
                [s for s, h in zip(small["test"], handed, strict=True) if h] or small["test"]
            ),
        },
        "cascade_minus_small": interval(mixed, small["test"]),
        "cascade_minus_large": interval(mixed, large["test"]),
        "small_minus_large": interval(small["test"], large["test"]),
        "by_similarity_to_training": {
            name: {
                "receipts": int((group == g).sum()),
                "overlap": round(float(known[group == g].mean()), 3),
                "small": measure(pick(small["test"], g)),
                "large": measure(pick(large["test"], g)),
                "cascade": measure(pick(mixed, g)),
                "escalated": round(float(handed[group == g].mean()), 4),
            }
            for g, name in enumerate(("least similar", "middle", "most similar"))
        },
        "auroc": {k: round(auroc(v, right["test"]), 4) for k, v in rankings.items()},
        "reliability": [
            {
                "predicted": round(float(p[bins == b].mean()), 3),
                "observed": round(float(right["test"][bins == b].mean()), 3),
                "receipts": int((bins == b).sum()),
            }
            for b in range(5)
            if (bins == b).any()
        ],
        "curves": curves,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", "utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=2))


if __name__ == "__main__":
    main()
