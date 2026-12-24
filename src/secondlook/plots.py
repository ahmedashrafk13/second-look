"""Draws docs/cascade.png from results/cascade.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

INK, QUIET, RUST, GREEN = "#26332c", "#8a8f83", "#a4482c", "#2f5d46"


def main() -> None:
    result = json.loads(Path("results/cascade.json").read_text("utf-8"))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    lines = (
        ("perfect knowledge", "If every mistake were known", QUIET, "--", (30, 72.5)),
        ("both", "Small model's own signals", RUST, "-", (61.5, 64)),
        ("random", "Random choice", GREEN, ":", (42, 57.9)),
    )
    for key, label, colour, style, at in lines:
        points = result["curves"][key]
        x = [100 * p["escalated"] for p in points]
        y = [100 * p["exact"] for p in points]
        axis.plot(x, y, style, color=colour, linewidth=2)
        axis.annotate(label, at, color=colour, fontsize=10)
    chosen = result["cascade"]
    axis.plot(100 * chosen["escalated"], 100 * chosen["exact"], "o", color=RUST, markersize=8)
    axis.annotate(
        f"used here: {chosen['escalated']:.0%} handed over",
        (100 * chosen["escalated"], 100 * chosen["exact"]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        color=RUST,
    )
    axis.set_xlabel("Receipts handed to the large model (%)")
    axis.set_title("Receipts with every field right (%)", loc="left", fontsize=11, color=INK)
    axis.set_xlim(0, 100)
    axis.set_ylim(54, 74)
    axis.set_yticks(range(55, 75, 5))
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(QUIET)
    axis.tick_params(colors=INK)
    axis.grid(axis="y", color="#e4e4de")
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig("docs/cascade.png")


if __name__ == "__main__":
    main()
