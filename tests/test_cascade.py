import numpy as np

from secondlook.cascade import Logistic, auroc, curve, interval, signals
from secondlook.schema import Item, Receipt
from secondlook.scoring import Score

GOOD, BAD = Score(4, 4, 4), Score(1, 4, 4)


def test_logistic_recovers_known_weights() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(0.5 + 2 * x[:, 0] - x[:, 1])))).astype(float)
    model = Logistic(x, y)
    assert np.allclose(model.w / np.array([1, *model.scale]), [0.5, 2, -1], atol=0.1)


def test_logistic_survives_a_constant_column_and_perfect_separation() -> None:
    x = np.column_stack([np.linspace(-1, 1, 40), np.zeros(40)])
    p = Logistic(x, (x[:, 0] > 0).astype(float))(x)
    assert np.isfinite(p).all() and p[0] < 0.1 < 0.9 < p[-1]


def test_auroc_counts_ties_as_half() -> None:
    assert auroc(np.array([0.9, 0.5, 0.5, 0.1]), np.array([1.0, 1, 0, 0])) == 0.875


def test_handing_over_wrong_receipts_first_reaches_the_ceiling_early() -> None:
    small, large = [GOOD, BAD, GOOD, BAD], [BAD, GOOD, GOOD, GOOD]
    points = curve(small, large, np.array([1, 3, 2, 0]))
    assert points[0]["exact"] == 0.5
    assert points[10]["exact"] == 1.0
    assert points[-1]["exact"] == 0.75


def test_interval_of_identical_systems_is_zero() -> None:
    assert interval([GOOD, BAD], [GOOD, BAD])["exact_ci95"] == [0, 0]


def test_a_receipt_that_does_not_add_up_is_flagged() -> None:
    row = {"min_logprob": -0.1, "mean_logprob": -0.01}
    item = Item(name="tea", quantity="2", unit_price="3,000", price="6,000")
    right = signals(Receipt(items=[item], total="6,000"), row)
    wrong = signals(Receipt(items=[item], total="9,000"), row)
    assert (right[2], wrong[2]) == (0, 1)
    assert signals(None, row)[4] == 1
