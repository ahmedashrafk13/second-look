import json

from hypothesis import given
from hypothesis import strategies as st

from secondlook.data import page_text, target
from secondlook.schema import Item, Receipt, parse
from secondlook.scoring import arithmetic, f1, score

amounts = st.integers(1, 10**7).map(lambda n: f"{n:,}")
items = st.builds(
    Item,
    name=st.none() | st.text("abcXYZ 1&", min_size=1, max_size=8),
    quantity=st.none() | st.integers(1, 20).map(str),
    price=st.none() | amounts,
)
receipts = st.builds(
    Receipt, items=st.lists(items, max_size=5), total=st.none() | amounts, tax=st.none() | amounts
)


@given(receipts)
def test_what_the_model_is_trained_to_write_reads_back_as_the_same_receipt(receipt):
    assert parse(receipt.dump()) == receipt
    assert score(receipt, receipt).exact


@given(receipts, receipts)
def test_score_is_symmetric_and_bounded(a, b):
    forward, back = score(a, b), score(b, a)
    assert forward.true_positive == back.true_positive
    assert 0 <= f1([forward]) <= 1
    assert forward.exact == back.exact


def test_right_price_on_the_wrong_line_is_wrong():
    want = Receipt(items=[Item(name="Tea", price="5,000"), Item(name="Rice", price="9,000")])
    swapped = Receipt(items=[Item(name="Tea", price="9,000"), Item(name="Rice", price="5,000")])
    assert score(swapped, want).true_positive == 2  # the two names


def test_formatting_is_forgiven_but_magnitude_is_not():
    want = Receipt(total="Rp 12.000")
    assert score(Receipt(total="12,000"), want).exact
    assert not score(Receipt(total="1,200"), want).exact


def test_invented_field_and_unreadable_reply_both_cost():
    want = Receipt(total="10,000")
    assert not score(Receipt(total="10,000", tax="1,000"), want).exact
    assert f1([score(None, want)]) == 0


def test_parse_rejects_anything_but_one_receipt():
    for bad in (
        "",
        "sorry",
        "[]",
        '{"total": 5}',
        '{"tip": "1"}',
        '{"total": "1"} extra',
        "{" * 5000,
    ):
        assert parse(bad) is None
    assert parse('```json\n{"total": "1"}\n```') == Receipt(total="1")


def test_arithmetic_flags_a_misread_digit():
    good = Receipt(
        items=[Item(name="a", price="10,000"), Item(name="b", price="5,000")],
        subtotal="15,000",
        tax="1,500",
        total="16,500",
        cash="20,000",
        change="3,500",
    )
    assert arithmetic(good) == {"items_sum": True, "total_adds_up": True, "change_adds_up": True}
    misread = good.model_copy(update={"total": "18,500"})
    assert not all(arithmetic(misread).values())
    assert arithmetic(Receipt(total="5")) == {}


def word(text: str, x: int, y: int) -> dict:
    quad = {
        "x1": x,
        "x4": x,
        "x2": x + 40,
        "x3": x + 40,
        "y1": y,
        "y2": y,
        "y3": y + 20,
        "y4": y + 20,
    }
    return {"text": text, "quad": quad, "row_id": 0}


def test_page_text_uses_position_and_not_the_stored_order_or_labels():
    lines = [
        {"category": "total.total_price", "words": [word("9,000", 300, 52)]},
        {"category": "menu.price", "words": [word("9,000", 300, 1)]},
        {"category": "menu.nm", "words": [word("Rice", 0, 0), word("Bowl", 45, 3)]},
        {"category": "total.total_price", "words": [word("TOTAL", 0, 50)]},
    ]
    assert page_text(lines) == "Rice Bowl   9,000\nTOTAL   9,000"
    relabelled = [line | {"category": "x"} for line in reversed(lines)]
    assert page_text(relabelled) == page_text(lines)


def test_target_handles_the_shapes_cord_really_uses():
    gt = json.loads(
        '{"menu": {"nm": ["Tea", "Hot"], "price": "5,000", "sub": {"nm": "x"}},'
        ' "sub_total": [], "total": {"total_price": ["5,000", "5,500"]}}'
    )
    assert target(gt) == Receipt(items=[Item(name="Hot", price="5,000")], total="5,500")
