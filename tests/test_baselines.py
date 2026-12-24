from secondlook.baselines import forgiving


def test_format_errors_are_forgiven_but_content_is_kept() -> None:
    reply = '```json\n[{"items": [{"name": "TEA", "price": 5000, "x": 1}], "tax": "None"}]\n```'
    receipt = forgiving(reply)
    assert receipt is not None
    assert receipt.items[0].name == "TEA"
    assert receipt.items[0].price == "5000"
    assert receipt.tax is None


def test_a_reply_without_json_is_unreadable() -> None:
    assert forgiving("I cannot read this receipt.") is None
    assert forgiving('{"items": [') is None
