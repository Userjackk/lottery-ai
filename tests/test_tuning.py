from ssq.tuning import resolve_weights, load_tuning, write_tuning


def test_cli_beats_tuning_for_red():
    tuning = {"red": {"baseline": 0.5, "xgboost": 0.5, "lstm": 0.0},
              "blue": {"baseline": 1.0}}
    red, blue = resolve_weights({"baseline": 1.0}, tuning)
    assert red == {"baseline": 1.0}
    assert blue == {"baseline": 1.0}


def test_tuning_used_without_cli():
    tuning = {"red": {"baseline": 0.5, "xgboost": 0.5, "lstm": 0.0},
              "blue": {"baseline": 0.7, "lstm": 0.3}}
    red, blue = resolve_weights(None, tuning)
    assert red == tuning["red"]
    assert blue == tuning["blue"]


def test_nothing_configured_returns_defaults():
    assert resolve_weights(None, None) == (None, None)


def test_missing_tuning_returns_none(tmp_path):
    assert load_tuning(tmp_path / "absent.json") is None


def test_write_then_load_roundtrip(tmp_path):
    p = tmp_path / "tuning.json"
    write_tuning({"red": {"baseline": 1.0}, "blue": {"baseline": 1.0}}, p)
    assert load_tuning(p)["red"] == {"baseline": 1.0}
