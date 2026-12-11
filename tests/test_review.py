import json
from pathlib import Path
import numpy as np

from ssq.review import number_ranks, evaluate_pick, build_review


def _probs33(values):
    """1-based 球号 -> 概率；未列出的取 0.001"""
    p = np.full(33, 0.001)
    for num, v in values.items():
        p[num - 1] = v
    return p


def test_ranks_one_based_and_order():
    p = np.full(33, 0.01)
    p[4] = 0.99
    p[0] = 0.5
    r = number_ranks(p)
    assert r[4] == 1
    assert r[0] == 2


def test_ranks_ties_share_rank():
    p = np.full(33, 0.01)
    p[0] = p[1] = 0.9
    r = number_ranks(p)
    assert r[0] == 1 and r[1] == 1
    assert r[2] == 3


def test_evaluate_pick_attribution():
    # 28-33 为 TOP6；1-12 并列第 7；其余第 19
    values = {n: 0.90 - (n - 28) * 0.01 for n in range(28, 34)}
    values.update({n: 0.5 for n in range(1, 13)})
    red = _probs33(values)
    actual_red = {33, 32, 10, 20, 21, 5}
    out = evaluate_pick(red, np.full(16, 1 / 16), actual_red, 7)
    assert out["top6_red"] == [28, 29, 30, 31, 32, 33]
    assert out["red_hits"] == 2
    assert out["actual_red_ranks"] == {"33": 6, "32": 5, "10": 7, "20": 19, "21": 19, "5": 7}
    assert out["missed_above_cut"] == [5, 10, 20, 21]
    assert out["missed_below_cut"] == [28, 29, 30, 31]
    assert out["unexpected_hits"] == [20, 21]
    assert out["blue_hit"] is False
    assert out["blue_rank"] == 1


def test_build_review_marks_unavailable_models():
    record = {
        "draw_no": "2026150", "source": "live",
        "models": json.dumps({"baseline": {"red": list(np.full(33, 1 / 33)), "blue": list(np.full(16, 1 / 16))}}),
        "fused": json.dumps({"red": list(np.full(33, 1 / 33)), "blue": list(np.full(16, 1 / 16))}),
        "recommendations": json.dumps([{"style": "稳健型", "red": [1, 2, 3, 4, 5, 6], "blue": 1}]),
    }
    draw = {"draw_no": "2026150", "red1": 1, "red2": 2, "red3": 3, "red4": 4, "red5": 5,
            "red6": 6, "blue": 1}
    out = build_review(record, draw)
    assert out["fused"]["red_hits"] == 6
    assert "xgboost" not in out["models"]
    assert out["models"]["baseline"]["red_hits"] >= 0


def test_fixture_cases():
    cases = json.loads((Path(__file__).parent / "fixtures" / "review-cases.json").read_text("utf-8"))
    for case in cases:
        red = np.array(case["probs"]["red"], dtype=float)
        blue = np.array(case["probs"]["blue"], dtype=float)
        out = evaluate_pick(red, blue, set(case["actual"]["red"]), case["actual"]["blue"])
        assert out["red_hits"] == case["expected_red_hits"]
        assert out["blue_hit"] == case["expected_blue_hit"]


def test_blue_rank_is_actual_blue_position():
    blue = np.full(16, 0.01)
    blue[0] = 0.9
    blue[6] = 0.5
    out = evaluate_pick(np.full(33, 1 / 33), blue, {1}, 7)
    assert out["blue"] == 1
    assert out["blue_hit"] is False
    assert out["blue_rank"] == 2
