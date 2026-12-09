"""避热型推荐风格测试"""
import numpy as np

from ssq.models.ensemble import EnsembleModel


def _uniform_probs():
    red = np.ones(33) / 33
    blue = np.ones(16) / 16
    return red, blue


def test_fourth_style_exists_and_named():
    """n_sets=4 应返回4组推荐，第4组是避热型"""
    ens = EnsembleModel()
    red, blue = _uniform_probs()
    recs = ens.generate_recommendations(red, blue, n_sets=4)
    assert len(recs) == 4
    assert recs[3]["style"] == "避热型"


def test_avoid_hot_style_limits_small_numbers():
    """避热型红球中 1-12（生日月份号）应不超过2个"""
    ens = EnsembleModel()
    red, blue = _uniform_probs()
    for _ in range(10):
        recs = ens.generate_recommendations(red, blue, n_sets=4)
        small = [r for r in recs[3]["red"] if r <= 12]
        assert len(small) <= 2, f"避热型小号过多: {recs[3]['red']}"


def test_avoid_hot_style_sum_floor():
    """避热型红球和值应 >= 95（避开低和值组合）"""
    ens = EnsembleModel()
    red, blue = _uniform_probs()
    for _ in range(10):
        recs = ens.generate_recommendations(red, blue, n_sets=4)
        assert sum(recs[3]["red"]) >= 95, f"避热型和值过低: {recs[3]['red']}"


def test_avoid_hot_style_blue_prefers_high():
    """避热型蓝球应优先从 13-16 选（避开月份号蓝球）"""
    ens = EnsembleModel()
    red, blue = _uniform_probs()
    for _ in range(10):
        recs = ens.generate_recommendations(red, blue, n_sets=4)
        assert recs[3]["blue"] >= 13, f"避热型蓝球应>=13: {recs[3]['blue']}"


def test_report_names_four_styles():
    """报告应能命名4种风格"""
    from ssq.report import format_predictions
    preds = [
        {"red": [1, 5, 11, 20, 28, 33], "blue": 4, "confidence": 50},
        {"red": [2, 6, 12, 21, 27, 31], "blue": 8, "confidence": 40},
        {"red": [3, 7, 13, 22, 26, 30], "blue": 9, "confidence": 30},
        {"red": [4, 9, 15, 24, 29, 32], "blue": 14, "confidence": 20, "style": "避热型"},
    ]
    text = format_predictions(preds, "2026135")
    assert "避热型" in text
