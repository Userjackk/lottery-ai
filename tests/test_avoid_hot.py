"""AICP 2.0 唯一单注规则测试：删除多注组合，固定一注 Top6 红 + Top1 蓝"""
import numpy as np

from ssq.models.ensemble import EnsembleModel


def _uniform_probs():
    return np.ones(33) / 33, np.ones(16) / 16


def test_only_one_bet_even_with_large_n_sets():
    ens = EnsembleModel()
    red, blue = _uniform_probs()
    recs = ens.generate_recommendations(red, blue, n_sets=4, draws=[])
    assert len(recs) == 1, "每期固定只输出唯一一注"
    rec = recs[0]
    assert rec["style"] == "唯一单注"
    assert len(rec["red"]) == 6
    assert len(set(rec["red"])) == 6
    assert rec["red"] == sorted(rec["red"])
    assert all(1 <= r <= 33 for r in rec["red"])
    assert 1 <= rec["blue"] <= 16


def test_pure_top6_and_top1_ranking():
    ens = EnsembleModel()
    red = np.full(33, 0.001)
    for i in [0, 5, 10, 20, 30, 32]:
        red[i] = 0.9
    blue = np.full(16, 0.001)
    blue[15] = 0.9
    recs = ens.generate_recommendations(red, blue, n_sets=4)
    assert recs[0]["red"] == [1, 6, 11, 21, 31, 33]
    assert recs[0]["blue"] == 16
    assert "均衡型" not in str(recs) and "避热型" not in str(recs)


def test_report_single_format():
    from ssq.report import format_predictions, format_prediction_single
    preds = [{"red": [1, 5, 11, 20, 28, 33], "blue": 4, "confidence": 50, "style": "唯一单注"}]
    text = format_predictions(preds, "2026135")
    assert "唯一单注" in text
    assert "红球: 01 05 11 20 28 33" in text
    assert "蓝球: 04" in text
    single = format_prediction_single(preds[0], "2026135")
    assert "红球 01 05 11 20 28 33 蓝球 04" in single
