"""P2-02 本地概率校准与排序评价测试（与线上 calibration.js 同口径）"""
import numpy as np
import pytest

from ssq.calibration import (
    brier_score, log_loss, reliability_bins, expected_calibration_error,
    ranking_metrics, calibration_from_periods, calibration_from_history,
)


def _probs():
    red = np.full(33, 0.02)
    red[[0, 1, 2, 3, 4, 5]] = 0.85
    blue = np.full(16, 0.02)
    blue[0] = 0.7
    return red, blue


def test_brier_logloss_and_ece_basics():
    red, blue = _probs()
    labels = np.zeros(33)
    labels[:6] = 1
    assert brier_score(red, labels) < 0.05
    assert log_loss(red, labels) < 0.3
    assert expected_calibration_error(red, labels, 10) >= 0
    bins = reliability_bins(red, labels, 10)
    assert len(bins) == 10
    assert sum(b["count"] for b in bins) == 33


def test_invalid_marginal_rejected():
    with pytest.raises(ValueError):
        brier_score([1.5] + [0.1] * 32, np.ones(33))
    with pytest.raises(ValueError):
        log_loss([0.1] * 32, np.ones(33))
    with pytest.raises(ValueError):
        ranking_metrics([0.1] * 32, [1], [0.1] * 16, 1)


def test_ranking_metrics():
    red, blue = _probs()
    m = ranking_metrics(red, [1, 2, 3, 4, 5, 6], blue, 1)
    assert m["hit_at_6"] == 6
    assert m["recall_at_6"] == 1.0
    assert m["mean_red_rank"] == 1.0
    assert m["hit_at_1_blue"] == 1
    assert m["blue_mrr"] == 1.0
    miss = ranking_metrics(red, [33], blue, 16)
    assert miss["hit_at_6"] == 0
    assert miss["hit_at_1_blue"] == 0
    assert miss["blue_mrr"] < 1


def test_calibration_from_periods_structure_and_version():
    red, blue = _probs()
    periods = [
        {"draw_no": "2026001", "actual": {"red": [1, 2, 3, 4, 5, 6], "blue": 1}, "gbdt": {"red": red, "blue": blue}},
        {"draw_no": "2026002", "actual": {"red": [1, 2, 3, 10, 11, 12], "blue": 3}, "gbdt": {"red": red, "blue": blue}},
    ]
    r = calibration_from_periods(periods, {"model_version": "aicp_2.0.0", "feature_version": "features_2.0.0"})
    assert r["model_version"] == "aicp_2.0.0"
    assert r["feature_version"] == "features_2.0.0"
    assert r["periods"] == 2
    assert r["start_draw"] == "2026001" and r["end_draw"] == "2026002"
    assert "marginal_probability" in r["semantics"]["red"]
    assert "normalized_ranking_score" in r["semantics"]["excluded"]
    assert np.isfinite(r["red"]["brier"]) and np.isfinite(r["blue"]["log_loss"])
    assert len(r["reliability"]["red"]) == 10
    assert r["ranking"]["hit_at_6_mean"] > 0
    assert r["ranking"]["blue_mrr"] > 0
    assert r["generated_at"]


def test_calibration_from_history_filters_source_and_version():
    red, blue = _probs()
    draws = {
        "2026001": {"draw_no": "2026001", "red1": 1, "red2": 2, "red3": 3, "red4": 4, "red5": 5, "red6": 6, "blue": 1},
        "2026002": {"draw_no": "2026002", "red1": 7, "red2": 8, "red3": 9, "red4": 10, "red5": 11, "red6": 12, "blue": 2},
    }
    rows = [
        {"draw_no": "2026001", "source": "live", "model_version": "m", "feature_version": "f", "gbdt_red": red.tolist(), "gbdt_blue": blue.tolist()},
        {"draw_no": "2026002", "source": "backfill", "model_version": "m", "feature_version": "f", "gbdt_red": red.tolist(), "gbdt_blue": blue.tolist()},
        {"draw_no": "2026002", "source": "live", "model_version": "old", "feature_version": "f", "gbdt_red": red.tolist(), "gbdt_blue": blue.tolist()},
    ]
    r = calibration_from_history(rows, draws, {"model_version": "m", "feature_version": "f"})
    assert r["periods"] == 1
    assert r["start_draw"] == "2026001"
