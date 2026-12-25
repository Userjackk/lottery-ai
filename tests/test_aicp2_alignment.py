"""AICP 2.0 本地（Python）对齐修复测试：特征、基线、统计、复盘"""
import json
import numpy as np
import pytest

from ssq.config import FEATURE_VERSION, RED_MAX, BLUE_MAX
from ssq.features import (
    build_feature_matrix, build_next_features, detect_constant_features, bin_stats,
    FEATURE_DIM, FEATURE_SPEC, FEATURE_VERSION as FV,
)
from ssq.baseline import (
    fit_uniform, fit_frequency, fit_smoothed_frequency, fit_exponential,
    fit_omission_weighted, BASELINES,
)
from ssq.models.baseline import BaselineModel
from ssq.significance import (
    bonferroni, mean_ci, sign_flip_pvalue, paired_comparison,
    RED_RANDOM_MEAN, BLUE_RANDOM_HIT, format_significance,
)
from ssq.review import (
    evaluate_pick, normalize_actual, build_review, aggregate_stats,
)


def _make_draw(red, blue, no="2026001"):
    r = sorted(red)
    return {"draw_no": no, "date": "2026-01-01",
            "red1": r[0], "red2": r[1], "red3": r[2],
            "red4": r[3], "red5": r[4], "red6": r[5], "blue": blue}


def _synthetic(n, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        red = rng.choice(range(1, 34), size=6, replace=False).tolist()
        out.append(_make_draw(red, int(rng.integers(1, 17)), f"2026{i+1:03d}"))
    return out


def test_feature_dim_and_version_match_js():
    assert FEATURE_DIM == 261
    assert FEATURE_SPEC["dim"] == FEATURE_DIM
    assert FEATURE_VERSION == "features_2.0.0"
    assert FV == FEATURE_VERSION
    X, y_red, y_blue = build_feature_matrix(_synthetic(200, 3))
    assert X.shape[1] == FEATURE_DIM
    assert y_red.shape[1] == 33 and y_blue.shape[1] == 16


def test_no_constant_features_in_training_matrix():
    X, _, _ = build_feature_matrix(_synthetic(400, 9))
    assert detect_constant_features(X) == []


def test_feature_values_normalized_and_bin_stats():
    X, _, _ = build_feature_matrix(_synthetic(200, 5))
    assert X.min() >= -1e-6 and X.max() <= 1 + 1e-6
    stats = bin_stats(X)
    assert len(stats) == FEATURE_DIM
    for s in stats:
        assert 0 <= s["coverage"] <= 1
        assert 0 <= s["saturation"] <= 1


def test_long_omission_not_saturated():
    draws = _synthetic(100, 5)
    for i, d in enumerate(draws):
        reds = [d[f"red{k}"] for k in range(1, 7)]
        reds = [r for r in reds if r != 33]
        if i % 10 == 0:
            reds = reds[:5] + [33]
        used = set(reds)
        cand = 1
        while len(reds) < 6:
            if cand not in used:
                reds.append(cand)
                used.add(cand)
            cand += 1
        r = sorted(reds)
        for k in range(6):
            d[f"red{k+1}"] = r[k]
    X, _, _ = build_feature_matrix(draws)
    col = 32 * 5 + 1
    vals = X[:, col]
    assert vals.max() <= 1 + 1e-6
    bins = np.clip(np.floor(vals * 32).astype(int), 0, 31)
    assert len(np.unique(bins)) >= 2
    assert (bins == 31).sum() < len(vals)


def test_cross_overlap_feature_is_number_intersection():
    draws = [_make_draw([1, 2, 3, 4, 5, 6], 1, f"2026{i:03d}") for i in range(60)]
    f = build_next_features(draws)
    assert abs(f[0, 252] - 1.0) < 1e-6
    assert abs(f[0, 253] - 1.0) < 1e-6
    assert abs(f[0, 254] - 6 / 33) < 1e-6


def test_no_future_leak():
    a = _synthetic(80, 21)
    b = [dict(d) for d in a]
    for i in range(61, 80):
        b[i] = _make_draw([1, 2, 3, 4, 5, 6], 1, b[i]["draw_no"])
    fa = build_next_features(a[:61])
    fb = build_next_features(b[:61])
    np.testing.assert_allclose(fa, fb)
    Xa, _, _ = build_feature_matrix(a[:62])
    Xb, _, _ = build_feature_matrix(b[:62])
    np.testing.assert_allclose(Xa, Xb)


def test_baselines_zero_frequency_and_semantics():
    draws = [_make_draw([1, 2, 3, 4, 5, 6], 1, f"2026{i:03d}") for i in range(30)]
    for name in ("uniform", "frequency_20", "frequency_50", "exponential", "smoothed_frequency"):
        b = BASELINES[name](draws)
        assert b["red"]["marginal_probability"].min() > 0, name
        assert b["blue"]["marginal_probability"].min() > 0, name
        assert abs(b["red"]["marginal_probability"].sum() - 6) < 1e-9
        assert abs(b["blue"]["marginal_probability"].sum() - 1) < 1e-9
        assert abs(b["red"]["normalized_score"].sum() - 1) < 1e-9
        assert abs(b["blue"]["normalized_score"].sum() - 1) < 1e-9
    om = fit_omission_weighted(draws)
    assert om["red"]["marginal_probability"] is None
    assert om["blue"]["marginal_probability"] is None
    u = fit_uniform()
    assert abs(u["red"]["marginal_probability"][0] - 6 / 33) < 1e-12
    assert abs(u["blue"]["marginal_probability"][0] - 1 / 16) < 1e-12


def test_baseline_model_smoothed_and_meta():
    draws = _synthetic(120, 2)
    m = BaselineModel()
    m.fit(draws)
    red_m, blue_m = m.predict_marginal()
    assert red_m.min() > 0 and blue_m.min() > 0
    assert abs(red_m.sum() - 6) < 1e-9
    assert abs(blue_m.sum() - 1) < 1e-9
    rw, bw = m.predict_proba()
    assert abs(rw.sum() - 1) < 1e-9 and abs(bw.sum() - 1) < 1e-9
    assert m.meta()["feature_version"] == FEATURE_VERSION


def test_multiple_testing_correction_and_paired_stats():
    assert bonferroni(0.01, 2) == pytest.approx(0.02)
    assert bonferroni(0.8, 2) == 1.0
    ci = mean_ci([1, 1, 1, 1])
    assert ci["mean"] == 1
    p = sign_flip_pvalue([1] * 20, n_perm=2000, seed=42)
    assert p < 0.01
    assert sign_flip_pvalue([-1] * 10, n_perm=100, seed=1) == 1.0
    paired = paired_comparison([1, 1, 1, 1, 1, 1], n_perm=2000, seed=42)
    assert paired["mean_diff"] == 1
    assert paired["p_value_adjusted"] >= paired["p_value"]
    text = format_significance(0.01, 0.3, 0.5, 50)
    assert "校正" in text
    assert RED_RANDOM_MEAN == pytest.approx(36 / 33)
    assert BLUE_RANDOM_HIT == pytest.approx(1 / 16)


def test_string_numbers_equal_number_results():
    red = np.full(33, 1 / 33)
    blue = np.full(16, 1 / 16)
    a = evaluate_pick(red, blue, {1, 2, 3, 4, 5, 6}, 1)
    b = evaluate_pick(red, blue, {"1", "2", "3", "4", "5", "6"}, "1")
    assert a["red_hits"] == b["red_hits"]
    assert a["blue_hit"] == b["blue_hit"]
    with pytest.raises(ValueError):
        normalize_actual({"red1": 1, "red2": 1, "red3": 2, "red4": 3, "red5": 4, "red6": 5, "blue": 1})


def test_missing_fused_excluded_from_valid_samples():
    record = {
        "draw_no": "2026150", "source": "live",
        "models": json.dumps({"baseline": {"red": list(np.full(33, 1 / 33)), "blue": list(np.full(16, 1 / 16))}}),
        "fused": json.dumps({}),
        "recommendations": json.dumps([{"style": "稳健型", "red": [1, 2, 3, 4, 5, 6], "blue": "1"}]),
    }
    draw = {"draw_no": "2026150", "red1": 1, "red2": 2, "red3": 3, "red4": 4, "red5": 5, "red6": 6, "blue": 1}
    rev = build_review(record, draw)
    assert rev["fused"] is None
    assert rev["fused_valid"] is False
    assert rev["pick"]["red_hits"] == 6
    assert rev["pick"]["blue_hit"] is True
    rows = [{"id": 1, "draw_no": "2026150", "source": "live", "review": json.dumps(rev)}]
    out = aggregate_stats(rows)
    assert out["periods"] == 0
    assert out["missing_fused"] == 1


def test_aggregate_stats_reports_correction_effect_ci_paired():
    def rev_for(no, base_hits, xgb_hits):
        return {
            "fused": {"red_hits": xgb_hits, "blue_hit": False, "top6_red": [1, 2, 3, 4, 5, 6]},
            "fused_valid": True,
            "actual": {"red": [1, 2, 3, 4, 5, 6], "blue": 7},
            "models": {
                "baseline": {"red_hits": base_hits, "blue_hit": False},
                "xgboost": {"red_hits": xgb_hits, "blue_hit": True},
            },
        }
    rows = [{"id": i, "draw_no": f"20261{i:02d}", "source": "live",
             "review": json.dumps(rev_for(f"20261{i:02d}", 1, 3))} for i in range(40)]
    out = aggregate_stats(rows, paired_perm=500)
    assert out["periods"] == 40
    assert out["avg_red"] == 3
    assert out["red_expected"] == pytest.approx(1.091, abs=0.001)
    assert out["red_effect"] == pytest.approx(3 - 36 / 33, abs=0.001)
    assert len(out["red_ci95"]) == 2
    assert out["red_p_adjusted"] >= out["red_p"]
    assert "校正" in out["verdict"]
    assert out["paired_vs_baseline"]["periods"] == 40
    assert out["paired_vs_baseline"]["red"]["mean_diff"] == 2
    assert out["bet_rule"] == "top6_red_top1_blue_single_bet"
    assert out["single_bet"]["periods"] == 40
    assert out["single_bet"]["avg_red_hits"] == 3
    assert out["single_bet"]["avg_total_hits"] == pytest.approx(3, abs=0.001)
    assert out["single_bet"]["blue_hit_rate"] == 0
    assert out["single_bet"]["joint_hit_rate"] == 0
    assert out["single_bet"]["red_hit_dist"] == {"3": 40}
    assert out["single_bet"]["red_gain_vs_random"] == pytest.approx(3 - 36 / 33, abs=0.001)
