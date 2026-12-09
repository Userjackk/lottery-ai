"""显著性检验测试：区分真提升与噪声"""
import numpy as np

from ssq.significance import (
    hypergeometric_pvalue,
    binomial_pvalue,
    permutation_pvalue,
    format_significance,
)


def test_hypergeometric_null_not_significant():
    """随机水平命中（50期总命中54，期望54.5）不应显著"""
    p = hypergeometric_pvalue(total_draws=50, total_hits=54)
    assert p > 0.05


def test_hypergeometric_extreme_is_significant():
    """50期总命中150（均值3.0/6）应显著优于随机"""
    p = hypergeometric_pvalue(total_draws=50, total_hits=150)
    assert p < 0.01


def test_hypergeometric_at_mean_large_p():
    """100期总命中109（期望109.09）附近 p 值应很大"""
    p = hypergeometric_pvalue(total_draws=100, total_hits=109)
    assert p > 0.3


def test_binomial_null_not_significant():
    """50期蓝球中3次（期望3.125）不应显著"""
    p = binomial_pvalue(total_draws=50, hits=3)
    assert p > 0.5


def test_binomial_extreme_is_significant():
    """50期蓝球中12次应显著"""
    p = binomial_pvalue(total_draws=50, hits=12)
    assert p < 0.01


def test_permutation_with_signal_is_significant():
    """预测含真实信号（每期能押中3个号）时，置换检验 p 值应小"""
    rng = np.random.default_rng(42)
    n = 60
    actual_reds = [set(rng.choice(33, 6, replace=False) + 1) for _ in range(n)]
    pred_reds = []
    for a in actual_reds:
        known = rng.choice(sorted(a), 3, replace=False)
        rest = [x for x in range(1, 34) if x not in known]
        extra = rng.choice(rest, 3, replace=False)
        pred_reds.append(set(int(k) for k in known) | set(int(e) for e in extra))
    p = permutation_pvalue(pred_reds, actual_reds, n_perm=2000, seed=42)
    assert p < 0.05


def test_permutation_null_not_significant():
    """独立随机的预测与实际，置换检验 p 值应大"""
    rng = np.random.default_rng(42)
    n = 60
    actual_reds = [set(rng.choice(33, 6, replace=False) + 1) for _ in range(n)]
    pred_reds = [set(rng.choice(33, 6, replace=False) + 1) for _ in range(n)]
    p = permutation_pvalue(pred_reds, actual_reds, n_perm=2000, seed=42)
    assert p > 0.05


def test_format_significance_contains_conclusion():
    """格式化输出应包含判定结论"""
    text = format_significance(red_p=0.12, blue_p=0.45, perm_p=0.5, total_draws=50)
    assert "噪声" in text
