"""基线实验组与随机基线对照（与线上 baseline.js 语义一致）

语义约定：
- score：原始排序分数
- normalized_score：归一化排序分数（和为 1），只用于排序/融合
- marginal_probability：号码边际入选概率（红球总和 6、蓝球总和 1），才可用于 Brier/LogLoss
"""
import numpy as np
from .config import RED_MAX, BLUE_MAX, RED_COUNT


def _reds(d):
    return [d["red1"], d["red2"], d["red3"], d["red4"], d["red5"], d["red6"]]


def _normalize(arr):
    s = float(arr.sum()) or 1.0
    return arr / s


def _as_result(name, red, blue, marginal=True):
    red = np.asarray(red, dtype=float)
    blue = np.asarray(blue, dtype=float)
    return {
        "name": name,
        "red": {
            "score": red.copy(),
            "normalized_score": _normalize(red),
            "marginal_probability": red.copy() if marginal else None,
        },
        "blue": {
            "score": blue.copy(),
            "normalized_score": _normalize(blue),
            "marginal_probability": blue.copy() if marginal else None,
        },
    }


def _counts(draws, window):
    recent = draws[-min(window, len(draws)):]
    red = np.zeros(RED_MAX)
    blue = np.zeros(BLUE_MAX)
    for d in recent:
        for k in _reds(d):
            red[k - 1] += 1
        blue[d["blue"] - 1] += 1
    return red, blue, len(recent)


def _smoothed(red_count, blue_count, n, alpha):
    red = (red_count + alpha * (RED_COUNT / RED_MAX)) / (n + alpha)
    blue = (blue_count + alpha * (1 / BLUE_MAX)) / (n + alpha)
    return red, blue


def fit_uniform():
    return _as_result("uniform",
                      np.full(RED_MAX, RED_COUNT / RED_MAX),
                      np.full(BLUE_MAX, 1 / BLUE_MAX))


def fit_frequency(draws, window):
    rc, bc, n = _counts(draws, window)
    red, blue = _smoothed(rc, bc, n, 0.001)
    return _as_result(f"frequency_{window}", red, blue)


def fit_smoothed_frequency(draws, window=50, alpha=5.0):
    rc, bc, n = _counts(draws, window)
    red, blue = _smoothed(rc, bc, n, alpha)
    return _as_result("smoothed_frequency", red, blue)


def fit_exponential(draws, decay=30.0, alpha=5.0):
    n = len(draws)
    rc = np.zeros(RED_MAX)
    bc = np.zeros(BLUE_MAX)
    total_w = 0.0
    for i, d in enumerate(draws):
        w = float(np.exp(-(n - 1 - i) / decay))
        total_w += w
        for k in _reds(d):
            rc[k - 1] += w
        bc[d["blue"] - 1] += w
    red, blue = _smoothed(rc, bc, total_w, alpha)
    return _as_result("exponential", red, blue)


def fit_omission_weighted(draws, window=50, factor=0.05):
    rc, bc, _ = _counts(draws, window)
    n = len(draws)
    red_omit = np.full(RED_MAX, n, dtype=float)
    blue_omit = np.full(BLUE_MAX, n, dtype=float)
    for i in range(n - 1, -1, -1):
        d = draws[i]
        for k in _reds(d):
            if red_omit[k - 1] == n:
                red_omit[k - 1] = n - 1 - i
        b = d["blue"] - 1
        if blue_omit[b] == n:
            blue_omit[b] = n - 1 - i
    red = (rc + 1) * (1 + red_omit * factor)
    blue = (bc + 1) * (1 + np.minimum(blue_omit, 15) * factor)
    return _as_result("omission_weighted", red, blue, marginal=False)


BASELINES = {
    "uniform": lambda d: fit_uniform(),
    "frequency_20": lambda d: fit_frequency(d, 20),
    "frequency_50": lambda d: fit_frequency(d, 50),
    "exponential": fit_exponential,
    "smoothed_frequency": fit_smoothed_frequency,
    "omission_weighted": fit_omission_weighted,
}


def random_baseline_backtest(draws, start=100, end=None, seed=42):
    """随机选号滚动回测（对照组）

    每期随机选 6 个红球 + 1 个蓝球，统计命中分布。
    返回 dict，包含与 model backtest 可对比的指标。
    """
    rng = np.random.default_rng(seed)
    if end is None:
        end = len(draws)
    total = end - start

    red_hit_dist = {i: 0 for i in range(7)}
    blue_hits = 0

    for i in range(start, end):
        actual = draws[i]
        actual_reds = set(_reds(actual))

        pred_reds = set(rng.choice(range(1, RED_MAX + 1), size=RED_COUNT, replace=False))
        pred_blue = int(rng.integers(1, BLUE_MAX + 1))

        rh = len(pred_reds & actual_reds)
        bh = 1 if pred_blue == actual["blue"] else 0

        red_hit_dist[rh] += 1
        blue_hits += bh

    avg_red = sum(k * v for k, v in red_hit_dist.items()) / total
    avg_blue_pct = blue_hits / total * 100

    return {
        "red_hit_dist": red_hit_dist,
        "blue_hits": blue_hits,
        "total": total,
        "avg_red": avg_red,
        "avg_blue_pct": avg_blue_pct,
    }


def format_random_baseline(results: dict) -> str:
    """格式化随机基线回测结果"""
    total = results["total"]
    lines = []
    lines.append("\n" + "=" * 55)
    lines.append("【随机基线对照组】")
    lines.append("=" * 55)
    lines.append(f"总期数: {total}")
    lines.append("\n红球命中分布:")
    for hits, count in results["red_hit_dist"].items():
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        lines.append(f"  {hits}球: {count:4d}期 ({pct:5.1f}%) {bar}")
    lines.append(f"\n红球平均命中: {results['avg_red']:.2f}/6 (随机期望: {6*6/33:.2f})")
    lines.append(f"蓝球命中率: {results['avg_blue_pct']:.1f}% (随机期望: {100/BLUE_MAX:.1f}%)")
    return "\n".join(lines)
