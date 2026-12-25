"""回测显著性检验：区分真提升与噪声

三个检验：
- 红球超几何精确检验：无效假设下命中数 ~ 超几何(33, 6, 6)
- 蓝球二项精确检验：无效假设下命中数 ~ B(T, 1/16)
- 置换检验：预测与实际配对循环错位，检验预测是否携带期次特定信息
"""
import numpy as np
from math import comb
from scipy import stats

from .config import RED_MAX, RED_COUNT, BLUE_MAX

RED_RANDOM_MEAN = RED_COUNT * RED_COUNT / RED_MAX  # 36/33
BLUE_RANDOM_HIT = 1 / BLUE_MAX
MULTIPLE_TESTS = 2  # 红球/蓝球两个主要终点


def bonferroni(p: float, tests: int = MULTIPLE_TESTS) -> float:
    """Bonferroni 多重检验校正（红蓝两终点默认 ×2）"""
    if p is None or not np.isfinite(p):
        return 1.0
    return float(min(1.0, max(0.0, float(p)) * tests))


def mean_ci(values, z: float = 1.96) -> dict:
    """均值与 95% 置信区间（正态近似）"""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "se": 0.0, "low": 0.0, "high": 0.0}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "se": float(se),
            "low": mean - z * se, "high": mean + z * se}


def sign_flip_pvalue(diffs, n_perm: int = 100000, seed: int = 42) -> float:
    """配对差值单侧符号翻转检验（观察均值 > 0）

    前提：配对差值分布近似对称，零假设下符号可交换；记录 seed 与置换次数保证可复现。
    """
    d = np.asarray([v for v in diffs if np.isfinite(v)], dtype=float)
    if d.size == 0:
        return 1.0
    observed = float(d.mean())
    if observed <= 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    means = (signs * d[None, :]).mean(axis=1)
    count = int(np.sum(means >= observed))
    return float((count + 1) / (n_perm + 1))


def paired_comparison(diffs, n_perm: int = 100000, seed: int = 42) -> dict:
    """逐期配对差值统计：均值、CI、校正后 p 值"""
    ci = mean_ci(diffs)
    p = sign_flip_pvalue(diffs, n_perm=n_perm, seed=seed)
    return {
        "periods": ci["n"],
        "mean_diff": ci["mean"],
        "ci95": [ci["low"], ci["high"]],
        "p_value": p,
        "p_value_adjusted": bonferroni(p, 2),
    }


def hypergeometric_pvalue(total_draws: int, total_hits: int) -> float:
    """红球总命中数的超几何精确 p 值（P(X >= total_hits)）

    每期任取6号与6个中奖号的命中数 ~ Hypergeom(N=33, K=6, n=6)，
    期数独立同分布，总命中用其 T 倍卷积的尾部概率。
    """
    if total_draws <= 0:
        return 1.0
    single = stats.hypergeom(RED_MAX, RED_COUNT, RED_COUNT)
    # T 重卷积：逐期卷积累积分布
    pmf = np.array([single.pmf(k) for k in range(RED_COUNT + 1)])
    conv = pmf.copy()
    for _ in range(total_draws - 1):
        conv = np.convolve(conv, pmf)
    tail = conv[total_hits:]
    return float(min(tail.sum(), 1.0))


def binomial_pvalue(total_draws: int, hits: int) -> float:
    """蓝球命中数的二项精确 p 值（P(X >= hits)，n=T, p=1/16）"""
    if total_draws <= 0:
        return 1.0
    return float(stats.binom.sf(hits - 1, total_draws, 1 / BLUE_MAX))


def permutation_pvalue(pred_reds: list[set], actual_reds: list[set],
                       n_perm: int = 10000, seed: int = None) -> float:
    """置换检验：循环错位预测-实际配对，看真实总命中落在错位分布的哪个分位

    预测若含期次特定信息，真实配对命中率应显著高于错位配对。
    """
    n = len(pred_reds)
    if n == 0:
        return 1.0
    rng = np.random.default_rng(seed)

    def _total_hits(shifts: np.ndarray) -> int:
        return sum(len(pred_reds[i] & actual_reds[(i + s) % n])
                   for i, s in enumerate(shifts))

    observed = _total_hits(np.zeros(n, dtype=int))
    count_ge = 0
    for _ in range(n_perm):
        shifts = rng.integers(0, n, size=n)
        if _total_hits(shifts) >= observed:
            count_ge += 1
    return (count_ge + 1) / (n_perm + 1)


def format_significance(red_p: float, blue_p: float, perm_p: float,
                        total_draws: int) -> str:
    """格式化显著性结论（红蓝两终点进行多重检验校正）"""
    red_adj = bonferroni(red_p, 2)
    blue_adj = bonferroni(blue_p, 2)

    def _judge(p: float) -> str:
        return "显著优于随机" if p < 0.05 else "未发现显著证据（噪声范围内）"

    lines = [
        "",
        "=" * 55,
        "【显著性检验】",
        "=" * 55,
        f"  红球超几何检验: p={red_p:.4f} 校正p={red_adj:.4f} ({_judge(red_adj)})",
        f"  蓝球二项检验:   p={blue_p:.4f} 校正p={blue_adj:.4f} ({_judge(blue_adj)})",
        f"  置换检验:       p={perm_p:.4f} ({_judge(perm_p)})",
        f"  样本: {total_draws}期 | 红蓝主要终点 Bonferroni 校正（×2），校正 p<0.05 才认为不是噪声",
        "  注意：未发现显著证据 ≠ 证明没有预测能力；30期仅为最低展示门槛，不构成统计功效保证。",
    ]
    return "\n".join(lines)
