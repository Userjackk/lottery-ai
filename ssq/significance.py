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
    """格式化显著性结论"""
    def _judge(p: float) -> str:
        return "显著优于随机" if p < 0.05 else "在噪声范围内"

    lines = [
        "",
        "=" * 55,
        "【显著性检验】",
        "=" * 55,
        f"  红球超几何检验: p={red_p:.4f} ({_judge(red_p)})",
        f"  蓝球二项检验:   p={blue_p:.4f} ({_judge(blue_p)})",
        f"  置换检验:       p={perm_p:.4f} ({_judge(perm_p)})",
        f"  样本: {total_draws}期 | p<0.05 才认为不是噪声",
    ]
    return "\n".join(lines)
