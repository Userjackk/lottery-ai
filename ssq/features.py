from itertools import combinations

import numpy as np
from .config import (
    RED_MAX, BLUE_MAX, RED_COUNT, FEATURE_VERSION, FEATURE_BINS,
)


def _reds(draw: dict) -> list[int]:
    return [draw["red1"], draw["red2"], draw["red3"], draw["red4"], draw["red5"], draw["red6"]]


def _group_columns():
    omit, freq = [], []
    for num in range(RED_MAX):
        b = num * 5
        omit.extend([b, b + 1])
        freq.extend([b + 2, b + 3, b + 4])
    for num in range(BLUE_MAX):
        b = 165 + num * 5
        omit.extend([b, b + 1])
        freq.extend([b + 2, b + 3, b + 4])
    return tuple(omit), tuple(freq)


_OMIT_COLS, _FREQ_COLS = _group_columns()

FEATURE_GROUPS = [
    ("omit", _OMIT_COLS),
    ("frequency", _FREQ_COLS),
    ("global_prev", 245, 251),
    ("consecutive_span_ac", (251, 259, 260)),
    ("cross_overlap", 252, 254),
    ("recent_hot_long_omit", 254, 257),
    ("omit_std", 257, 259),
]
FEATURE_DIM = 261
FEATURE_SPEC = {
    "version": FEATURE_VERSION,
    "dim": FEATURE_DIM,
    "bins": FEATURE_BINS,
    "groups": [
        {"name": "omit", "size": 98},
        {"name": "frequency", "size": 147},
        {"name": "global_prev", "size": 6},
        {"name": "consecutive_span_ac", "size": 3},
        {"name": "cross_overlap", "size": 2},
        {"name": "recent_hot_long_omit", "size": 3},
        {"name": "omit_std", "size": 2},
    ],
    "features": [
        "red_j omit log1p / log1p(n), 遗漏比值 log1p(omit/gap)/log1p(n/gap), freq20/30/50",
        "blue_j 同上（gap=16）",
        "prev_odd, prev_big, prev_zone1/2/3, prev_sum",
        "prev_consecutive, prev_span/33, ac_value/27",
        "overlap_prev2, overlap_recent5（跨期同号码交集数，非排序位置差）",
        "hot5（近5期出现>=2次红球数/33）, hot10（近10期出现>=3次红球数/33）, long_omit（遗漏超过理论均值号码数/33）",
        "omit std / n（红、蓝）",
    ],
    "range": "[0,1]",
    "computation": "逐期仅使用目标期之前已知开奖数据滚动计算；标签为下一期开奖号码",
}


def build_feature_matrix(draws: list[dict], lookback_windows: list[int] = None):
    """构建特征矩阵和标签（向量化版本）"""
    if lookback_windows is None:
        lookback_windows = [20, 30, 50]

    min_history = max(lookback_windows) + 1
    if len(draws) < min_history:
        raise ValueError(f"数据不足，至少需要{min_history}期")

    n = len(draws)
    red_matrix = np.zeros((n, RED_MAX), dtype=np.float32)
    blue_vec = np.zeros(n, dtype=np.int32)
    for idx, d in enumerate(draws):
        for key in [f"red{i}" for i in range(1, 7)]:
            red_matrix[idx, d[key] - 1] = 1.0
        blue_vec[idx] = d["blue"]

    red_cumsum = np.cumsum(red_matrix, axis=0)
    blue_onehot = np.zeros((n, BLUE_MAX), dtype=np.float32)
    for b in range(BLUE_MAX):
        blue_onehot[:, b] = (blue_vec == b + 1).astype(np.float32)
    blue_cumsum = np.cumsum(blue_onehot, axis=0)

    X_list, y_red_list, y_blue_list = [], [], []
    for i in range(min_history, n - 1):
        features = _extract_vectorized(
            i, draws, red_matrix, blue_vec, red_cumsum, blue_cumsum, lookback_windows
        )
        red_label = red_matrix[i + 1].copy()
        blue_label = np.zeros(BLUE_MAX, dtype=np.float32)
        blue_label[draws[i + 1]["blue"] - 1] = 1.0
        X_list.append(features)
        y_red_list.append(red_label)
        y_blue_list.append(blue_label)

    return np.array(X_list, dtype=np.float32), np.array(y_red_list), np.array(y_blue_list)


def build_next_features(draws: list[dict], lookback_windows: list[int] = None) -> np.ndarray:
    """为下一期预测构建特征向量"""
    if lookback_windows is None:
        lookback_windows = [20, 30, 50]
    n = len(draws)
    red_matrix = np.zeros((n, RED_MAX), dtype=np.float32)
    blue_vec = np.zeros(n, dtype=np.int32)
    for idx, d in enumerate(draws):
        for key in [f"red{i}" for i in range(1, 7)]:
            red_matrix[idx, d[key] - 1] = 1.0
        blue_vec[idx] = d["blue"]

    red_cumsum = np.cumsum(red_matrix, axis=0)
    blue_onehot = np.zeros((n, BLUE_MAX), dtype=np.float32)
    for b in range(BLUE_MAX):
        blue_onehot[:, b] = (blue_vec == b + 1).astype(np.float32)
    blue_cumsum = np.cumsum(blue_onehot, axis=0)
    features = _extract_vectorized(
        n - 1, draws, red_matrix, blue_vec, red_cumsum, blue_cumsum, lookback_windows
    )
    return features.reshape(1, -1)


def _extract_vectorized(
    pos: int,
    draws: list[dict],
    red_matrix: np.ndarray,
    blue_vec: np.ndarray,
    red_cumsum: np.ndarray,
    blue_cumsum: np.ndarray,
    windows: list[int],
) -> np.ndarray:
    """向量化提取单期特征（版本 features_2.0.0，维度 261，取值 [0,1]）"""
    n = pos + 1
    features = []

    red_omits = np.full(RED_MAX, n, dtype=np.float32)
    for j in range(pos, -1, -1):
        appeared = np.where(red_matrix[j] == 1)[0]
        for num in appeared:
            if red_omits[num] == n:
                red_omits[num] = pos - j
        if (red_omits < n).all():
            break

    blue_omits = np.full(BLUE_MAX, n, dtype=np.float32)
    for j in range(pos, -1, -1):
        b = blue_vec[j] - 1
        if blue_omits[b] == n:
            blue_omits[b] = pos - j
        if (blue_omits < n).all():
            break

    red_gap = RED_MAX / RED_COUNT
    blue_gap = BLUE_MAX
    log_n = float(np.log1p(n))

    for num in range(RED_MAX):
        # log1p 归一化，避免遗漏比值 >1 时线性分箱饱和到末箱
        features.append(float(np.log1p(red_omits[num]) / log_n))
        features.append(float(np.log1p(red_omits[num] / red_gap) / np.log1p(n / red_gap)))
        for w in windows:
            if w < 15:
                continue
            end = pos + 1
            start = max(0, end - w)
            s = red_cumsum[end - 1, num] - (red_cumsum[start - 1, num] if start > 0 else 0)
            features.append(float(s / (end - start)))

    for num in range(BLUE_MAX):
        features.append(float(np.log1p(blue_omits[num]) / log_n))
        features.append(float(np.log1p(blue_omits[num] / blue_gap) / np.log1p(n / blue_gap)))
        for w in windows:
            if w < 15:
                continue
            end = pos + 1
            start = max(0, end - w)
            s = blue_cumsum[end - 1, num] - (blue_cumsum[start - 1, num] if start > 0 else 0)
            features.append(float(s / (end - start)))

    prev = sorted(_reds(draws[pos]))
    features.append(sum(1 for r in prev if r % 2 == 1) / RED_COUNT)
    features.append(sum(1 for r in prev if r > 16) / RED_COUNT)
    features.append(sum(1 for r in prev if r <= 11) / RED_COUNT)
    features.append(sum(1 for r in prev if 12 <= r <= 22) / RED_COUNT)
    features.append(sum(1 for r in prev if r >= 23) / RED_COUNT)
    features.append(sum(prev) / (RED_MAX * RED_COUNT))
    features.append(sum(1 for i in range(len(prev) - 1) if prev[i + 1] - prev[i] == 1) / RED_COUNT)

    # 跨期交集：同一号码跨期重现数量（替代不可解释的排序位置绝对差）
    prev_set = set(prev)
    if pos >= 1:
        prev2 = set(_reds(draws[pos - 1]))
        features.append(len(prev_set & prev2) / RED_COUNT)
    else:
        features.append(0.0)
    lags = min(5, pos)
    if lags > 0:
        avg_overlap = np.mean([
            len(prev_set & set(_reds(draws[pos - lag]))) / RED_COUNT
            for lag in range(1, lags + 1)
        ])
        features.append(float(avg_overlap))
    else:
        features.append(0.0)

    # 近期热号（原 hot=count(red_omits==0) 恒为 6，已删除）
    start5 = max(0, pos - 5 + 1)
    recent5_counts = red_matrix[start5:pos + 1].sum(axis=0)
    features.append(float(np.sum(recent5_counts >= 2) / RED_MAX))
    start10 = max(0, pos - 10 + 1)
    recent10_counts = red_matrix[start10:pos + 1].sum(axis=0)
    features.append(float(np.sum(recent10_counts >= 3) / RED_MAX))

    theoretical_avg = n * RED_COUNT / RED_MAX
    features.append(float(np.sum(red_omits > theoretical_avg) / RED_MAX))

    features.append(float(np.std(blue_omits) / n))
    features.append(float(np.std(red_omits) / n))

    span = prev[-1] - prev[0]
    features.append(span / RED_MAX)
    features.append(_ac_value(prev) / (RED_MAX - RED_COUNT))

    return np.array(features, dtype=np.float32)


def _ac_value(reds: list[int]) -> int:
    diffs = {b - a for a, b in combinations(reds, 2)}
    return len(diffs) - (RED_COUNT - 1)


def detect_constant_features(X: np.ndarray, eps: float = 1e-12) -> list[int]:
    """自动识别训练集中的恒定特征列"""
    if X.size == 0:
        return []
    spread = X.max(axis=0) - X.min(axis=0)
    return [int(i) for i in np.where(spread <= eps)[0]]


def bin_stats(X: np.ndarray, bins: int = FEATURE_BINS) -> list[dict]:
    """输出每个特征的分箱覆盖率与饱和率（末箱占比）"""
    if X.size == 0:
        return []
    n = X.shape[0]
    out = []
    for f in range(X.shape[1]):
        col = X[:, f]
        idx = np.clip(np.floor(col * bins).astype(int), 0, bins - 1)
        hist = np.bincount(idx, minlength=bins)
        out.append({
            "feature": f,
            "min": float(col.min()),
            "max": float(col.max()),
            "coverage": float((hist > 0).mean()),
            "saturation": float(hist[-1] / n),
        })
    return out
