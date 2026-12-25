"""概率校准与排序质量评价（与 cf-worker/src/calibration.js 同口径）

仅 marginal_probability（每个号码出现的边际概率）可用于 Brier / LogLoss / ECE；
归一化排序分数（和为 1 的融合分数）不得传入本模块做概率校准。
"""
from datetime import datetime

import numpy as np

from .config import RED_MAX, BLUE_MAX, RED_COUNT


def _assert_marginal(probs, size, label):
    arr = np.asarray(probs, dtype=float)
    if arr.shape != (size,):
        raise ValueError(f"{label} 边际概率数组长度必须为 {size}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr > 1):
        raise ValueError(f"{label} 边际概率必须为 [0,1] 有限数值")
    return arr


def _labels(size, actual):
    y = np.zeros(size, dtype=float)
    for n in actual:
        idx = int(n) - 1
        if 0 <= idx < size:
            y[idx] = 1.0
    return y


def brier_score(probs, labels) -> float:
    p = _assert_marginal(probs, len(labels), "brier")
    y = np.asarray(labels, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(probs, labels, eps: float = 1e-12) -> float:
    p = _assert_marginal(probs, len(labels), "log_loss")
    y = np.asarray(labels, dtype=float)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(probs, labels, n_bins: int = 10) -> list[dict]:
    p = _assert_marginal(probs, len(labels), "reliability")
    y = np.asarray(labels, dtype=float)
    idx = np.clip(np.floor(p * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        out.append({
            "bin": b,
            "count": cnt,
            "mean_pred": float(p[mask].mean()) if cnt else 0.0,
            "mean_actual": float(y[mask].mean()) if cnt else 0.0,
        })
    return out


def expected_calibration_error(probs, labels, n_bins: int = 10) -> float:
    bins = reliability_bins(probs, labels, n_bins)
    total = len(labels) or 1
    return float(sum((b["count"] / total) * abs(b["mean_pred"] - b["mean_actual"]) for b in bins))


def ranking_metrics(red_probs, actual_red, blue_probs, actual_blue) -> dict:
    red = _assert_marginal(red_probs, RED_MAX, "redProbs")
    blue = _assert_marginal(blue_probs, BLUE_MAX, "blueProbs")
    order = sorted(range(RED_MAX), key=lambda i: (-red[i], i))
    top6 = set(i + 1 for i in order[:RED_COUNT])
    actual = set(int(n) for n in actual_red)
    hit6 = len(actual & top6)
    red_ranks = [1 + int((red > red[i]).sum()) for i in range(RED_MAX)]
    ranks = [red_ranks[n - 1] for n in actual if 1 <= n <= RED_MAX]
    blue_order = sorted(range(BLUE_MAX), key=lambda i: (-blue[i], i))
    blue_ranks = [1 + int((blue > blue[i]).sum()) for i in range(BLUE_MAX)]
    actual_b = int(actual_blue)
    actual_blue_rank = blue_ranks[actual_b - 1] if 1 <= actual_b <= BLUE_MAX else None
    return {
        "hit_at_6": hit6,
        "recall_at_6": hit6 / RED_COUNT,
        "mean_red_rank": float(np.mean(ranks)) if ranks else 0.0,
        "hit_at_1_blue": 1 if blue_order[0] + 1 == actual_b else 0,
        "blue_mrr": (1.0 / actual_blue_rank) if actual_blue_rank else 0.0,
    }


def calibration_from_periods(periods: list[dict], meta: dict | None = None) -> dict | None:
    """固定样本集校准与排序报告。periods: [{draw_no, actual:{red,blue}, gbdt:{red,blue}}]"""
    meta = meta or {}
    red_brier, red_ll, blue_brier, blue_ll = [], [], [], []
    red_ece, blue_ece = [], []
    all_red_p, all_red_y, all_blue_p, all_blue_y = [], [], [], []
    rankings, used = [], []
    for p in periods or []:
        if not p or not p.get("actual") or not p.get("gbdt"):
            continue
        red = _assert_marginal(p["gbdt"]["red"], RED_MAX, "red")
        blue = _assert_marginal(p["gbdt"]["blue"], BLUE_MAX, "blue")
        actual_red = [int(n) for n in p["actual"]["red"]]
        actual_blue = int(p["actual"]["blue"])
        if len(actual_red) != RED_COUNT or len(set(actual_red)) != RED_COUNT or any(not (1 <= n <= RED_MAX) for n in actual_red):
            raise ValueError(f"校准样本开奖红球非法: {p.get('draw_no')}")
        if not (1 <= actual_blue <= BLUE_MAX):
            raise ValueError(f"校准样本开奖蓝球非法: {p.get('draw_no')}")
        y_red = _labels(RED_MAX, actual_red)
        y_blue = _labels(BLUE_MAX, [actual_blue])
        red_brier.append(brier_score(red, y_red))
        red_ll.append(log_loss(red, y_red))
        blue_brier.append(brier_score(blue, y_blue))
        blue_ll.append(log_loss(blue, y_blue))
        red_ece.append(expected_calibration_error(red, y_red, 10))
        blue_ece.append(expected_calibration_error(blue, y_blue, 10))
        all_red_p.extend(red.tolist())
        all_red_y.extend(y_red.tolist())
        all_blue_p.extend(blue.tolist())
        all_blue_y.extend(y_blue.tolist())
        rankings.append(ranking_metrics(red, actual_red, blue, actual_blue))
        used.append(str(p.get("draw_no", len(used))))
    if not used:
        return None

    def _mean(vals):
        return float(np.mean(vals)) if vals else 0.0

    return {
        "model_version": meta.get("model_version"),
        "feature_version": meta.get("feature_version"),
        "periods": len(used),
        "start_draw": used[0],
        "end_draw": used[-1],
        "semantics": {
            "red": "marginal_probability: P(红球号码开出的边际概率)",
            "blue": "marginal_probability: P(蓝球号码开出的边际概率)",
            "excluded": "normalized_ranking_score 不用于 Brier/LogLoss/ECE",
        },
        "red": {
            "brier": _mean(red_brier),
            "log_loss": _mean(red_ll),
            "ece_aggregate": expected_calibration_error(all_red_p, all_red_y, 10),
            "ece_period_mean": _mean(red_ece),
        },
        "blue": {
            "brier": _mean(blue_brier),
            "log_loss": _mean(blue_ll),
            "ece_aggregate": expected_calibration_error(all_blue_p, all_blue_y, 10),
            "ece_period_mean": _mean(blue_ece),
        },
        "reliability": {
            "bins": 10,
            "red": reliability_bins(all_red_p, all_red_y, 10),
            "blue": reliability_bins(all_blue_p, all_blue_y, 10),
        },
        "ranking": {
            "hit_at_6_mean": _mean([r["hit_at_6"] for r in rankings]),
            "recall_at_6_mean": _mean([r["recall_at_6"] for r in rankings]),
            "mean_red_rank": _mean([r["mean_red_rank"] for r in rankings]),
            "hit_at_1_blue_rate": _mean([r["hit_at_1_blue"] for r in rankings]),
            "blue_mrr": _mean([r["blue_mrr"] for r in rankings]),
        },
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def calibration_from_history(history_rows: list[dict], draws_by_no: dict, meta: dict | None = None) -> dict | None:
    meta = meta or {}
    periods = []
    for h in history_rows or []:
        if h.get("source") and h["source"] != "live":
            continue
        if meta.get("model_version") and h.get("model_version") != meta["model_version"]:
            continue
        if meta.get("feature_version") and h.get("feature_version") != meta["feature_version"]:
            continue
        d = draws_by_no.get(h.get("draw_no"))
        if not d:
            continue
        if not isinstance(h.get("gbdt_red"), (list, tuple)) or not isinstance(h.get("gbdt_blue"), (list, tuple)):
            continue
        periods.append({
            "draw_no": h["draw_no"],
            "actual": {"red": [d[f"red{i}"] for i in range(1, 7)], "blue": d["blue"]},
            "gbdt": {"red": h["gbdt_red"], "blue": h["gbdt_blue"]},
        })
    periods.sort(key=lambda p: str(p["draw_no"]))
    return calibration_from_periods(periods, meta)
