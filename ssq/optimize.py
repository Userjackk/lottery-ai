"""候选融合权重的滚动前进回测评估与显著性守门"""
import json
import os
import tempfile
from datetime import datetime

import numpy as np

from . import db
from .models.ensemble import EnsembleModel
from .tuning import load_tuning, resolve_weights, write_tuning
from .config import MODEL_VERSION, FEATURE_VERSION, FUSION_CONFIG_VERSION

GATE_P = 0.05
RED_TOP = 6

# 候选配置：名称 -> (红球权重, 蓝球权重)。XGB 蓝球恒为 0（历史实证最差）。
CANDIDATES = [
    ("no_lstm", {"baseline": 0.25, "xgboost": 0.45, "lstm": 0.0},
     {"baseline": 0.5, "xgboost": 0.0, "lstm": 0.5}),
    ("xgb_heavy", {"baseline": 0.2, "xgboost": 0.6, "lstm": 0.2},
     {"baseline": 0.5, "xgboost": 0.0, "lstm": 0.5}),
    ("baseline_heavy", {"baseline": 0.5, "xgboost": 0.3, "lstm": 0.2},
     {"baseline": 1.0, "xgboost": 0.0, "lstm": 0.0}),
]

# 多重比较校正：每个候选在红/蓝两维各做一次检验
GATE_ALPHA = GATE_P / (len(CANDIDATES) * 2)


def sign_permutation_pvalue(diffs, n_perm: int = 100000, seed: int = 42) -> float:
    """单侧符号置换检验：P(置换均值 >= 观测均值)"""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return 1.0
    observed = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    perm_means = (signs * d).mean(axis=1)
    return (int((perm_means >= observed).sum()) + 1) / (n_perm + 1)


def _judge(base, cand):
    diffs = [c - b for b, c in zip(base, cand)]
    if not diffs:
        return None
    mean = sum(diffs) / len(diffs)
    if mean <= 0:
        return None
    p = sign_permutation_pvalue(diffs)
    if p >= GATE_ALPHA:
        return None
    return {"effect": round(mean, 4), "p": round(p, 4)}


def gate_dimension(incumbent: tuple, candidate: tuple) -> dict:
    """逐维度判断候选是否显著优于 incumbent；不通过返回 None"""
    return {"red": _judge(incumbent[0], candidate[0]),
            "blue": _judge(incumbent[1], candidate[1])}


def fuse_model_probs(probs_t, mask_t, weights) -> np.ndarray:
    """单期融合：逐模型按自身概率和归一化后加权，与 EnsembleModel.combine 同语义"""
    vals = np.where(mask_t[:, None], probs_t, 0.0)
    totals = vals.sum(axis=1, keepdims=True)
    norm = vals / np.clip(totals, 1e-10, None)
    fused = (weights[:, None] * norm).sum(axis=0)
    s = fused.sum()
    return fused / s if s > 0 else fused


def score_weights(names, red, red_mask, blue, blue_mask,
                  actual_red, actual_blue, red_w, blue_w, lo=0, hi=None):
    """在回测 dump 的指定时间段上按给定权重逐期评分，返回 (红命中列表, 蓝命中列表)"""
    rw = np.array([red_w.get(n, 0.0) for n in names])
    bw = np.array([blue_w.get(n, 0.0) for n in names])
    hi = len(actual_red) if hi is None else hi

    red_hits, blue_hits = [], []
    for t in range(lo, hi):
        p = fuse_model_probs(red[t], red_mask[t] & (rw > 0), rw)
        # 并列时按号码升序，与生产取注/复盘同口径
        top6 = np.lexsort((np.arange(p.size), -p))[:RED_TOP]
        red_hits.append(int(actual_red[t][top6].astype(bool).sum()))

        pb = fuse_model_probs(blue[t], blue_mask[t] & (bw > 0), bw)
        pred = int(np.argmax(pb)) + 1
        blue_hits.append(1 if pred == actual_blue[t] else 0)
    return red_hits, blue_hits


def run(window: int = 150, apply: bool = False) -> dict:
    """滚动回测生成概率 dump，评估候选，过守门才采纳"""
    from backtest import walk_forward_backtest
    from tune_weights import load_probs

    draws = db.get_all_draws()
    if len(draws) < 150:
        raise RuntimeError("数据不足（需至少150期），无法回测")
    start = max(100, len(draws) - window)

    tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    tmp.close()
    try:
        walk_forward_backtest(draws, start=start, dump_path=tmp.name, include_lstm=True)
        names, red, rm, blue, bm, ar, ab = load_probs(tmp.name)
    finally:
        os.unlink(tmp.name)

    from .significance import paired_comparison, hypergeometric_pvalue, binomial_pvalue, bonferroni

    defaults = EnsembleModel()
    inc_red, inc_blue = resolve_weights(None, load_tuning())
    inc_red = inc_red or defaults.weights
    inc_blue = inc_blue or defaults.blue_weights

    # 独立时间段：前 70% 选权重，后 30%（至少 20 期）确认；同一批样本不既选权重又作最终证明
    n = len(ar)
    n_val = max(20, int(n * 0.3)) if n >= 60 else n // 2
    n_sel = n - n_val
    if n_sel < 20 or n_val < 10:
        raise RuntimeError(f"回测样本不足以切分选择/验证集: n={n}")
    inc_sel = score_weights(names, red, rm, blue, bm, ar, ab, inc_red, inc_blue, 0, n_sel)
    inc_val = score_weights(names, red, rm, blue, bm, ar, ab, inc_red, inc_blue, n_sel, n)
    VAL_ALPHA = 0.025

    results = []
    best_red = best_blue = None
    for label, rw, bw in CANDIDATES:
        scores = score_weights(names, red, rm, blue, bm, ar, ab, rw, bw, 0, n_sel)
        gate = gate_dimension(inc_sel, scores)
        val_scores = score_weights(names, red, rm, blue, bm, ar, ab, rw, bw, n_sel, n)
        red_val = paired_comparison([c - b for b, c in zip(inc_val[0], val_scores[0])])
        blue_val = paired_comparison([c - b for b, c in zip(inc_val[1], val_scores[1])])
        red_passed = bool(gate["red"] and red_val["mean_diff"] > 0 and red_val["p_value"] < VAL_ALPHA)
        blue_passed = bool(gate["blue"] and blue_val["mean_diff"] > 0 and blue_val["p_value"] < VAL_ALPHA)
        # 相对随机基准的独立结论（验证集）
        red_rand_p = hypergeometric_pvalue(len(val_scores[0]), int(sum(val_scores[0])))
        blue_rand_p = binomial_pvalue(len(val_scores[1]), int(sum(val_scores[1])))
        entry = {
            "candidate": label, "gate": gate, "weights": {"red": rw, "blue": bw},
            "validation": {
                "red": {**red_val, "passed": red_passed},
                "blue": {**blue_val, "passed": blue_passed},
            },
            "vs_random": {
                "red_p_adjusted": bonferroni(red_rand_p, 2),
                "blue_p_adjusted": bonferroni(blue_rand_p, 2),
                "red_better": bonferroni(red_rand_p, 2) < 0.05,
                "blue_better": bonferroni(blue_rand_p, 2) < 0.05,
            },
        }
        results.append(entry)
        if red_passed and (best_red is None or red_val["mean_diff"] > best_red[0]["validation"]["red"]["mean_diff"]):
            best_red = (entry, rw)
        if blue_passed and (best_blue is None or blue_val["mean_diff"] > best_blue[0]["validation"]["blue"]["mean_diff"]):
            best_blue = (entry, bw)

    adopted = None
    if best_red or best_blue:
        adopted = {
            "red": best_red[1] if best_red else inc_red,
            "blue": best_blue[1] if best_blue else inc_blue,
            "adopted_at": datetime.now().isoformat(timespec="seconds"),
            "window": window,
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "fusion_config_version": f"{FUSION_CONFIG_VERSION}+{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "selection_periods": n_sel,
            "validation_periods": n_val,
            "seed": 42,
            "n_perm": 100000,
            "red_gate": best_red[0]["gate"]["red"] if best_red else None,
            "blue_gate": best_blue[0]["gate"]["blue"] if best_blue else None,
            "red_validation": best_red[0]["validation"]["red"] if best_red else None,
            "blue_validation": best_blue[0]["validation"]["blue"] if best_blue else None,
        }

    with db.get_conn() as conn:
        conn.execute(
            "INSERT INTO optimization_runs (created_at, window, candidates, adopted) "
            "VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), window,
             json.dumps(results, ensure_ascii=False),
             json.dumps(adopted, ensure_ascii=False)),
        )

    if apply and adopted:
        write_tuning(adopted)

    return {"window": window, "results": results, "adopted": adopted}


def format_report(report: dict) -> str:
    lines = [f"候选评估（窗口 {report['window']} 期，配对符号置换检验，Bonferroni 校正后 p<{GATE_ALPHA:.4f}）",
             "  候选            红球效应   红p     蓝球效应   蓝p"]
    for r in report["results"]:
        g = r["gate"]
        red = g["red"]
        blue = g["blue"]
        lines.append(
            f"  {r['candidate']:14s} "
            f"{red['effect'] if red else '—':>8} {red['p'] if red else '—':>7} "
            f"{blue['effect'] if blue else '—':>8} {blue['p'] if blue else '—':>7}"
        )
    if report["adopted"]:
        a = report["adopted"]
        lines.append("  结论: 采纳")
        lines.append(f"    红球权重 {a['red']}")
        lines.append(f"    蓝球权重 {a['blue']}")
    else:
        lines.append("  结论: 无改进，不采纳（所有候选均未通过显著性守门）")
    return "\n".join(lines)
