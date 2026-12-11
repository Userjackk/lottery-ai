"""候选融合权重的滚动前进回测评估与显著性守门"""
import json
import os
import tempfile
from datetime import datetime

import numpy as np

from . import db
from .models.ensemble import EnsembleModel
from .tuning import load_tuning, resolve_weights, write_tuning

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


def sign_permutation_pvalue(diffs, n_perm: int = 10000, seed: int = 42) -> float:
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
    if p >= GATE_P:
        return None
    return {"effect": round(mean, 4), "p": round(p, 4)}


def gate_dimension(incumbent: tuple, candidate: tuple) -> dict:
    """逐维度判断候选是否显著优于 incumbent；不通过返回 None"""
    return {"red": _judge(incumbent[0], candidate[0]),
            "blue": _judge(incumbent[1], candidate[1])}


def score_weights(names, red, red_mask, blue, blue_mask,
                  actual_red, actual_blue, red_w, blue_w):
    """在回测 dump 上按给定权重逐期评分，返回 (红命中列表, 蓝命中列表)"""
    from tune_weights import _normalize

    red_n = _normalize(red, red_mask)
    blue_n = _normalize(blue, blue_mask)
    rw = np.array([red_w.get(n, 0.0) for n in names])
    bw = np.array([blue_w.get(n, 0.0) for n in names])

    red_hits, blue_hits = [], []
    for t in range(len(actual_red)):
        m = red_mask[t] & (rw > 0)
        p = (rw[:, None] * red_n[t] * m[:, None]).sum(axis=0)
        total = p.sum()
        if total <= 0:
            red_hits.append(0)
        else:
            p = p / total
            top6 = np.argsort(p)[-RED_TOP:]
            red_hits.append(int(actual_red[t][top6].astype(bool).sum()))

        mb = blue_mask[t] & (bw > 0)
        pb = (bw[:, None] * blue_n[t] * mb[:, None]).sum(axis=0)
        if pb.sum() <= 0:
            blue_hits.append(0)
        else:
            blue_hits.append(1 if int(np.argmax(pb)) + 1 == actual_blue[t] else 0)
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

    defaults = EnsembleModel()
    inc_red, inc_blue = resolve_weights(None, load_tuning())
    inc_red = inc_red or defaults.weights
    inc_blue = inc_blue or defaults.blue_weights
    inc_scores = score_weights(names, red, rm, blue, bm, ar, ab, inc_red, inc_blue)

    results = []
    best_red = best_blue = None
    for label, rw, bw in CANDIDATES:
        scores = score_weights(names, red, rm, blue, bm, ar, ab, rw, bw)
        gate = gate_dimension(inc_scores, scores)
        results.append({"candidate": label, "gate": gate, "weights": {"red": rw, "blue": bw}})
        if gate["red"] and (best_red is None or gate["red"]["effect"] > best_red[0]["gate"]["red"]["effect"]):
            best_red = (results[-1], rw)
        if gate["blue"] and (best_blue is None or gate["blue"]["effect"] > best_blue[0]["gate"]["blue"]["effect"]):
            best_blue = (results[-1], bw)

    adopted = None
    if best_red or best_blue:
        adopted = {
            "red": best_red[1] if best_red else inc_red,
            "blue": best_blue[1] if best_blue else inc_blue,
            "adopted_at": datetime.now().isoformat(timespec="seconds"),
            "window": window,
            "red_gate": best_red[0]["gate"]["red"] if best_red else None,
            "blue_gate": best_blue[0]["gate"]["blue"] if best_blue else None,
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
    lines = [f"候选评估（窗口 {report['window']} 期，配对符号置换检验，p<{GATE_P}）",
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
