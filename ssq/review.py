"""预测台账读写与开奖复盘归因"""
import json
from datetime import datetime

import numpy as np

from . import db
from .config import RED_COUNT

TOP_CUT = RED_COUNT          # TOP6 切线
COLD_RANK = 12               # rank>12 且开出记「冷门」


def number_ranks(probs) -> list[int]:
    """每个号码的概率名次（1 最好）；并列共享名次"""
    p = np.asarray(probs, dtype=float)
    if p.size == 0:
        return []
    return [1 + int((p > p[i]).sum()) for i in range(p.size)]


def evaluate_pick(red, blue, actual_red: set[int], actual_blue: int) -> dict:
    """按 TOP6 切线统计命中与归因（开奖号码统一转数字）"""
    red = np.asarray(red, dtype=float)
    blue = np.asarray(blue, dtype=float)
    actual_red = {int(n) for n in actual_red}
    actual_blue = int(actual_blue)

    if red.size:
        red_ranks = number_ranks(red)
        # 并列时按号码升序确定 TOP6，保证可复现
        order = sorted(range(red.size), key=lambda i: (-red[i], i))
        top6 = sorted(int(i) + 1 for i in order[:TOP_CUT])
        ranks_by_num = {n: red_ranks[n - 1] for n in range(1, red.size + 1)}
    else:
        top6, ranks_by_num = [], {}

    actual_ranks = {str(n): ranks_by_num.get(n, 0) for n in sorted(actual_red)}
    hits = sorted(actual_red & set(top6))

    if blue.size:
        blue_ranks = number_ranks(blue)
        pred_blue = int(np.argmax(blue)) + 1
        # 归因看的是「实际开出蓝球排第几」，不是预测蓝球（恒为第1）
        blue_rank = (blue_ranks[int(actual_blue) - 1]
                     if 1 <= int(actual_blue) <= blue.size else 0)
    else:
        pred_blue, blue_rank = None, 0

    return {
        "top6_red": top6,
        "red_hits": len(hits),
        "actual_red_ranks": actual_ranks,
        "blue": pred_blue,
        "blue_hit": pred_blue == actual_blue,
        "blue_rank": blue_rank,
        "missed_above_cut": sorted(n for n in actual_red if ranks_by_num.get(n, 0) > TOP_CUT),
        "missed_below_cut": sorted(set(top6) - actual_red),
        "unexpected_hits": sorted(n for n in actual_red if ranks_by_num.get(n, 0) > COLD_RANK),
    }


def normalize_actual(draw: dict) -> tuple[set[int], int]:
    """开奖号码入口统一转数字并校验合法性与重复号码"""
    reds = [int(draw[f"red{i}"]) for i in range(1, RED_COUNT + 1)]
    blue = int(draw["blue"])
    if len(set(reds)) != RED_COUNT or any(not (1 <= r <= 33) for r in reds):
        raise ValueError(f"开奖红球非法（重复或越界）: {draw.get('draw_no')}")
    if not (1 <= blue <= 16):
        raise ValueError(f"开奖蓝球非法: {draw.get('draw_no')}")
    return set(reds), blue


def _actual(draw: dict) -> tuple[set[int], int]:
    return normalize_actual(draw)


def _valid_prob_vector(value, length: int):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)) or arr.sum() <= 0:
        return None
    return arr


def _ranks_of(fused_red, numbers) -> dict:
    ranks = number_ranks(fused_red)
    return {str(n): ranks[int(n) - 1] for n in numbers if 0 < int(n) <= len(ranks)}


def build_review(record: dict, draw: dict) -> dict:
    """把一行台账与开奖记录合成为复盘 JSON

    - 缺少有效 fused 的概率记录标记为 fused_valid=False，不计入有效样本
    - pick.red_hits 统一为数字类型
    """
    actual_red, actual_blue = _actual(draw)
    models = json.loads(record["models"])
    try:
        fused_raw = json.loads(record["fused"]) if record.get("fused") else None
    except (ValueError, TypeError):
        fused_raw = None
    recs = json.loads(record["recommendations"]) if record.get("recommendations") else []

    fused_valid = bool(
        fused_raw
        and _valid_prob_vector(fused_raw.get("red"), 33) is not None
        and _valid_prob_vector(fused_raw.get("blue"), 16) is not None
    )
    fused_eval = (evaluate_pick(fused_raw["red"], fused_raw["blue"], actual_red, actual_blue)
                  if fused_valid else None)

    model_evals = {}
    if isinstance(models, dict):
        for name, p in models.items():
            if not isinstance(p, dict):
                continue
            if (_valid_prob_vector(p.get("red"), 33) is None
                    or _valid_prob_vector(p.get("blue"), 16) is None):
                continue
            model_evals[name] = evaluate_pick(p["red"], p["blue"], actual_red, actual_blue)

    pick = None
    if recs:
        first = recs[0]
        pred_red = {int(n) for n in first.get("red", [])}
        pick = {
            "style": first.get("style"),
            "red_hits": int(len(pred_red & actual_red)),
            "blue_hit": int(first.get("blue")) == actual_blue,
            "actual_red_ranks": _ranks_of(fused_raw["red"], actual_red) if fused_valid else {},
            "blue_rank": fused_eval["blue_rank"] if fused_valid else 0,
        }

    return {
        "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        "actual": {"red": sorted(actual_red), "blue": actual_blue},
        "fused": fused_eval,
        "fused_valid": fused_valid,
        "models": model_evals,
        "pick": pick,
    }


def save_prediction(draw_no: str, source: str, config: dict, detail: dict,
                    meta: dict | None = None) -> int:
    """保存/更新唯一单注预测台账：同一 draw_no+source 只保留一条记录（一一对应）"""
    meta = meta or {}
    config = config or {}
    recs = detail.get("recommendations") or []
    if len(recs) != 1:
        raise ValueError(f"每期只能保存一注预测，实际 {len(recs)} 注")
    created_at = datetime.now().isoformat(timespec="seconds")
    model_version = meta.get("model_version") or config.get("model_version")
    feature_version = meta.get("feature_version") or config.get("feature_version")
    fusion_config_version = meta.get("fusion_config_version") or config.get("fusion_config_version")
    run_id = meta.get("run_id") or config.get("run_id")
    with db.get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM predictions WHERE draw_no = ? AND source = ? ORDER BY id DESC LIMIT 1",
            (draw_no, source),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE predictions SET created_at = ?, config = ?, models = ?, fused = ?, "
                "recommendations = ?, review = NULL, model_version = ?, feature_version = ?, "
                "fusion_config_version = ?, run_id = ? WHERE id = ?",
                (
                    created_at,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(detail["models"]),
                    json.dumps(detail["fused"]),
                    json.dumps(recs, ensure_ascii=False),
                    model_version, feature_version, fusion_config_version, run_id,
                    existing["id"],
                ),
            )
            return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO predictions (draw_no, created_at, source, config, models, fused, "
            "recommendations, model_version, feature_version, fusion_config_version, run_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                draw_no,
                created_at,
                source,
                json.dumps(config, ensure_ascii=False),
                json.dumps(detail["models"]),
                json.dumps(detail["fused"]),
                json.dumps(recs, ensure_ascii=False),
                model_version, feature_version, fusion_config_version, run_id,
            ),
        )
        return cur.lastrowid


def get_unreviewed_predictions() -> list[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE review IS NULL ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def save_review(pred_id: int, review) -> None:
    text = review if isinstance(review, str) else json.dumps(review, ensure_ascii=False)
    with db.get_conn() as conn:
        conn.execute("UPDATE predictions SET review = ? WHERE id = ?", (text, pred_id))


def get_prediction_rows(limit: int = 500) -> list[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def review_pending(draws: list[dict]) -> int:
    """对已有开奖结果的台账行计算复盘，返回复盘行数"""
    by_no = {d["draw_no"]: d for d in draws}
    reviewed = 0
    for row in get_unreviewed_predictions():
        draw = by_no.get(row["draw_no"])
        if not draw:
            continue
        try:
            review = build_review(row, draw)
        except ValueError:
            # 开奖号码非法（重复/越界）不生成复盘，避免污染统计
            continue
        save_review(row["id"], review)
        reviewed += 1
    return reviewed


def aggregate_stats(rows: list[dict], include_backfill: bool = False,
                    since: str | None = None, model: str = "fused",
                    paired_perm: int = 2000) -> dict:
    """按期去重的汇总统计与相对随机/基线的显著性检验

    - 缺少有效 fused 的复盘不计入有效样本（标记 missing_fused）
    - 红蓝主要终点 Bonferroni 校正（×2）
    - 报告均值、随机期望、效应量、置信区间、校正 p 值
    - 报告 GBDT vs baseline 逐期配对差值
    """
    from .significance import (
        hypergeometric_pvalue, binomial_pvalue, permutation_pvalue,
        bonferroni, mean_ci, paired_comparison, RED_RANDOM_MEAN, BLUE_RANDOM_HIT,
    )

    parsed = []
    for r in rows:
        if not r.get("review"):
            continue
        if not include_backfill and r.get("source") != "live":
            continue
        if since and r["draw_no"] < since:
            continue
        parsed.append((r, json.loads(r["review"])))

    latest = {}
    for r, rev in parsed:
        kept = latest.get(r["draw_no"])
        if kept is None or r["id"] > kept[0]["id"]:
            latest[r["draw_no"]] = (r, rev)
    chosen = [latest[k] for k in sorted(latest)]

    red_hits, blue_hits, pred_sets, actual_sets = [], [], [], []
    missing_fused = 0
    for _, rev in chosen:
        part = rev.get("fused") if model == "fused" else (rev.get("models") or {}).get(model)
        if part is None or rev.get("fused_valid") is False:
            missing_fused += 1
            continue
        try:
            hits = int(part["red_hits"])
        except (KeyError, TypeError, ValueError):
            missing_fused += 1
            continue
        red_hits.append(hits)
        blue_hits.append(1 if part.get("blue_hit") else 0)
        actual = rev.get("actual", {}).get("red") or []
        if actual and part.get("top6_red"):
            pred_sets.append({int(n) for n in part["top6_red"]})
            actual_sets.append({int(n) for n in actual})

    periods = len(red_hits)
    total_red = sum(red_hits)
    total_blue = sum(blue_hits)
    red_p = hypergeometric_pvalue(periods, total_red) if periods else 1.0
    blue_p = binomial_pvalue(periods, total_blue) if periods else 1.0
    red_p_adj = bonferroni(red_p, 2)
    blue_p_adj = bonferroni(blue_p, 2)
    perm_p = (permutation_pvalue(pred_sets, actual_sets, n_perm=5000, seed=42)
              if pred_sets else 1.0)
    red_ci = mean_ci(red_hits)
    blue_ci = mean_ci(blue_hits)

    models = {}
    for _, rev in chosen:
        for name, part in (rev.get("models") or {}).items():
            if not isinstance(part, dict) or part.get("red_hits") is None:
                continue
            m = models.setdefault(name, {"periods": 0, "red_total": 0, "blue_hits": 0})
            m["periods"] += 1
            m["red_total"] += int(part["red_hits"])
            m["blue_hits"] += 1 if part.get("blue_hit") else 0
    for m in models.values():
        m["avg_red"] = round(m["red_total"] / m["periods"], 3) if m["periods"] else 0.0
        m["blue_rate"] = round(m["blue_hits"] / m["periods"] * 100, 1) if m["periods"] else 0.0

    # GBDT（xgboost/gbdt）与 baseline 逐期配对比较
    paired = None
    gbdt_name = next((n for n in ("xgboost", "gbdt") if n in models), None)
    if gbdt_name and "baseline" in models:
        red_diffs, blue_diffs = [], []
        for _, rev in chosen:
            mm = rev.get("models") or {}
            g, b = mm.get(gbdt_name), mm.get("baseline")
            if not g or not b:
                continue
            red_diffs.append(int(g["red_hits"]) - int(b["red_hits"]))
            blue_diffs.append((1 if g.get("blue_hit") else 0) - (1 if b.get("blue_hit") else 0))
        if red_diffs:
            paired = {
                "gbdt_model": gbdt_name,
                "periods": len(red_diffs),
                "red": paired_comparison(red_diffs, n_perm=paired_perm, seed=42),
                "blue": paired_comparison(blue_diffs, n_perm=paired_perm, seed=42),
            }

    insufficient = periods < 30
    if insufficient:
        verdict = f"样本不足（{periods} 期），不作结论"
    elif red_p_adj < 0.05 or blue_p_adj < 0.05:
        verdict = f"校正后显著优于随机（红校正 p={red_p_adj:.4f}，蓝校正 p={blue_p_adj:.4f}）"
    else:
        verdict = f"未发现显著证据优于随机（红校正 p={red_p_adj:.4f}，蓝校正 p={blue_p_adj:.4f}）"

    dist = {}
    for h in red_hits:
        dist[str(h)] = dist.get(str(h), 0) + 1

    avg_red = total_red / periods if periods else 0.0
    blue_rate = total_blue / periods * 100 if periods else 0.0
    joint_hits = sum(1 for r, b in zip(red_hits, blue_hits) if r > 0 and b == 1)
    any_red_hits = sum(1 for r in red_hits if r > 0)
    blue_dist = {"0": len(blue_hits) - total_blue, "1": total_blue}
    return {
        "periods": periods,
        "raw_rows": len(parsed),
        "missing_fused": missing_fused,
        "bet_rule": "top6_red_top1_blue_single_bet",
        "single_bet": {
            "periods": periods,
            "avg_red_hits": round(avg_red, 3),
            "blue_hit_rate": round(blue_rate, 1),
            "avg_total_hits": round(((total_red + total_blue) / periods) if periods else 0.0, 3),
            "any_red_hit_rate": round((any_red_hits / periods) if periods else 0.0, 3),
            "joint_hit_rate": round((joint_hits / periods) if periods else 0.0, 3),
            "red_hit_dist": dict(sorted(dist.items(), key=lambda x: int(x[0]))),
            "blue_hit_dist": blue_dist,
            "red_gain_vs_random": round(avg_red - RED_RANDOM_MEAN, 3),
            "blue_gain_vs_random": round(blue_rate - BLUE_RANDOM_HIT * 100, 1),
        },
        "avg_red": round(avg_red, 3),
        "red_expected": round(RED_RANDOM_MEAN, 3),
        "red_effect": round(avg_red - RED_RANDOM_MEAN, 3),
        "red_ci95": [round(red_ci["low"], 3), round(red_ci["high"], 3)],
        "red_dist": dict(sorted(dist.items(), key=lambda x: int(x[0]))),
        "blue_rate": round(blue_rate, 1),
        "blue_expected": round(BLUE_RANDOM_HIT * 100, 1),
        "blue_effect": round(blue_rate - BLUE_RANDOM_HIT * 100, 1),
        "blue_ci95": [round(blue_ci["low"] * 100, 1), round(blue_ci["high"] * 100, 1)],
        "red_p": red_p,
        "blue_p": blue_p,
        "red_p_adjusted": red_p_adj,
        "blue_p_adjusted": blue_p_adj,
        "perm_p": perm_p,
        "models": models,
        "paired_vs_baseline": paired,
        "insufficient": insufficient,
        "verdict": verdict,
    }


def format_stats(out: dict, model: str = "fused") -> str:
    lines = [
        "=" * 47,
        "  预测复盘统计",
        "=" * 47,
        f"  期数: {out['periods']}（原始台账行 {out['raw_rows']}，缺失 fused {out.get('missing_fused', 0)}）",
        f"  统计口径: {model}",
        f"  红球平均命中: {out['avg_red']:.2f}/6（随机 {out['red_expected']:.2f}，效应 {out['red_effect']:+.2f}，CI95 {out['red_ci95']}）",
        f"  红球分布: {out['red_dist']}",
        f"  蓝球命中率: {out['blue_rate']:.1f}%（随机 {out['blue_expected']:.1f}%，效应 {out['blue_effect']:+.1f}%，CI95 {out['blue_ci95']}）",
        f"  显著性（Bonferroni 校正）: 红校正 p={out['red_p_adjusted']:.4f}  蓝校正 p={out['blue_p_adjusted']:.4f}  置换 p={out['perm_p']:.4f}",
    ]
    if out.get("paired_vs_baseline"):
        pv = out["paired_vs_baseline"]
        lines.append(
            f"  GBDT vs baseline 配对（{pv['periods']} 期）: "
            f"红 差值 {pv['red']['mean_diff']:+.3f}（校正 p={pv['red']['p_value_adjusted']:.4f}）"
            f" 蓝 差值 {pv['blue']['mean_diff']:+.3f}（校正 p={pv['blue']['p_value_adjusted']:.4f}）"
        )
    if out.get("models"):
        lines.append("  各模型:")
        for name, m in out["models"].items():
            lines.append(f"    {name:10s} 红 {m['avg_red']:.2f}/6  蓝 {m['blue_rate']:.1f}%（{m['periods']} 期）")
    lines.append(f"  结论: {out['verdict']}")
    return "\n".join(lines)


def _backtest_probs(draws: list[dict], i: int) -> dict:
    from backtest import _predict_probs
    return _predict_probs(draws, i, include_lstm=True)


def backfill(draws: list[dict], n: int = 5) -> int:
    """用滚动前进回测生成最近 n 期的验收台账（source=backfill）"""
    from .models.ensemble import EnsembleModel

    ens = EnsembleModel()
    saved = 0
    for i in range(max(0, len(draws) - n), len(draws)):
        probs = _backtest_probs(draws, i)
        red, blue = ens.combine(probs)
        recs = ens.generate_recommendations(red, blue)
        recs[0].setdefault("style", "唯一单注")
        detail = {
            "models": {name: {"red": [float(x) for x in r], "blue": [float(x) for x in b]}
                       for name, (r, b) in probs.items()},
            "fused": {"red": [float(x) for x in red], "blue": [float(x) for x in blue]},
            "recommendations": recs,
        }
        save_prediction(draws[i]["draw_no"], "backfill", {"window_index": i}, detail)
        saved += 1
    review_pending(draws)
    return saved


def format_reviews(rows: list[dict], limit: int = 10) -> str:
    if not rows:
        return "暂无预测台账，请先运行: python main.py predict"
    lines = []
    for r in rows[:limit]:
        if not r.get("review"):
            lines.append(f"  第{r['draw_no']}期 [{r['source']}] 待开奖")
            continue
        rev = json.loads(r["review"])
        fused = rev["fused"]
        actual = rev["actual"]
        models = " ".join(
            f"{name} {p['red_hits']}/6"
            for name, p in (rev.get("models") or {}).items()
        )
        missed = ",".join(str(n) for n in fused["missed_above_cut"]) or "无"
        lines.append(
            f"  第{r['draw_no']}期 [{r['source']}] 实际 红{' '.join(f'{n:02d}' for n in actual['red'])}"
            f" 蓝{actual['blue']:02d} | 融合 {fused['red_hits']}/6 蓝"
            f"{'中' if fused['blue_hit'] else '未中'}（第{fused['blue_rank']}顺位）"
        )
        lines.append(f"    切线上方遗漏: {missed} | 模型: {models}")
    return "\n".join(lines)
