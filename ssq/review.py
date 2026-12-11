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
    """按 TOP6 切线统计命中与归因"""
    red = np.asarray(red, dtype=float)
    blue = np.asarray(blue, dtype=float)
    actual_red = {int(n) for n in actual_red}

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


def _actual(draw: dict) -> tuple[set[int], int]:
    reds = {int(draw[f"red{i}"]) for i in range(1, RED_COUNT + 1)}
    return reds, int(draw["blue"])


def _ranks_of(fused_red, numbers) -> dict:
    ranks = number_ranks(fused_red)
    return {str(n): ranks[int(n) - 1] for n in numbers if 0 < int(n) <= len(ranks)}


def build_review(record: dict, draw: dict) -> dict:
    """把一行台账与开奖记录合成为复盘 JSON"""
    actual_red, actual_blue = _actual(draw)
    models = json.loads(record["models"])
    fused = json.loads(record["fused"])
    recs = json.loads(record["recommendations"])

    fused_eval = evaluate_pick(fused["red"], fused["blue"], actual_red, actual_blue)

    model_evals = {}
    for name, p in models.items():
        model_evals[name] = evaluate_pick(p["red"], p["blue"], actual_red, actual_blue)

    pick = None
    if recs:
        first = recs[0]
        pred_red = {int(n) for n in first.get("red", [])}
        pick = {
            "style": first.get("style"),
            "red_hits": len(pred_red & actual_red),
            "blue_hit": first.get("blue") == actual_blue,
            "actual_red_ranks": _ranks_of(fused["red"], actual_red),
            "blue_rank": fused_eval["blue_rank"],
        }

    return {
        "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        "actual": {"red": sorted(actual_red), "blue": actual_blue},
        "fused": fused_eval,
        "models": model_evals,
        "pick": pick,
    }


def save_prediction(draw_no: str, source: str, config: dict, detail: dict) -> int:
    with db.get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO predictions (draw_no, created_at, source, config, models, fused, "
            "recommendations) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                draw_no,
                datetime.now().isoformat(timespec="seconds"),
                source,
                json.dumps(config, ensure_ascii=False),
                json.dumps(detail["models"]),
                json.dumps(detail["fused"]),
                json.dumps(detail["recommendations"], ensure_ascii=False),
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
        save_review(row["id"], build_review(row, draw))
        reviewed += 1
    return reviewed


def aggregate_stats(rows: list[dict], include_backfill: bool = False,
                    since: str | None = None, model: str = "fused") -> dict:
    """按期去重的汇总统计与相对随机的显著性检验"""
    from .significance import hypergeometric_pvalue, binomial_pvalue, permutation_pvalue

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
    for _, rev in chosen:
        part = rev.get("fused") if model == "fused" else (rev.get("models") or {}).get(model)
        if part is None:
            continue
        red_hits.append(int(part["red_hits"]))
        blue_hits.append(1 if part["blue_hit"] else 0)
        actual = rev.get("actual", {}).get("red") or []
        if actual and part.get("top6_red"):
            pred_sets.append(set(part["top6_red"]))
            actual_sets.append(set(actual))

    periods = len(chosen)
    total_red = sum(red_hits)
    total_blue = sum(blue_hits)
    red_p = hypergeometric_pvalue(periods, total_red) if periods else 1.0
    blue_p = binomial_pvalue(periods, total_blue) if periods else 1.0
    perm_p = (permutation_pvalue(pred_sets, actual_sets, n_perm=5000, seed=42)
              if pred_sets else 1.0)

    models = {}
    for _, rev in chosen:
        for name, part in (rev.get("models") or {}).items():
            m = models.setdefault(name, {"periods": 0, "red_total": 0, "blue_hits": 0})
            m["periods"] += 1
            m["red_total"] += int(part["red_hits"])
            m["blue_hits"] += 1 if part["blue_hit"] else 0
    for m in models.values():
        m["avg_red"] = round(m["red_total"] / m["periods"], 3) if m["periods"] else 0.0
        m["blue_rate"] = round(m["blue_hits"] / m["periods"] * 100, 1) if m["periods"] else 0.0

    insufficient = periods < 30
    if insufficient:
        verdict = f"样本不足（{periods} 期），不作结论"
    elif red_p < 0.05 or blue_p < 0.05:
        verdict = f"显著优于随机（红 p={red_p:.4f}，蓝 p={blue_p:.4f}）"
    else:
        verdict = f"在噪声范围内（红 p={red_p:.4f}，蓝 p={blue_p:.4f}）"

    dist = {}
    for h in red_hits:
        dist[str(h)] = dist.get(str(h), 0) + 1

    return {
        "periods": periods,
        "raw_rows": len(parsed),
        "avg_red": round(total_red / len(red_hits), 3) if red_hits else 0.0,
        "red_dist": dict(sorted(dist.items(), key=lambda x: int(x[0]))),
        "blue_rate": round(total_blue / len(blue_hits) * 100, 1) if blue_hits else 0.0,
        "red_p": red_p,
        "blue_p": blue_p,
        "perm_p": perm_p,
        "models": models,
        "insufficient": insufficient,
        "verdict": verdict,
    }


def format_stats(out: dict, model: str = "fused") -> str:
    lines = [
        "=" * 47,
        "  预测复盘统计",
        "=" * 47,
        f"  期数: {out['periods']}（原始台账行 {out['raw_rows']}，已按期去重）",
        f"  统计口径: {model}",
        f"  红球平均命中: {out['avg_red']:.2f}/6（随机 1.09）",
        f"  红球分布: {out['red_dist']}",
        f"  蓝球命中率: {out['blue_rate']:.1f}%（随机 6.25%）",
        f"  显著性: 红 p={out['red_p']:.4f}  蓝 p={out['blue_p']:.4f}  置换 p={out['perm_p']:.4f}",
    ]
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
        recs = ens.generate_recommendations(red, blue, n_sets=1)
        recs[0].setdefault("style", "稳健型")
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
