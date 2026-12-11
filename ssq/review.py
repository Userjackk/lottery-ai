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
        blue_rank = blue_ranks[pred_blue - 1]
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
