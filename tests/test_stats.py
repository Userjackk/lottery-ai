import json

from ssq.review import aggregate_stats


def _row(pid, draw_no, source, review):
    return {"id": pid, "draw_no": draw_no, "source": source,
            "review": json.dumps(review, ensure_ascii=False)}


def _review(hits, blue_hit, pred=(), actual=()):
    return {"fused": {"red_hits": hits, "blue_hit": blue_hit, "top6_red": list(pred),
                      "actual_red_ranks": {}, "blue_rank": 1},
            "pick": {"red_hits": hits, "blue_hit": blue_hit},
            "actual": {"red": list(actual), "blue": 0},
            "models": {}}


def test_stats_dedups_same_draw_latest_live():
    rows = [
        _row(1, "2026150", "live", _review(1, False)),
        _row(2, "2026150", "live", _review(3, True)),
        _row(3, "2026151", "live", _review(2, False)),
    ]
    out = aggregate_stats(rows)
    assert out["periods"] == 2
    assert out["raw_rows"] == 3
    assert out["avg_red"] == 2.5
    assert out["blue_rate"] == 50.0


def test_stats_excludes_backfill():
    rows = [
        _row(1, "2026150", "backfill", _review(6, True)),
        _row(2, "2026151", "live", _review(0, False)),
    ]
    out = aggregate_stats(rows)
    assert out["periods"] == 1
    assert out["avg_red"] == 0


def test_stats_marks_insufficient_sample():
    rows = [_row(i, str(2026150 + i), "live", _review(6, True)) for i in range(5)]
    out = aggregate_stats(rows)
    assert out["insufficient"] is True
    assert "样本不足" in out["verdict"]
    assert out["red_p"] is not None


def test_stats_since_filter():
    rows = [
        _row(1, "2026140", "live", _review(0, False)),
        _row(2, "2026150", "live", _review(6, True)),
    ]
    out = aggregate_stats(rows, since="2026150")
    assert out["periods"] == 1
    assert out["avg_red"] == 6
