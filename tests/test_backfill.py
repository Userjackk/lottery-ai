import numpy as np

import ssq.db as dbmod
from ssq import review


def test_backfill_marks_source(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "t.db")
    dbmod.init_db()
    draws = [{"draw_no": f"202614{i}", "date": "2026-12-22",
              "red1": 1, "red2": 2, "red3": 3, "red4": 4, "red5": 5, "red6": 6, "blue": 7}
             for i in (1, 2, 3)]
    fake = {"baseline": (np.full(33, 1 / 33), np.full(16, 1 / 16))}
    import ssq.review as rev

    monkeypatch.setattr(rev, "_backtest_probs", lambda d, i: fake)
    count = rev.backfill(draws, n=1)
    assert count == 1
    rows = rev.get_prediction_rows()
    assert rows[0]["source"] == "backfill"
    assert rows[0]["review"] is not None
    # backfill 行不进入正式统计
    out = rev.aggregate_stats(rows)
    assert out["periods"] == 0
