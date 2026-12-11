import json

import numpy as np

import ssq.db as dbmod
import ssq.predictor as predmod
from ssq import review
from ssq.predictor import Predictor


def _detail():
    return {
        "models": {"baseline": {"red": [0.0] * 33, "blue": [0.0] * 16}},
        "fused": {"red": [0.0] * 33, "blue": [0.0] * 16},
        "recommendations": [{"style": "稳健型", "red": [1, 2, 3, 4, 5, 6], "blue": 7,
                             "confidence": 0.0}],
    }


def test_predict_detail_returns_models_and_single_pick(monkeypatch):
    p = Predictor(draws=[{"draw_no": "2026150", "date": "2026-12-27"}])
    p._trained = True
    monkeypatch.setattr(predmod, "build_next_features", lambda draws: np.zeros(1))
    monkeypatch.setattr(
        p, "_collect_predictions",
        lambda X: {"baseline": (np.full(33, 1 / 33), np.full(16, 1 / 16))},
    )
    detail = p.predict_detail(1)
    assert set(detail) == {"models", "fused", "recommendations"}
    assert "baseline" in detail["models"]
    assert len(detail["fused"]["red"]) == 33
    assert len(detail["recommendations"]) == 1
    assert detail["recommendations"][0]["style"] == "稳健型"


def test_save_and_read_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "t.db")
    dbmod.init_db()
    pid = review.save_prediction(
        draw_no="2026151", source="live",
        config={"weights": {"baseline": 0.25}, "trained_on": "2026150"},
        detail=_detail(),
    )
    rows = review.get_prediction_rows()
    assert len(rows) == 1
    assert rows[0]["id"] == pid
    assert json.loads(rows[0]["recommendations"])[0]["style"] == "稳健型"


def test_review_pending_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "t.db")
    dbmod.init_db()
    review.save_prediction(draw_no="2026151", source="live", config={},
                           detail=_detail())
    draws = [{"draw_no": "2026151", "red1": 1, "red2": 2, "red3": 3, "red4": 4,
              "red5": 5, "red6": 6, "blue": 7}]
    assert review.review_pending(draws) == 1
    assert review.review_pending(draws) == 0
    assert review.get_unreviewed_predictions() == []
