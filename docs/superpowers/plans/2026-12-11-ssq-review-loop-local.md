# 双色球复盘闭环（本地 AICP）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 本地每次预测落台账，开奖后自动复盘名次与命中，并基于滚动前进回测做守门式权重调优。

**Architecture:** 在 `ssq/` 新增 `review.py`（台账读写、名次归因、统计）、`tuning.py`（权重优先级）、`optimize.py`（候选评估与守门）；`db.py` 加表与查询；`main.py` 加 `review`/`stats`/`optimize` 命令。预测只出一注（融合 TOP6 + 蓝球 argmax），`--count>1` 仅展示。

**Tech Stack:** Python 3.11+、SQLite、numpy、scipy、click、pytest。

**Spec:** `docs/superpowers/specs/2026-12-11-ssq-review-loop-design.md`

## Global Constraints

- 预测只出一注：融合概率红球 TOP6 + 蓝球概率最高者。`--count>1` 额外注只展示，不进 stats 与守门。
- 名次公式固定：`rank(n) = 1 + count{ m : p[m] > p[n] }`（并列共享名次）。
- 归类阈值固定：TOP6 切线；`rank>12` 且开出记「冷门」。
- `source='backfill'` 的行不进 stats 与优化评估。
- stats 按期去重：同一 `draw_no` 只取最新一行 `source='live'`。
- 守门判据固定：候选与 incumbent 逐期配对，某一维度平均命中差 > 0 且符号置换检验 `p < 0.05` 才采纳；按维度分别采纳。
- 权重优先级：`predict --weights` > `data/tuning.json` > 内置默认。
- 所有新增 DB 操作用 `ssq/db.py::get_conn`，建表幂等。

## Review Focus

- 同一目标期多次运行 `predict`：stats 必须按期去重，否则显著性检验失效 → Task 4 测试。
- 年末最后一期：目标期号必须跨年为 `YYYY001`，否则台账永远待复盘 → Task 1 测试。
- 复盘时某模型不可用：该模型字段写 `null`，不得用其他期概率顶替 → Task 2 测试。
- 样本量小：stats 结论必须标注「样本不足」，禁止给出「显著」 → Task 4 测试。
- `backfill` 混入统计：必须排除，且台账里可见来源 → Task 5 测试。
- 名次并列：`0.01/0.01` 两个号共享同一名次，不得因排序抖动产生不同名次 → Task 2 测试。

---

### Task 1: 跨年期号推断

**Files:**
- Modify: `ssq/db.py`（`get_next_draw_number` 区域，约 103-111 行）
- Test: `tests/test_draw_number.py`（新建）

**Interfaces:**
- Produces: `ssq.db.next_draw_number(latest_no: str, latest_date: str) -> str`；`get_next_draw_number() -> str` 改为读最新一行的 `date`。

- [ ] **Step 1: 写失败测试**

```python
from ssq.db import next_draw_number


def test_next_draw_same_year():
    # 2026-12-27 是周日，下一期周二 12-29，同年序号 +1
    assert next_draw_number("2026150", "2026-12-27") == "2026151"


def test_next_draw_cross_year():
    # 2026-12-31 是周四，下一期周日 2027-01-03 → 新年第一期
    assert next_draw_number("2026151", "2026-12-31") == "2027001"


def test_next_draw_first_of_new_year():
    # 2027-01-03 是周日，下一期周二 01-05
    assert next_draw_number("2027001", "2027-01-03") == "2027002"


def test_next_draw_invalid_date_falls_back():
    assert next_draw_number("2026150", "") == "2026151"
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_draw_number.py -v`
Expected: FAIL（`ImportError: cannot import name 'next_draw_number'`）

- [ ] **Step 3: 实现**

移植 Worker 日历算法（`cf-worker/src/index.js:42-56`）：用 `datetime.strptime(latest_date, "%Y-%m-%d").replace(hour=21, minute=15)`；开奖日 `[1, 3, 6]`（周二/四/日）；`add = min(((x - weekday) % 7) or 7 for x in draw_days)`；`nxt = d + timedelta(days=add)`；若 `nxt.year != int(latest_no[:4])` 返回 `f"{nxt.year}001"`，否则 `f"{year}{seq:03d}"`。解析失败回退同年 +1。`get_next_draw_number()` 改为 `SELECT draw_no, date ... LIMIT 1` 后调用 `next_draw_number`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_draw_number.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add tests/test_draw_number.py ssq/db.py
git commit -m "feat: 期号推断支持跨年"
```

---

### Task 2: 台账表 + 复盘纯函数

**Files:**
- Modify: `ssq/db.py`（`init_db` 建表）
- Create: `ssq/review.py`
- Test: `tests/test_review.py`（新建）
- Fixture: `tests/fixtures/review-cases.json`（新建，与 Worker 共用）

**Interfaces:**
- Produces:
  - `ssq.review.number_ranks(probs: Sequence[float]) -> list[int]`（长度同 probs，1-based）
  - `ssq.review.evaluate_pick(red: Sequence[float], blue: Sequence[float], actual_red: set[int], actual_blue: int) -> dict`
  - `ssq.review.build_review(record: dict, draw: dict) -> dict`
  - DB 函数：`save_prediction(draw_no, source, config, detail) -> int`（`detail` 为 Task 3 的 `predict_detail` 结构）；`get_unreviewed_predictions() -> list[dict]`；`save_review(pred_id, review) -> None`；`get_prediction_rows(limit=500) -> list[dict]`
  - 表 `predictions`、`optimization_runs`（结构见 spec §1）

- [ ] **Step 1: 写失败测试**

```python
import json
from pathlib import Path
import numpy as np

from ssq.review import number_ranks, evaluate_pick, build_review


def _probs33(values):
    """1-based 球号 -> 概率；未列出的取 0.001"""
    p = np.full(33, 0.001)
    for num, v in values.items():
        p[num - 1] = v
    return p


def test_ranks_one_based_and_order():
    p = np.full(33, 0.01)
    p[4] = 0.99
    p[0] = 0.5
    r = number_ranks(p)
    assert r[4] == 1
    assert r[0] == 2


def test_ranks_ties_share_rank():
    p = np.full(33, 0.01)
    p[0] = p[1] = 0.9
    r = number_ranks(p)
    assert r[0] == 1 and r[1] == 1
    assert r[2] == 3


def test_evaluate_pick_attribution():
    # 28-33 为 TOP6；1-12 并列第 7；其余第 19
    values = {n: 0.90 - (n - 28) * 0.01 for n in range(28, 34)}
    values.update({n: 0.5 for n in range(1, 13)})
    red = _probs33(values)
    actual_red = {33, 32, 10, 20, 21, 5}
    out = evaluate_pick(red, np.full(16, 1 / 16), actual_red, 7)
    assert out["top6_red"] == [28, 29, 30, 31, 32, 33]
    assert out["red_hits"] == 2
    assert out["actual_red_ranks"] == {"33": 1, "32": 2, "10": 7, "20": 19, "21": 19, "5": 7}
    assert out["missed_above_cut"] == [5, 10, 20, 21]
    assert out["missed_below_cut"] == [28, 29, 30, 31]
    assert out["unexpected_hits"] == [20, 21]
    assert out["blue_hit"] is False
    assert out["blue_rank"] == 1


def test_build_review_marks_unavailable_models():
    record = {
        "draw_no": "2026150", "source": "live",
        "models": json.dumps({"baseline": {"red": list(np.full(33, 1 / 33)), "blue": list(np.full(16, 1 / 16))}}),
        "fused": json.dumps({"red": list(np.full(33, 1 / 33)), "blue": list(np.full(16, 1 / 16))}),
        "recommendations": json.dumps([{"style": "稳健型", "red": [1, 2, 3, 4, 5, 6], "blue": 1}]),
    }
    draw = {"draw_no": "2026150", "red1": 1, "red2": 2, "red3": 3, "red4": 4, "red5": 5,
            "red6": 6, "blue": 1}
    out = build_review(record, draw)
    assert out["fused"]["red_hits"] == 6
    assert "xgboost" not in out["models"]
    assert out["models"]["baseline"]["red_hits"] >= 0


def test_fixture_cases():
    import json
    from pathlib import Path
    cases = json.loads((Path(__file__).parent / "fixtures" / "review-cases.json").read_text("utf-8"))
    for case in cases:
        red = np.array(case["probs"]["red"], dtype=float)
        blue = np.array(case["probs"]["blue"], dtype=float)
        out = evaluate_pick(red, blue, set(case["actual"]["red"]), case["actual"]["blue"])
        assert out["red_hits"] == case["expected_red_hits"]
        assert out["blue_hit"] == case["expected_blue_hit"]
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_review.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现**

`ssq/db.py::init_db` 增加 spec §1 的 `predictions`、`optimization_runs` 建表语句；加 4 个查询函数。`ssq/review.py` 实现 `number_ranks`（`1 + int((p > p[i]).sum())`）、`evaluate_pick`（TOP6 取 `argsort(p)[-6:]` 后 +1 排序；`missed_above_cut` = 实际号中 rank>6；`missed_below_cut` = TOP6 中未开出；`unexpected_hits` = 实际号中 rank>12）、`build_review`（读 JSON 字段；模型缺失不补）。`tests/fixtures/review-cases.json` 写 2 个用例（结构与 Worker 侧一致：`{"probs": {"red": [...], "blue": [...]}, "actual": {"red": [...], "blue": N}, "expected_red_hits": N, "expected_blue_hit": bool}`）。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_review.py -v`
Expected: 全部 passed（fixture 对比测试在 Worker 侧文件未建前会失败；可在 Worker Task 2 建好后再跑，本步骤先实现并通过其余用例）

- [ ] **Step 5: Commit**

```bash
git add ssq/db.py ssq/review.py tests/test_review.py tests/fixtures/review-cases.json
git commit -m "feat: 预测台账表与复盘归因"
```

---

### Task 3: predict 落台账 + 单注

**Files:**
- Modify: `ssq/predictor.py`（`predict`，约 195-205 行）
- Modify: `main.py`（`predict` 命令，约 88-130 行）
- Modify: `ssq/report.py`（`format_prediction_single` 保持）
- Test: `tests/test_ledger.py`（新建）

**Interfaces:**
- Produces: `Predictor.predict_detail(n: int = 1) -> dict`，返回 `{"models": {名: {"red": [33], "blue": [16]}}, "fused": {"red": [33], "blue": [16]}, "recommendations": [{"style", "red", "blue", "confidence"}]}`；`predict()` 改为 `return self.predict_detail(n)["recommendations"]`。
- Consumes: `review.save_prediction`（Task 2）。

- [ ] **Step 1: 写失败测试**

```python
import json

import ssq.db as dbmod
from ssq import review


def _detail():
    return {
        "models": {"baseline": {"red": [0.0] * 33, "blue": [0.0] * 16}},
        "fused": {"red": [0.0] * 33, "blue": [0.0] * 16},
        "recommendations": [{"style": "稳健型", "red": [1, 2, 3, 4, 5, 6], "blue": 7,
                             "confidence": 0.0}],
    }


def test_save_and_read_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "t.db")
    dbmod.init_db()
    pid = review.save_prediction(
        draw_no="2026151", source="live",
        config={"weights": {"baseline": 0.25}, "trained_on": "2026150"},
        detail=_detail(),
    )
    rows = dbmod.get_prediction_rows()
    assert len(rows) == 1
    assert rows[0]["id"] == pid
    assert json.loads(rows[0]["recommendations"])[0]["style"] == "稳健型"
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_ledger.py -v`
Expected: FAIL（`save_prediction` 未定义）

- [ ] **Step 3: 实现**

`review.save_prediction(draw_no, source, config, detail)` 序列化四段 JSON 后插入；`main.py::predict` 在 `p.load_or_train()` 后先 `review.review_pending(draws)`，再 `detail = p.predict_detail(count)`、`click.echo(...detail["recommendations"]...)`、`review.save_prediction(get_next_draw_number(), "live", {...}, detail)`。`Predictor.predict_detail` 内部复用 `_collect_predictions` + `ensemble.combine`，把 numpy 转 `list`；`generate_recommendations` 补 `style`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_ledger.py tests/test_review.py -v`
Expected: passed

- [ ] **Step 5: Commit**

```bash
git add ssq/predictor.py main.py ssq/review.py tests/test_ledger.py
git commit -m "feat: predict 输出单注并写台账"
```

---

### Task 4: stats 汇总与显著性

**Files:**
- Modify: `ssq/review.py`（新增 `aggregate_stats`、`format_stats`）
- Modify: `main.py`（`stats` 命令）
- Test: `tests/test_stats.py`（新建）

**Interfaces:**
- Produces: `aggregate_stats(rows: list[dict], include_backfill: bool = False) -> dict`，键：`periods`、`raw_rows`、`avg_red`、`red_dist`、`blue_rate`、`red_p`、`blue_p`、`perm_p`、`models`、`insufficient`（`periods < 30`）、`verdict`。CLI：`stats [--since 期号] [--model fused|baseline|xgboost|lstm]`。
- Consumes: `ssq.significance` 三个检验；`review_pending` 之后的行。

- [ ] **Step 1: 写失败测试**

```python
import json
from ssq.review import aggregate_stats


def _row(pid, draw_no, source, review):
    return {"id": pid, "draw_no": draw_no, "source": source, "review": json.dumps(review)}


def _review(hits, blue_hit, pred=(), actual=()):
    return {"fused": {"red_hits": hits, "blue_hit": blue_hit, "top6_red": list(pred),
                      "actual_red_ranks": {}, "blue_rank": 1},
            "pick": {"red_hits": hits, "blue_hit": blue_hit},
            "models": {}}


def test_stats_dedups_same_draw_latest_live():
    rows = [_row(1, "2026150", "live", _review(1, False, [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12])),
            _row(2, "2026150", "live", _review(3, True, [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12])),
            _row(3, "2026151", "live", _review(2, False, [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]))]
    out = aggregate_stats(rows)
    assert out["periods"] == 2
    assert out["raw_rows"] == 3
    assert out["avg_red"] == 2.5


def test_stats_excludes_backfill():
    rows = [_row(1, "2026150", "backfill", _review(6, True)),
            _row(2, "2026151", "live", _review(0, False, [1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]))]
    out = aggregate_stats(rows)
    assert out["periods"] == 1
    assert out["avg_red"] == 0


def test_stats_marks_insufficient_sample():
    rows = [_row(i, str(2026150 + i), "live", _review(6, True)) for i in range(5)]
    out = aggregate_stats(rows)
    assert out["insufficient"] is True
    assert "样本不足" in out["verdict"]
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_stats.py -v`
Expected: FAIL（`aggregate_stats` 未定义）

- [ ] **Step 3: 实现**

`aggregate_stats`：过滤 `source=='live'`（`include_backfill` 时保留），按 `draw_no` 取 `id` 最大的一行；用 `review["fused"]` 的 `red_hits`/`blue_hit`/`top6_red`/实际红球（`review["fused"]["actual_red_ranks"]` 的键）计算三检验；`models` 逐模型汇总平均红球命中与蓝球命中率；`insufficient = periods < 30`，`verdict` 在样本不足时写「样本不足（N 期），不作结论」，否则按 p 值写「显著优于随机」或「在噪声范围内」。`format_stats` 输出中文报告。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_stats.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add ssq/review.py main.py tests/test_stats.py
git commit -m "feat: 复盘统计与显著性汇总"
```

---

### Task 5: review / backfill 命令

**Files:**
- Modify: `ssq/review.py`（`backfill`）
- Modify: `main.py`（`review` 命令）
- Test: `tests/test_backfill.py`（新建）

**Interfaces:**
- Produces: `review.backfill(draws: list[dict], n: int = 5) -> int`，用 `backtest._predict_probs(draws, i, include_lstm=True)` 生成 `source='backfill'` 台账并立即复盘，返回写入行数。

- [ ] **Step 1: 写失败测试**

```python
import numpy as np

import ssq.db as dbmod
from ssq import review


def test_backfill_marks_source(tmp_path, monkeypatch):
    monkeypatch.setattr(dbmod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbmod, "DB_PATH", tmp_path / "t.db")
    dbmod.init_db()
    draws = [{"draw_no": f"202614{i}", "date": "2026-12-22",
              "red1": i, "red2": 2, "red3": 3, "red4": 4, "red5": 5, "red6": 6, "blue": 7}
             for i in (1, 2, 3)]
    fake = {"baseline": (np.full(33, 1 / 33), np.full(16, 1 / 16))}
    import ssq.review as rev

    monkeypatch.setattr(rev, "_backtest_probs", lambda d, i: fake)
    count = rev.backfill(draws, n=1)
    assert count == 1
    rows = dbmod.get_prediction_rows()
    assert rows[0]["source"] == "backfill"
    assert rows[0]["review"] is not None
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_backfill.py -v`
Expected: FAIL（`backfill` 未定义）

- [ ] **Step 3: 实现**

`review._backtest_probs(draws, i)` 懒导入 `backtest._predict_probs`；`backfill` 对 `range(len(draws)-n, len(draws))` 每期生成 detail（`models` 转 list、`fused` 用 `EnsembleModel().combine`），先 `save_prediction(..., source="backfill")`，再对整批 `review_pending(draws)`。`main.py` 加 `review --last 10 --backfill 5`：先 `review_pending`，按需 `backfill`，再打印 `format_review` 最近 N 期。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_backfill.py tests/test_stats.py -v`
Expected: passed

- [ ] **Step 5: Commit**

```bash
git add ssq/review.py main.py tests/test_backfill.py
git commit -m "feat: review 命令与 backfill 验收数据"
```

---

### Task 6: 权重优先级 tuning.json

**Files:**
- Create: `ssq/tuning.py`
- Modify: `ssq/models/ensemble.py`（`__init__` 增加 `blue_weights` 参数）
- Modify: `ssq/predictor.py`（`__init__` 增加 `blue_weights`）
- Modify: `main.py`（`predict` 解析权重走 `tuning.resolve_weights`）
- Test: `tests/test_tuning.py`（新建）

**Interfaces:**
- Produces:
  - `ssq.tuning.load_tuning(path=None) -> dict | None`
  - `ssq.tuning.resolve_weights(cli_weights: dict|None, tuning: dict|None) -> tuple[dict|None, dict|None]`，返回 `(red_weights, blue_weights)`；CLI 只覆盖 red（保持现语义），`tuning["blue"]` 仅在没有 CLI 时生效。
  - `ssq.tuning.write_tuning(config: dict, path=None) -> None`

- [ ] **Step 1: 写失败测试**

```python
import json

from ssq.tuning import resolve_weights, load_tuning, write_tuning


def test_cli_beats_tuning():
    tuning = {"red": {"baseline": 0.5, "xgboost": 0.5, "lstm": 0.0},
              "blue": {"baseline": 1.0}}
    red, blue = resolve_weights({"baseline": 1.0}, tuning)
    assert red == {"baseline": 1.0}
    assert blue == {"baseline": 1.0}


def test_tuning_used_without_cli():
    tuning = {"red": {"baseline": 0.5, "xgboost": 0.5, "lstm": 0.0},
              "blue": {"baseline": 0.7, "lstm": 0.3}}
    red, blue = resolve_weights(None, tuning)
    assert red == tuning["red"]
    assert blue == tuning["blue"]


def test_missing_tuning_returns_none(tmp_path):
    assert load_tuning(tmp_path / "absent.json") is None


def test_write_then_load_roundtrip(tmp_path):
    p = tmp_path / "tuning.json"
    write_tuning({"red": {"baseline": 1.0}, "blue": {"baseline": 1.0}}, p)
    assert load_tuning(p)["red"] == {"baseline": 1.0}
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_tuning.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现**

`tuning.py` 默认路径 `DATA_DIR / "tuning.json"`；`load_tuning` 读 JSON，异常返回 `None`；`write_tuning` 写 `ensure_ascii=False, indent=2`。`EnsembleModel.__init__(self, weights=None, blue_weights=None)`；`Predictor.__init__(..., blue_weights=None)` 透传。`main.py` 把 `--weights` 解析结果与 `load_tuning()` 一起传给 `resolve_weights`，并把结果传入 `Predictor`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_tuning.py tests/test_ensemble.py -v`
Expected: passed

- [ ] **Step 5: Commit**

```bash
git add ssq/tuning.py ssq/models/ensemble.py ssq/predictor.py main.py tests/test_tuning.py
git commit -m "feat: tuning.json 权重优先级"
```

---

### Task 7: optimize 守门

**Files:**
- Create: `ssq/optimize.py`
- Modify: `main.py`（`optimize` 命令）
- Test: `tests/test_gate.py`（新建）

**Interfaces:**
- Produces:
  - `ssq.optimize.score_weights(names, red, red_mask, blue, blue_mask, actual_red, actual_blue, red_w, blue_w) -> tuple[list[int], list[int]]`（逐期红球命中数、蓝球命中 0/1）
  - `ssq.optimize.sign_permutation_pvalue(diffs: Sequence[float], n_perm: int = 10000, seed: int = 42) -> float`（单侧，P(置换均值 >= 观测均值)）
  - `ssq.optimize.run(window: int = 150, apply: bool = False) -> dict`；写 `optimization_runs`；`apply` 时 `tuning.write_tuning`。
- Consumes: `backtest.walk_forward_backtest(..., dump_path=tmp)`、`tune_weights.load_probs/_normalize`、`tuning.resolve_weights/write_tuning`。

- [ ] **Step 1: 写失败测试**

```python
import numpy as np

from ssq.optimize import sign_permutation_pvalue


def test_clear_improvement_is_significant():
    diffs = [1] * 100
    assert sign_permutation_pvalue(diffs) < 0.01


def test_noise_is_not_significant():
    rng = np.random.default_rng(0)
    diffs = rng.choice([-1, 0, 1], size=200, p=[0.34, 0.32, 0.34])
    assert sign_permutation_pvalue(diffs) > 0.05


def test_negative_effect_not_significant():
    assert sign_permutation_pvalue([-1] * 100) > 0.5


def test_gate_adopts_blue_only():
    from ssq.optimize import gate_dimension
    incumbent = ([1, 1, 1, 1, 1], [0, 0, 0, 0, 0])
    candidate = ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    out = gate_dimension(incumbent, candidate)
    assert out["red"] is None
    assert out["blue"] is not None
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_gate.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现**

`score_weights` 复用 `tune_weights._normalize` 与 `eval_rule` 的融合语义，返回逐期列表而非均值。`sign_permutation_pvalue`：`observed = mean(diffs)`；随机 `rng.choice([-1, 1], size=n)` 与 `diffs` 逐项相乘求和取均值，计数 `>= observed`。`gate_dimension`：红、蓝各算，`effect > 0 and p < 0.05` 才返回候选权重，否则 `None`，并附 `reason`。`run`：`draws = get_all_draws()`，`start = max(100, len(draws) - window)`，dump 到 `tempfile.NamedTemporaryFile(suffix=".npz")`，`include_lstm=True`；候选表（incumbent 来自 `resolve_weights(None, load_tuning())` 或默认）：
`no_lstm {"baseline":0.25,"xgboost":0.45,"lstm":0.0}`、`xgb_heavy {"baseline":0.2,"xgboost":0.6,"lstm":0.2}`、`baseline_heavy {"baseline":0.5,"xgboost":0.3,"lstm":0.2}`；蓝球候选按同名单模型组合（XGB 恒 0）。结果写 `optimization_runs`，打印候选表与结论「无改进，不采纳」或采纳的维度。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_gate.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add ssq/optimize.py main.py tests/test_gate.py
git commit -m "feat: 候选权重评估与守门"
```

---

### Task 8: 全量回归与手工验收

- [ ] **Step 1:** Run: `python -m pytest tests -q` — Expected: 全部通过
- [ ] **Step 2:** Run: `python main.py predict` — Expected: 输出一注；`python main.py review` 显示该期待复盘
- [ ] **Step 3:** Run: `python main.py review --backfill 5` — Expected: 出现 5 期 `source=backfill` 复盘；`python main.py stats` 的期数不含这 5 期
- [ ] **Step 4:** Run: `python main.py optimize --window 50`（缩短版先验证流程）— Expected: 候选表 + 守门结论，写入 `optimization_runs`
- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore: 复盘闭环本地验收"
```
