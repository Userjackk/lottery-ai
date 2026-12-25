# 双色球号码热度测量 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用福彩官方奖级数据测出哪些号码组合特征与「彩民购买集中度」相关，给出效应量与置信区间，为是否改动避热选号提供证据。

**Architecture:** 新增独立数据层 `ssq/prize_data.py`（抓取并存入新表 `prize_stats`）与统计层 `ssq/heat.py`（特征提取、热度指数、OLS/HC1、BH 校正），由根目录 `heat_analysis.py` 汇总成报告。不改动现有 `predict`/`backtest`/模型链路，不新增第三方依赖。

**Tech Stack:** Python 3.10+、requests、numpy、scipy、sqlite3（全部已在 requirements.txt）

**Spec:** `docs/superpowers/specs/2026-11-26-ssq-heat-measurement-design.md`

## Global Constraints

- 不新增第三方依赖（statsmodels 已装但不在 requirements.txt，禁止使用）
- 不改现有 `draws` 表结构、不改 `ssq/scraper.py` 的 `fetch_all()` / `fetch_latest()`
- 不改 `ssq/models/ensemble.py`、`ssq/predictor.py`、`backtest.py`
- 新表名 `prize_stats`；新模块 `ssq/prize_data.py`、`ssq/heat.py`；入口 `heat_analysis.py`
- 所有实现按 TDD：先写失败测试，再实现
- 测试运行命令：`python -m pytest tests/test_heat.py -v`
- 中文注释；提交信息不带任何 Claude 署名

## Review Focus

这些是规范没有明说、但真实数据一定会撞上的情况，每条都必须在对应任务里钉一个测试：

1. **早期期次 `sales` 为空字符串或 0** —— 热度指数必须是 NaN 且被排除在均值之外，不能除零、不能把 NaN 带进统计。
2. **`prizegrades` 中 `typenum` 为空字符串**（历史数据里 type 7 恒为空）—— 解析结果应为 `None`，不能抛 `ValueError`。
3. **`prize_stats` 与 `draws` 期号不匹配** —— 部分期次无奖级数据，必须内连接、跳过并在报告里输出匹配率，而不是崩或静默丢一半样本。
4. **某特征在样本内方差为 0**（例如若数据只覆盖某年份，`date_count` 分布会退化）—— OLS 必须返回 NaN 而不是奇异矩阵异常。
5. **效应显著但方向相反**（彩民可能反而避开小号）—— 分组表和结论必须报符号，不能只报 p 值。

---

### Task 1: 奖级数据层

**Files:**
- Create: `ssq/prize_data.py`
- Test: `tests/test_heat.py`

**Interfaces:**
- Consumes: `ssq.config.DATA_URL`、`ssq.config.DATA_HEADERS`、`ssq.db.get_conn`
- Produces:
  - `parse_prize_record(raw: dict) -> dict | None` — 返回 `{"draw_no","sales","poolmoney","n1","m1","n2","m2"}`，`sales` 为 int，缺失/非数字返回 `None`；`n1/m1/n2/m2/poolmoney` 缺失时为 `None`
  - `fetch_with_prizes(page_size: int = 5000) -> list[dict]` — 返回上述 dict 列表
  - `init_prize_table() -> None`
  - `insert_prize_stats(rows: list[dict]) -> int`
  - `get_all_prize_stats() -> list[dict]` — 按 `draw_no` 升序

- [ ] **Step 1: 写失败测试**

在 `tests/test_heat.py` 新建：

```python
"""号码热度测量：数据层、热度指数、统计工具"""
import numpy as np
import pytest

from ssq.prize_data import parse_prize_record

_SAMPLE = {
    "code": "2026135", "date": "2026-11-24(二)", "red": "02,10,16,22,26,30", "blue": "08",
    "sales": "409302648", "poolmoney": "1148231435",
    "prizegrades": [
        {"type": 1, "typenum": "13", "typemoney": "6629354"},
        {"type": 2, "typenum": "188", "typemoney": "140835"},
        {"type": 3, "typenum": "1708", "typemoney": "3000"},
        {"type": 7, "typenum": "", "typemoney": ""},
    ],
}


def test_parse_prize_record_extracts_fields():
    row = parse_prize_record(_SAMPLE)
    assert row["draw_no"] == "2026135"
    assert row["sales"] == 409302648
    assert row["poolmoney"] == 1148231435
    assert row["n1"] == 13 and row["m1"] == 6629354
    assert row["n2"] == 188 and row["m2"] == 140835


def test_parse_prize_record_skips_missing_sales():
    raw = dict(_SAMPLE, sales="")
    assert parse_prize_record(raw) is None


def test_parse_prize_record_zero_sales_returns_none():
    raw = dict(_SAMPLE, sales="0")
    assert parse_prize_record(raw) is None


def test_parse_prize_record_handles_blank_grade_numbers():
    """type 7 恒为空字符串，不得抛异常；缺失的等级记为 None"""
    raw = dict(_SAMPLE, prizegrades=[{"type": 1, "typenum": "", "typemoney": ""}])
    row = parse_prize_record(raw)
    assert row["n1"] is None and row["m1"] is None
    assert row["n2"] is None
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_heat.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ssq.prize_data'`

- [ ] **Step 3: 实现 `ssq/prize_data.py`**

`parse_prize_record` 用 `_to_int(value) -> int | None` 内部辅助（`value` 为空串/None/非数字 → `None`）。`prizegrades` 里按 `type` 取 1 和 2。`draw_no` 取 `raw.get("code","")`。

`fetch_with_prizes` 复用 `DATA_URL`/`DATA_HEADERS`，参数 `{"name":"ssq","issueCount":page_size,"pageNo":1,"pageSize":page_size,"systemType":"PC"}`，`timeout=30`，失败重试 3 次（`time.sleep(2)`），返回 `[r for r in map(parse_prize_record, data["result"]) if r]`。

`init_prize_table` 建表：

```sql
CREATE TABLE IF NOT EXISTS prize_stats (
    draw_no   TEXT PRIMARY KEY,
    sales     INTEGER NOT NULL,
    poolmoney INTEGER,
    n1        INTEGER, m1 INTEGER,
    n2        INTEGER, m2 INTEGER
);
```

`insert_prize_stats` 用 `db.get_conn()`，`INSERT OR REPLACE`，返回实际写入行数；跳过 `sales <= 0` 的行。`get_all_prize_stats` 用 `SELECT * FROM prize_stats ORDER BY draw_no ASC`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_heat.py -v`
Expected: 4 passed

- [ ] **Step 5: 提交**

```bash
git add ssq/prize_data.py tests/test_heat.py
git commit -m "feat(ssq): 新增奖级数据抓取与入库（sales/prizegrades → prize_stats）"
```

---

### Task 2: 热度指数与组合特征

**Files:**
- Create: `ssq/heat.py`
- Test: `tests/test_heat.py`（追加）

**Interfaces:**
- Consumes: `ssq.config.RED_MAX/BLUE_MAX/RED_COUNT`
- Produces:
  - 常量 `P1: float`、`P2: float`、`FEATURE_KEYS: list[str]`
  - `heat_index(n_prize: int | None, sales: int, p_win: float) -> float` — `sales<=0` 或 `n_prize is None` → `nan`
  - `combo_features(reds: list[int], blue: int, prev_reds: list[int] | None = None) -> dict[str, float]`
  - `has_arithmetic_pattern(reds: list[int]) -> bool`

`FEATURE_KEYS` 固定为：`["small_count","date_count","sum_value","span","longest_run","consec_pairs","same_tail","odd_count","zone_balance","has_arith3","blue_small","repeat_prev"]`

`zone_balance` = 三区各号个数 `[1-11, 12-22, 23-33]` 的标准差（越均衡越接近 0）。

- [ ] **Step 1: 写失败测试**（追加到 `tests/test_heat.py`）

```python
from ssq.heat import (
    FEATURE_KEYS, P1, P2, combo_features, has_arithmetic_pattern, heat_index,
)


def test_p1_p2_match_lottery_odds():
    assert abs(P1 - 1 / 17_721_088) < 1e-15
    assert abs(P2 - 15 / 17_721_088) < 1e-15


def test_heat_index_uniform_is_one():
    """销量正好覆盖 1/P2 注时，1 注中奖对应 H2=1"""
    sales = int(2 / P2)
    assert abs(heat_index(1, sales, P2) - 1.0) < 1e-3


def test_heat_index_halved_sales_doubles():
    """同样 1 注中奖，销量减半 → 热度翻倍"""
    sales = int(2 / P2)
    assert abs(heat_index(1, sales // 2, P2) - 2.0) < 1e-2


def test_heat_index_zero_sales_is_nan():
    assert np.isnan(heat_index(5, 0, P2))


def test_heat_index_missing_prize_count_is_nan():
    assert np.isnan(heat_index(None, 400_000_000, P2))


def test_has_arithmetic_pattern():
    assert has_arithmetic_pattern([1, 2, 3, 20, 25, 30])
    assert not has_arithmetic_pattern([1, 3, 5, 20, 22, 33]) is False
    assert has_arithmetic_pattern([1, 3, 5, 20, 22, 33])
    assert not has_arithmetic_pattern([2, 7, 13, 21, 28, 32])


def test_combo_features_known_combo():
    f = combo_features([1, 2, 3, 12, 31, 33], blue=5)
    assert f["small_count"] == 4.0       # 1,2,3,12
    assert f["date_count"] == 5.0        # 除 33 外都在 1-31
    assert f["sum_value"] == 82.0
    assert f["span"] == 32.0
    assert f["longest_run"] == 3.0
    assert f["consec_pairs"] == 2.0      # (1,2) (2,3)
    assert f["same_tail"] == 2.0         # 1/31, 3/33
    assert f["odd_count"] == 4.0
    assert abs(f["zone_balance"] - float(np.std([3, 1, 2]))) < 1e-9  # 1-11:3, 12-22:1, 23-33:2
    assert f["has_arith3"] == 1.0
    assert f["blue_small"] == 1.0
    assert f["repeat_prev"] == 0.0


def test_combo_features_repeat_prev_counts_overlap():
    f = combo_features([1, 2, 3, 12, 31, 33], blue=14, prev_reds=[3, 33, 7, 8, 9, 10])
    assert f["repeat_prev"] == 2.0
    assert f["blue_small"] == 0.0


def test_combo_features_keys_match_constant():
    f = combo_features([2, 10, 16, 22, 26, 30], blue=8)
    assert set(f.keys()) == set(FEATURE_KEYS)
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_heat.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ssq.heat'`

- [ ] **Step 3: 实现 `ssq/heat.py`**

`P1 = 1 / (comb(33, 6) * 16)`，`P2 = 15 / (comb(33, 6) * 16)`（用 `math.comb`）。

`heat_index`：`n_prize is None` 或 `sales <= 0` 或 `p_win <= 0` → `float("nan")`；否则 `n_prize / (sales / 2 * p_win)`。

`combo_features`：按测试逐项计算。`same_tail` 统计所有两两组合中个位相同者的对数（`combinations`）。`longest_run` 用排序后扫描连续段。`repeat_prev`：`prev_reds is None` → 0.0。

`has_arithmetic_pattern`：与 `ssq/models/ensemble.py:5` 同逻辑（三项等差），刻意重复 6 行以避免耦合模型层，注释注明。

<!-- 注意：不得把 ensemble.py 里的私有函数导入进来，也不要为了复用去改 ensemble.py -->

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_heat.py -v`
Expected: 全部 passed

- [ ] **Step 5: 提交**

```bash
git add ssq/heat.py tests/test_heat.py
git commit -m "feat(ssq): 新增号码热度指数与组合特征提取"
```

---

### Task 3: 统计工具（OLS/HC1、BH 校正、分组、bootstrap）

**Files:**
- Modify: `ssq/heat.py`（追加函数）
- Test: `tests/test_heat.py`（追加）

**Interfaces:**
- Produces:
  - `ols_hc1(X: np.ndarray, y: np.ndarray) -> dict` — 自动前置截距列；返回 `{"beta","se","t","p"}` 四个 `np.ndarray`，长度均为 `X.shape[1] + 1`（含截距）；**X 中方差为 0 的列**对应 `se/t/p` 为 `nan`（`beta` 置 0）且不抛异常
  - `bh_correct(pvals: list[float]) -> np.ndarray` — BH 调整后 p 值，与输入同序
  - `quantile_groups(values: np.ndarray, n_groups: int = 3) -> np.ndarray` — 返回 0..n_groups-1 的 int 标签
  - `bootstrap_ci(values: np.ndarray, stat: callable = np.mean, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]`

- [ ] **Step 1: 写失败测试**（追加）

```python
from ssq.heat import bh_correct, bootstrap_ci, ols_hc1, quantile_groups


def test_ols_recovers_known_coefficient():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 1))
    y = 3.0 + 2.0 * x[:, 0] + rng.normal(scale=0.1, size=500)
    fit = ols_hc1(x, y)
    assert abs(fit["beta"][0] - 3.0) < 0.05
    assert abs(fit["beta"][1] - 2.0) < 0.05
    assert fit["p"][1] < 1e-10


def test_ols_no_effect_has_large_p():
    """独立随机 x/y：5 个种子中至少 4 个不显著（单种子可能偶然显著）"""
    large = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(500, 1))
        y = rng.normal(size=500)
        if ols_hc1(x, y)["p"][1] > 0.05:
            large += 1
    assert large >= 4


def test_ols_zero_variance_column_returns_nan():
    """X 含零方差列时不得抛异常，该列输出为 nan"""
    rng = np.random.default_rng(2)
    x = np.column_stack([rng.normal(size=50), np.ones(50)])
    y = rng.normal(size=50)
    fit = ols_hc1(x, y)
    assert np.isnan(fit["se"][2])
    assert np.isnan(fit["p"][2])
    assert fit["beta"][2] == 0.0


def test_bh_correct_simple_values():
    adj = bh_correct([0.01, 0.02, 0.03, 0.04])
    assert np.allclose(adj, [0.04, 0.04, 0.04, 0.04])


def test_bh_correct_monotone_and_bounded():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=40)
    adj = bh_correct(p.tolist())
    assert (adj >= p - 1e-12).all()
    assert (adj <= 1.0 + 1e-12).all()


def test_bh_correct_passes_nan_through():
    adj = bh_correct([0.01, float("nan"), 0.04])
    assert np.isnan(adj[1])
    assert not np.isnan(adj[0]) and not np.isnan(adj[2])


def test_quantile_groups_three_balanced():
    g = quantile_groups(np.arange(300.0), n_groups=3)
    assert set(g) == {0, 1, 2}
    assert abs((g == 0).sum() - 100) <= 1
    assert abs((g == 2).sum() - 100) <= 1


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(4)
    v = rng.normal(loc=1.5, size=200)
    lo, hi = bootstrap_ci(v, n_boot=1000, seed=42)
    assert lo < v.mean() < hi
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_heat.py -v`
Expected: FAIL — `ImportError: cannot import name 'ols_hc1'`

- [ ] **Step 3: 实现**

`ols_hc1`：先算每列标准差，`valid = std > 0`；只在 `X1 = column_stack([ones, X[:, valid]])` 上做 `XtX_inv = pinv(X1.T @ X1)`、`beta = XtX_inv @ X1.T @ y`、`e = y - X1 @ beta`、HC1 三明治 `cov = XtX_inv @ ((X1 * e[:,None]**2).T @ X1) @ XtX_inv * n/(n-k)`、`se = sqrt(diag(cov))`、`t = beta/se`、`p = 2 * stats.t.sf(|t|, df=n-k)`。之后把结果散射回全长 `k+1` 数组：无效列 `beta=0.0`、`se/t/p=nan`。

`bh_correct`：`nan` 原样透传（不参与排名）；对其余 p 按升序排名 `m`，`adj = p * m / rank`，从后向前取累计最小、裁剪到 1，再恢复原序。

`quantile_groups`：`edges = np.quantile(values, [1/n, 2/n, ...])`；`np.searchsorted(edges, values, side="right")`。

`bootstrap_ci`：`rng = np.random.default_rng(seed)`，`n_boot` 次有放回抽样，取 `np.quantile(boot, [alpha/2, 1-alpha/2])`。丢弃 NaN 用 `values[~np.isnan(values)]`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_heat.py -v`
Expected: 全部 passed

- [ ] **Step 5: 提交**

```bash
git add ssq/heat.py tests/test_heat.py
git commit -m "feat(ssq): 新增 OLS/HC1、BH 校正、分位分组与 bootstrap CI"
```

---

### Task 4: 数据集合并与均匀性自检

**Files:**
- Modify: `ssq/heat.py`（追加）
- Test: `tests/test_heat.py`（追加）

**Interfaces:**
- Consumes: Task 2 的 `combo_features`/`heat_index`/`P1`/`P2`
- Produces:
  - `build_dataset(prize_rows: list[dict], draws: list[dict]) -> list[dict]` — 按 `draw_no` 内连接，跳过 `sales<=0`；每行含 `draw_no,sales,n1,n2,h1,h2` 加全部特征键；返回按 `draw_no` 升序
  - `check_heat_uniformity(h2: np.ndarray, tolerance: float = 0.15) -> dict` — `{"mean": float, "n": int, "ok": bool}`，`ok = abs(mean-1) <= tolerance`

- [ ] **Step 1: 写失败测试**（追加）

```python
from ssq.heat import build_dataset, check_heat_uniformity


def _prize(draw_no, sales, n1, n2):
    return {"draw_no": draw_no, "sales": sales, "poolmoney": 0,
            "n1": n1, "m1": 0, "n2": n2, "m2": 0}


def _draw(draw_no, reds, blue):
    d = {"draw_no": draw_no, "date": "2026-01-01", "blue": blue}
    for i, r in enumerate(reds, 1):
        d[f"red{i}"] = r
    return d


def test_build_dataset_merges_and_computes_heat():
    sales = int(2 / P2)
    rows = build_dataset(
        [_prize("2026001", sales, 1, 1)],
        [_draw("2026001", [2, 10, 16, 22, 26, 30], 8)],
    )
    assert len(rows) == 1
    r = rows[0]
    assert abs(r["h2"] - 1.0) < 1e-3
    assert abs(r["h1"] - P2 / P1) < 1e-9
    assert r["small_count"] == 2.0
    assert r["blue_small"] == 1.0


def test_build_dataset_skips_unmatched_draw():
    """奖级数据缺该期时跳过，不静默塞 0"""
    rows = build_dataset(
        [_prize("2026002", 400_000_000, 5, 100)],
        [_draw("2026001", [1, 2, 3, 4, 5, 6], 1)],
    )
    assert rows == []


def test_build_dataset_sets_repeat_prev_from_previous_draw():
    sales = int(2 / P2)
    rows = build_dataset(
        [_prize("2026001", sales, 1, 1), _prize("2026002", sales, 1, 1)],
        [_draw("2026001", [1, 2, 3, 4, 5, 6], 1),
         _draw("2026002", [6, 7, 8, 9, 10, 11], 2)],
    )
    assert rows[0]["repeat_prev"] == 0.0
    assert rows[1]["repeat_prev"] == 1.0


def test_check_heat_uniformity_ok_when_mean_near_one():
    res = check_heat_uniformity(np.array([0.9, 1.0, 1.1, 1.05]))
    assert res["ok"] is True
    assert res["n"] == 4


def test_check_heat_uniformity_fails_when_mean_far():
    res = check_heat_uniformity(np.array([2.0, 2.1, 1.9]))
    assert res["ok"] is False


def test_check_heat_uniformity_ignores_nan():
    res = check_heat_uniformity(np.array([np.nan, 1.0, 1.0]))
    assert res["n"] == 2
    assert res["ok"] is True
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_heat.py -v`
Expected: FAIL — `ImportError: cannot import name 'build_dataset'`

- [ ] **Step 3: 实现**

`build_dataset`：建 `prize_by_no` 与 `draw_by_no` 两个字典；按 `draw_no` 交集排序遍历；上一期取"已排序 draws 中的前一条"，仅当该前一条也进入了结果集时使用其红球，否则 `prev_reds=None`。`reds = [d["red1"], ..., d["red6"]]`。

`check_heat_uniformity`：先 `h2[~np.isnan(h2)]`，`n==0` → `{"mean": nan, "n": 0, "ok": False}`。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_heat.py -v`
Expected: 全部 passed

- [ ] **Step 5: 提交**

```bash
git add ssq/heat.py tests/test_heat.py
git commit -m "feat(ssq): 新增数据集合并与热度均匀性自检"
```

---

### Task 5: 分析报告 CLI

**Files:**
- Create: `heat_analysis.py`
- Test: `tests/test_heat.py`（追加报告文本的纯函数测试）

**Interfaces:**
- Consumes: Task 1 的 `init_prize_table/insert_prize_stats/get_all_prize_stats/fetch_with_prizes`；Task 2/3/4 的 `build_dataset/FEATURE_KEYS/quantile_groups/ols_hc1/bh_correct/bootstrap_ci/check_heat_uniformity`
- Produces:
  - `format_feature_table(rows: list[dict], feature_keys: list[str], n_groups: int = 3) -> str` — 纯函数，返回 markdown 表：每特征三档的 `log(H2)` 均值、CI、档间差、BH 校正 p
  - `format_report(rows: list[dict], uniformity: dict, feature_table: str, top_n: int = 20) -> str`
  - `main() -> None` — argparse：`--refresh`（重新抓取）、`--out PATH`（默认 `docs/heat-analysis-2026-11-26.md`）、`--no-write`

- [ ] **Step 1: 写失败测试**（追加）

```python
from heat_analysis import format_feature_table, format_report


def _synthetic_rows(n=300, effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        small = float(rng.integers(0, 7))
        row = {k: 0.0 for k in FEATURE_KEYS}
        row.update({
            "draw_no": f"2026{i:03d}", "sales": 400_000_000,
            "n1": 5, "n2": 150, "h1": 1.0,
            "h2": float(np.exp(np.log(1.0) + effect * (small - 3) + rng.normal(scale=0.3))),
            "small_count": small, "date_count": 5.0, "blue_small": 1.0,
        })
        rows.append(row)
    return rows


def test_format_feature_table_has_all_features_and_direction():
    rows = _synthetic_rows(n=300, effect=0.4)
    text = format_feature_table(rows, FEATURE_KEYS)
    for k in FEATURE_KEYS:
        assert k in text
    assert "small_count" in text
    # 效应方向要能看见符号
    assert "+" in text


def test_format_feature_table_marks_insignificant():
    rows = _synthetic_rows(n=300, effect=0.0)
    text = format_feature_table(rows, FEATURE_KEYS)
    assert "不显著" in text


def test_format_report_contains_uniformity_and_top_draws():
    rows = _synthetic_rows(n=60, effect=0.2)
    uniformity = {"mean": 1.02, "n": 60, "ok": True}
    text = format_report(rows, uniformity, "TABLE", top_n=5)
    assert "1.02" in text
    assert "TABLE" in text
    assert "2026" in text
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_heat.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'heat_analysis'`

- [ ] **Step 3: 实现 `heat_analysis.py`**

`format_feature_table`：
- 对每个 feature：`groups = quantile_groups`；若只有 1 个取值 → 该行输出"无方差，跳过"；否则对每档算 `np.log(h2).mean()` 与 `bootstrap_ci(log(h2))`，空档位显示 `—`。
- 多元回归：`X = [log(sales), 各特征, 年份, 星期几]`；`y = log(h2)`，`rows` 中 `h2` 为 NaN 的行剔除。年份取 `draw_no[:4]`（非数字则 0），星期几取 `date` 字段（缺失或解析失败记 0）。
- 全部特征 p 过 `bh_correct`。
- 输出 markdown 表列：`特征 | 低档 logH2 | 中档 logH2 | 高档 logH2 | 高档−低档 | CI | β | p(BH) | 判定`。判定为 `显著(正)`（p<0.05 且 β>0）/ `显著(负)`（p<0.05 且 β<0）/ `不显著`；p 为 nan → `无方差`。

`format_report`：包含 ① 自检（`mean`、`n`、`ok`）；② 特征表；③ H2 最高 `top_n` 期（`draw_no`、`h2`、红蓝球、一等/二等奖注数）；④ 结论段（显著的规则逐条列出并给方向；若无显著项，明确写"没有任何特征通过显著性检验，不应改动避号规则"）。

`main`：
1. `db.init_db()` + `init_prize_table()`
2. 若 `prize_stats` 行数 < 100 或 `--refresh` → `fetch_with_prizes()` + `insert_prize_stats()`
3. `draws = db.get_all_draws()`；`prize = get_all_prize_stats()`
4. `rows = build_dataset(prize, draws)`
5. 匹配率 = `len(rows) / min(len(draws), len(prize))`，打印
6. `uniformity = check_heat_uniformity(np.array([r["h2"] for r in rows]))`；若 `not ok` → 打印警告并说明"口径可能有误，结论仅供参考"
7. 生成报告文本，`--no-write` 则只打印，否则写入 `--out`
8. 退出码：`ok` 且报告写出 → 0；自检失败 → 1

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_heat.py -v`
Expected: 全部 passed

- [ ] **Step 5: 全量测试回归**

Run: `python -m pytest -q`
Expected: 43 + 新增全部 passed，0 failed

- [ ] **Step 6: 提交**

```bash
git add heat_analysis.py tests/test_heat.py
git commit -m "feat: 新增号码热度分析 CLI 与报告生成"
```

---

### Task 6: 跑真实数据并产出结论

**Files:**
- Create: `docs/heat-analysis-2026-11-26.md`（由脚本生成）

**Interfaces:**
- Consumes: Task 5 的 CLI

- [ ] **Step 1: 拉取真实数据并分析**

Run: `python -u heat_analysis.py --refresh`
Expected: 打印匹配率、自检结果、特征表；写出 `docs/heat-analysis-2026-11-26.md`

- [ ] **Step 2: 核对自检三项**

Run: `python -u -c "import sqlite3;c=sqlite3.connect('data/ssq.db');print(c.execute('select count(*) from prize_stats').fetchone())"`

人工核对报告里：
- `H2` 均值落在 1±0.15，否则先查数据口径，不进入下一步
- H2 最高榜里是否出现历史上的一等奖井喷期
- `H1` 与 `H2` 的相关性为正

- [ ] **Step 3: 汇报结论**

向用户报告：哪些特征通过 BH 校正、效应方向与量级、以及明确建议（改 / 不改）。结论写入报告文件，**不改选号代码**（那是下一个决定）。

- [ ] **Step 4: 提交报告**

```bash
git add docs/heat-analysis-2026-11-26.md
git commit -m "docs: 号码热度实证分析报告 2026-11-26"
```