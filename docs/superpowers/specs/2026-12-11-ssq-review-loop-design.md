# 双色球「预测复盘 + 守门式优化」—— 设计文档

日期：2026-12-11
状态：待批准
范围：本地 AICP 与线上 cf-worker；新增复盘台账、复盘报告、基于复盘数据的权重调优

## 目标与原因

用户要求：每次算出的号码与开奖号码对比，复盘「为什么没中」，并用复盘数据优化之后的算法，两边（本地 + 线上）都要做，目标是提高命中率。

现状（已核实）：

- 本地 `main.py predict` 只把推荐打印到终端，`data/ssq.db` 只有 `draws` 和 `models`，**没有留下任何预测记录**。
- 线上 D1 有 `predictions(draw_no, payload, created_at)` 与 `model_probs(name, draw_no, probs)`；`model_probs` 主键是 `name`，每期训练会把上一期覆盖，**历史逐模型概率拿不回来**。
- 两边都是「每号独立概率 → 取 TOP6」。既有回测：红球 1.00/6（随机 1.09），蓝球 6.00%（随机 6.25%），无显著差异。历史结论：调权重是噪声、约束采样有害、XGB 蓝球已剔除。

本设计承认的前提，必须写在界面和报告里：

- 双色球每期独立随机，**没有任何方法能把中奖概率提高到随机之上**。任何「提高准确率」的承诺都需要样本外显著性检验支持；过不了检验的改动不采纳，并明说「本期无改进」。
- 因此「优化」的真实含义是：修正真实 bug、校准融合权重、淘汰无效成分、让推荐策略在被验证有效的范围内选择。命中率长期会围绕随机波动，复盘机制的价值是**如实呈现并阻止无效改动**，而不是制造上升曲线。

## 目标 / 非目标 / 反目标

目标：

1. 本地每次 `predict` 自动落台账（各模型逐号概率、融合概率、那一注号码、当时权重）。
2. 开奖后自动复盘：命中数、蓝球命中、**每个实际开出号码在各模型概率排序中的名次**、切线上方遗漏。
3. 本地 `review` / `stats` 命令输出复盘与相对随机的显著性检验。
4. 线上 Worker 在同一 tick 内自动复盘，`/api/review` 返回，前端新增复盘展示。
5. 本地与 Worker 各自具备「用复盘数据评估候选权重 → 守门 → 采纳」的闭环；不通过检验不采纳。

## 推荐口径：只出一注

预测只生成一注：**融合概率红球 TOP6 + 蓝球概率最高者**。原「均衡型 / 搏冷型 / 避热型」三组主动偏离最高概率（实测约束采样红球命中平均 −0.17/6，p=0.0001），会拉低并污染准确率指标，不再生成、不再统计。

- `predict` 默认 `--count 1`；`--count > 1` 保留但不参与 stats 与守门，仅作展示。
- 台账、复盘、统计、守门全部围绕这一注。

非目标：

- 不做 Worker 端逐期重训回测（边缘节点承担不了 5–6 小时训练）。Worker 只调两路融合权重，不重训森林。
- 不改 XGB / LSTM / 基线模型结构。
- 不承诺命中率超过随机水平。

反目标（即使能跑也算失败）：

- 复盘页出现无法追溯的数字（概率或参数没落库却显示）。
- 优化悄悄改参数、把样本内提升当改进、或样本不足仍强行调参。
- 用今天训练的模型伪造历史台账或历史命中率。

## 约束

- 开奖后才有结果：实盘台账只能随时间正向积累；历史「为什么没中」由滚动前进回测回答。
- Worker 训练分 tick 推进，复盘按 `draw_no` 对齐，不按「最新」。
- 同一目标期可多次 `predict`（多行台账）；统计必须按期去重，保持检验的独立性假设。
- D1 需 `ALTER TABLE` / 新表迁移；本地库需幂等建表。
- 本地期号跨年推断必须与 Worker 的日历算法一致，否则年末台账永远不会被复盘。

## 方案（已选定）

**方案 A：闭环复盘 + 守门式优化，两端同构。**

放弃的：

- B（只做看板，不接优化）：不满足「用复盘数据优化」。
- C（不做显著性检验、按最近 N 期直接调）：拟合噪声，样本外必然失效，还会制造「模型在进步」的假象。

| | 实盘台账复盘 | 滚动前进回测 / 已存概率离线评估 |
|---|---|---|
| 回答 | 实际算的号码中没中、为什么没中 | 某配置改动是否真的更好 |
| 数据 | 每期真实发出、随后开奖 | 本地：用 t 期前数据重放；Worker：每期开奖前存下的概率 |
| 用途 | 展示、归因、问责 | 优化决策的唯一证据来源 |
| 本地 | 有 | 有（`backtest` dump） |
| Worker | 有 | 有（已存历史概率上的离线重加权，不重训） |

## 本地设计（AICP）

### 1. 台账表

```sql
CREATE TABLE IF NOT EXISTS predictions (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  draw_no         TEXT NOT NULL,          -- 目标期
  created_at      TEXT NOT NULL,
  source          TEXT NOT NULL DEFAULT 'live',  -- live | backfill
  config          TEXT NOT NULL,          -- JSON: 权重、训练截止期、模型缓存键
  models          TEXT NOT NULL,          -- JSON: {模型: {red:[33], blue:[16]}}
  fused           TEXT NOT NULL,          -- JSON: {red:[33], blue:[16]}
  recommendations TEXT NOT NULL,          -- JSON: [{style:"稳健型", red, blue}]，正常只有一注
  review          TEXT                    -- JSON；NULL=待复盘
);
CREATE INDEX IF NOT EXISTS idx_predictions_draw ON predictions(draw_no);
CREATE INDEX IF NOT EXISTS idx_predictions_source ON predictions(source);
CREATE TABLE IF NOT EXISTS optimization_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  window INTEGER NOT NULL,
  candidates TEXT NOT NULL,   -- JSON: 候选与指标、p 值
  adopted TEXT NOT NULL       -- JSON: 采纳的 red/blue 权重，或 null
);
```

`source='backfill'` 只用于验收展示，**不进入 stats 与优化评估**。

### 2. 期号推断

`get_next_draw_number()` 改为移植 Worker 的日历算法（`cf-worker/src/index.js:42-56`）：按周二/四/日 21:15 推断下一期开奖日，跨年重新编为新年第一期。加单元测试覆盖年末跨年。

### 3. 预测落库

`predict` 生成推荐后写一行台账：各模型概率、融合概率、那一注、当时权重与训练截止期。`--count > 1` 时多出的注只存展示，stats/守门只取稳健注（TOP6）。

### 4. 复盘计算（新模块 `ssq/review.py`）

`review_pending(draws)`：对 `review IS NULL` 且 `draws` 已有该期的行计算写回。

名次定义（固定）：

```
red_rank(n)  = 1 + count{ m : p[m] > p[n] }
blue_rank(n) = 1 + count{ m : p[m] > p[n] }   # 归因取实际开出蓝球的名次
```

每行 `review` JSON：

```json
{
  "actual": {"red": [..], "blue": 7},
  "fused": {
    "top6_red": [..], "red_hits": 3, "blue": 9, "blue_hit": false,
    "actual_red_ranks": {"12": 3, "15": 9, "18": 27},
    "blue_rank": 4,
    "missed_above_cut": [15, 22],
    "missed_below_cut": [7, 8],
    "unexpected_hits": [18]
  },
  "models": {"xgboost": {...同结构}, "baseline": {...}, "lstm": {...}},
  "pick": {"red_hits": 3, "blue_hit": false, "actual_red_ranks": {...}, "blue_rank": 4}
}
```

归类阈值固定：TOP6 切线；rank>12 且开出记「冷门」。

### 5. 统计汇总

`stats(since=None, model="fused", include_backfill=False)`：

- **按期去重**：同一 `draw_no` 只取最新一行 `source='live'`；报告同时显示原始行数与去重后期数。
- 指标：平均红球命中与分布、蓝球命中率、超几何 / 二项 / 循环置换 p 值（复用 `significance.py`）。
- 各模型对照表（XGB / 基线 / LSTM 各自 TOP6 与蓝球）。
- 结论行：显著 / 无显著差异，附 N 与 p 值；N 太小时标注「样本不足」。

### 6. 本地优化守门

`python main.py optimize [--window 150] [--apply]`：

- **一次回测，离线评估**：用 `backtest` 的滚动前进路径（含 LSTM，`--dump` 已有逐期逐模型概率）生成一份概率 dump；所有候选在该 dump 上**按权重重新融合**，不重复训练。
- **候选**：incumbent（读 `data/tuning.json`，无则默认 .25/.45/.30，蓝球 XGB 0）、no_lstm、xgb_heavy、baseline_heavy。删去 `no_constraints`——它不影响融合 TOP6/蓝球，按本守门指标恒为 0 差异，没有意义。
- **门禁指标**：融合 TOP6 红球命中 + 蓝球 argmax 命中，逐期与 incumbent 配对。
- **采纳条件**：某一维度平均命中差 > 0 且配对置换检验 p < 0.05/(候选数×2)（Bonferroni 多重比较校正）。**按维度分别采纳**：只有蓝球过线就只写蓝球权重，红球不动。都不过线 → 输出「无改进，不采纳」并记录到 `optimization_runs`。
- **生效优先级**：`predict --weights` 显式参数 > `data/tuning.json` > 内置默认。台账 `config` 记录本次实际使用的权重。

## 线上设计（cf-worker）

### 1. 表结构迁移

```sql
ALTER TABLE predictions ADD COLUMN review TEXT;

CREATE TABLE IF NOT EXISTS pred_probs_history (
  draw_no     TEXT PRIMARY KEY,
  baseline_red TEXT NOT NULL, baseline_blue TEXT NOT NULL,
  gbdt_red     TEXT NOT NULL, gbdt_blue     TEXT NOT NULL,
  created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS config (
  key        TEXT PRIMARY KEY,   -- 'fusion'
  value      TEXT NOT NULL,      -- JSON: {red:{baseline,gbdt}, blue:{baseline,gbdt}}
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tuning_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  samples INTEGER NOT NULL,
  candidates TEXT NOT NULL,
  adopted TEXT NOT NULL
);
```

`ensurePrediction` 生成预测时，只生成稳健注（`generateRecommendations` 以 nSets=1 调用，即融合 TOP6 + 蓝球概率最高），并把 baseline 与 gbdt 的**原始两路概率**写进 `pred_probs_history`（每期一份，开奖前写入）。这是 Worker 端唯一合法的调参样本来源：它记录的是「当时部署的模型对未来一期给出的概率」。

### 2. 复盘任务

`runTick` 顺序调整：`refreshData` → **`reviewPending`** → 训练分支。复盘在训练启动前跑，避免被覆盖窗口错过。

- 取 `review IS NULL` 且 `draws` 已有该 `draw_no` 的 predictions 行。
- 融合名次用 `payload.probabilities`；逐模型名次用 `pred_probs_history` 对应的 `draw_no` 行。
- `pred_probs_history` 缺该期时，`models` 置 `null` 并标 `"per_model_available": false`——**绝不拿别期概率顶替**。
- 名次与归类公式与本地完全一致；两端各有单元测试，用同一 fixture 校验结果相同。
- 失败只 `console.error`，不阻塞训练。

### 3. Worker 端权重调优（守门）

新增 `tuneWeights(db)`，每次 tick 顺带检查（成本低，仅计算）：

- **样本**：已复盘且 `pred_probs_history` 完整的期数。少于 60 期 → 不调，`/api/stats` 显示「样本不足（N/60），当前权重保持不变」。
- **候选**：在已存的两路原始概率上重算融合，网格评估 baseline/gbdt 权重（红、蓝独立：各 0/0.1/…/1），逐期与当前权重配对。
- **采纳**：某维度平均命中差 > 0 且配对置换检验 p < 0.05/22（11 个网格点 × 红蓝两维，Bonferroni 校正），才写入 `config('fusion')`，并记录 `tuning_log`；否则记「无改进」。
- **生效**：`ensurePrediction` 从 `config` 表读权重（无则用常量默认），只影响之后生成的预测，不改写历史。
- 说明：这是**离线重加权**，不是重训。历史期概率是开奖前锁定的，无泄漏。它只能优化两路融合比例。

### 4. API

| 路径 | 说明 |
|---|---|
| `GET /api/review?n=30` | 最近 n 期复盘 + 汇总（红/蓝命中、p 值、per-model 可用性） |
| `GET /api/stats` | 已复盘实盘预测的聚合与显著性；另附 baseline 历史重放曲线，**明确标注它衡量 baseline 而非当前部署模型**，不参与守门 |
| `GET /api/config` | 当前融合权重、调参样本数、最近一次守门结论（采纳/无改进/样本不足） |

### 5. 前端

`public/app.js` 新增「复盘」区块：

- 最近 N 期：实际号码、这一注命中高亮、每号名次角标、蓝球名次。
- 汇总条：红球平均命中 vs 随机 1.09、蓝球 vs 6.25%、p 值、结论文字。
- 「调参状态」：当前 baseline/gbdt 权重、已积累样本 N/60、最近一次守门结论。
- 既有页面结构不变，按现有渲染模式接入。

## 测试

本地（pytest）：

- `test_review.py`：名次（含并列）、命中、切线上方/落空/冷门、多行台账、幂等。
- `test_single_pick.py`：`predict` 默认只出一注（TOP6 + 蓝球 argmax），`--count>1` 的额外注不进 stats。
- `test_stats.py`：同期多行去重、backfill 排除、样本量不足标注。
- `test_gate.py`：显著采纳 / 不显著不采纳 / 单维度采纳 / 效应为负不采纳。
- `test_tuning.py`：tuning.json 覆盖默认、缺失回退、`--weights` 优先。
- `test_draw_number.py`：跨年期号推断与 Worker 算法一致。
- 现有测试不回归。

Worker（node --test，新增 `test/review.test.mjs`、`test/tune.test.mjs`）：

- 同一 fixture 下名次与归类与本地一致；per-model 缺失时不顶替；样本不足不调参；守门判据正确。

## 手工验收

1. 本地：`predict` → `review` 显示「待开奖 N 期」；`review --backfill 5` 用回测路径写入带 `source='backfill'` 的历史台账，`review` 显示完整归因，`stats` 不把它计入。
2. 本地：`optimize --window 150` 输出候选表与守门结论；仅当显著时 `--apply` 写 `tuning.json`，之后 `predict` 打印使用中的权重。
3. 线上：等下一期开奖 → `/api/review` 返回该期复盘，前端显示命中与名次；`/api/config` 显示样本数与守门状态。
4. 两端用同一 fixture 的复盘结果逐字段一致。

## 交付顺序

1. 本地台账 + 复盘 + CLI（可独立验收）
2. 本地统计 + 优化守门
3. Worker 迁移 + 概率历史 + 复盘任务 + API
4. Worker 权重调优守门 + 前端复盘区块
5. 两端 fixture 一致性测试

## 留给实现者的

- 复盘 JSON 字段命名可微调；名次公式与归类阈值（TOP6 切线、rank>12 冷门）固定。
- 候选清单可增删；守门判据（配对检验、Bonferroni 校正后 p<α、效应为正、按维度采纳、样本阈值 60）固定。
- `pred_probs_history` 与 predictions 同事务写入的具体写法由实现者定。
