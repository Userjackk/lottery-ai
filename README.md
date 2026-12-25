# AICP - 双色球AI预测工具

基于机器学习的双色球号码预测工具，自动采集历史数据、统计分析、多模型融合预测。

## 线上版本

- Cloudflare Worker 全托管版 <https://white-dawn-6c76.designlk777.workers.dev>，代码在 `../cf-worker`（2026-12-10 上线，运行期不依赖本机）。

## 快速开始

```bash
git clone https://github.com/Userjackk/lottery-ai.git
cd lottery-ai
pip install -r requirements.txt

# 首次使用（抓取历史数据，约需1分钟）
python main.py init

# 预测下期号码（自动检查更新）
python main.py predict
```

输出：`双色球第2026060期: 红球 14 23 24 26 28 32 蓝球 04`

## 命令一览

| 命令 | 说明 | 示例 |
|------|------|------|
| `init` | 首次初始化，抓取全部历史数据 | `python main.py init` |
| `update` | 增量更新最新开奖 | `python main.py update` |
| `predict` | 预测下期（唯一单注：红球Top6 + 蓝球Top1） | `python main.py predict` |
| `predict --no-train` | 跳过自动训练，用缓存模型预测 | `python main.py predict --no-train` |
| `train` | 强制重训模型 | `python main.py train` |
| `analyze` | 统计分析（冷热号/遗漏/趋势） | `python main.py analyze` |
| `analyze --last 50` | 分析最近50期 | `python main.py analyze --last 50` |
| `history` | 查看历史开奖 | `python main.py history` |
| `history --last 20` | 最近20期 | `python main.py history --last 20` |
| `status` | 查看数据和模型状态 | `python main.py status` |

## 日常使用流程

```
python main.py predict
```

这一条命令会自动完成：检查数据更新 → 加载/训练模型 → 输出推荐号码。

## 工作原理

### 数据

- **来源**：中国福彩官网 API（cwl.gov.cn）
- **范围**：2013年至今，约2000+期
- **存储**：SQLite 数据库 `data/ssq.db`

### 特征工程

对每期开奖提取 261 维特征向量（`features_2.0.0`，与线上 `cf-worker/src/features.js` 同口径，取值归一化到 [0,1]）：

| 特征组 | 维度 | 内容 |
|--------|------|------|
| 红球1-33 | 165 | log1p 归一化遗漏、遗漏比值（对数分箱不饱和）、20/30/50期频率 |
| 蓝球1-16 | 80 | 同上（gap=16） |
| 全局特征 | 7 | 奇偶比、大小比、三区分布、和值、连号 |
| 跨期交集 | 2 | 上期/近5期同号码交集数（替代排序位置绝对差） |
| 近期热号 | 2 | 近5期出现≥2次、近10期出现≥3次红球占比（原恒定 hot 已删除） |
| 长遗漏 | 1 | 遗漏超过理论均值的号码占比 |
| 遗漏离散度 | 2 | 红/蓝遗漏标准差/n |
| 形态 | 2 | 跨度、AC值 |

基线模型统一为平滑频率边际概率（红球总和 6、蓝球总和 1，未见号码不为 0）；
排序分数与边际概率语义分离；统计检验对红蓝主要终点做 Bonferroni 校正并报告效应量、CI95 与 GBDT-baseline 逐期配对差值 (`aicp_2.0.0`)。

### 模型架构

三个模型加权融合：

| 模型 | 权重（红/蓝） | 原理 |
|------|------|------|
| XGBoost | 45% / 0% | 49个二分类器（33红+16蓝），每个输出 P(该号码出现) |
| 基线模型 | 25% / 50% | 频率 × 遗漏因子加权采样 |
| LSTM | 30% / 50% | 最近20期序列趋势预测 |

权重默认值见 `ssq/models/ensemble.py`，可由 `data/tuning.json` 覆盖。

### 预测流程

```
历史开奖数据
    │
    ▼
特征提取 (261维)
    │
    ├──→ XGBoost (33个概率) ──→ 加权 ──→ 取TOP6 ──→ 红球推荐
    ├──→ 基线模型 (33个概率) ──→ 融合
    └──→ LSTM    (33个概率) ──→ 融合

蓝球同理，取TOP1
```

核心思路：不是预测"哪6个号会中"，而是对每个号码独立计算出现概率，取最高的6个。将组合问题转化为独立二分类。

### 推荐输出（AICP 2.0 唯一单注）

- 每期只输出唯一一注：红球取最终排序分数最高的 6 个（01–33 不重复、升序），蓝球取最高的 1 个（01–16）
- 不再生成均衡型/搏冷型/避热型等备选号码，不做约束过滤或历史拟合挑号
- 历史预测与复盘每期一一对应（同 draw_no+source 只保留一条台账记录，不重复计算）

## 项目结构

```
AICP/
├── main.py                  # CLI 入口
├── requirements.txt         # 依赖
├── ssq/
│   ├── config.py            # 常量、路径
│   ├── db.py                # SQLite 数据库操作
│   ├── scraper.py           # 数据采集（福彩官网API）
│   ├── analyzer.py          # 统计分析
│   ├── features.py          # 特征工程
│   ├── predictor.py         # 预测编排器
│   ├── report.py            # 中文报告输出
│   └── models/
│       ├── baseline.py      # 频率加权基线
│       ├── xgb_model.py     # XGBoost 二分类
│       ├── lstm_model.py    # LSTM 序列预测
│       └── ensemble.py      # 多模型融合
└── data/
    └── ssq.db               # 数据库（运行时创建）
```

## 依赖

- Python 3.10+
- scikit-learn, xgboost, pandas, numpy
- requests, beautifulsoup4, lxml
- click, joblib
- torch（可选，仅 LSTM 需要）

```bash
pip install -r requirements.txt
```

## 重要说明

彩票开奖是独立随机事件，任何模型都无法真正预测结果。本工具仅用于：
- 数据采集和统计分析
- 机器学习流水线实践
- 娱乐参考，请理性购彩
