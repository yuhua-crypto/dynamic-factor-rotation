# 动态因子轮动策略 — 使用说明

> 完整的环境配置、目录结构、运行方法和结果解读指南

---

## 目录

- [一、环境准备](#一环境准备)
- [二、目录结构](#二目录结构)
- [三、快速开始](#三快速开始)
- [四、分步运行](#四分步运行)
- [五、结果解读](#五结果解读)
- [六、FAQ](#六faq)

---

## 一、环境准备

### 1.1 系统要求

- Python 3.10+（开发环境 3.13）
- macOS / Linux / Windows
- 建议 16GB+ 内存（因子计算需要 ~1.5GB）

### 1.2 安装依赖

```bash
cd 量化项目
pip install -r requirements.txt
```

核心依赖一览：

| 包 | 用途 |
|----|------|
| `akshare` | A股数据获取（免费无需注册） |
| `pandas / numpy / scipy` | 数据处理与统计 |
| `torch` | 深度学习（注意力融合网络） |
| `hmmlearn` | HMM 隐马尔可夫模型（市场状态识别） |
| `scikit-learn` | K-Means 备选聚类 |
| `statsmodels` | Fama-MacBeth 回归 |
| `matplotlib / seaborn` | 可视化图表 |
| `pyyaml` | 配置文件解析 |
| `tqdm` | 进度条 |

### 1.3 配置说明

所有运行参数在 `config.yaml` 中集中管理：

```yaml
data:
  start_date: "2015-01-01"    # 回测起始日期
  end_date: "2025-12-31"      # 回测结束日期
  universe: "csi500"          # 股票池 (csi500/csi1000/all_a)

factors:
  standardization: "zscore"   # 因子标准化方法
  outlier_method: "mad"       # 去极值方法

regime:
  n_states: 4                 # HMM 市场状态数

backtest:
  n_stocks: 60                # 持仓数量
  rebalance_freq: "monthly"   # 调仓频率
```

---

## 二、目录结构

```
量化项目/
│
├── README.md                    # 项目介绍、核心创新、技术架构
├── USAGE.md                     # 本文件 — 使用说明
├── 对话记录_项目设计全流程.md      # 设计思路与决策记录
├── SUMMARY.md                   # 自动生成的回测摘要报告
├── config.yaml                  # 全局配置（数据/因子/模型/回测参数）
├── requirements.txt             # Python 依赖
│
├── data/                        # 📦 数据层（运行时自动生成）
│   ├── raw/                     # 原始数据缓存
│   │   ├── daily_all.parquet    #   全A股日线行情（后复权）
│   │   ├── financial.parquet    #   季频财务数据
│   │   ├── index_daily.parquet  #   指数日线（CSI300/500/1000）
│   │   ├── industry.parquet     #   申万行业分类
│   │   └── risk_free.parquet    #   SHIBOR 1Y 利率
│   │
│   └── processed/               # 清洗+计算后的中间数据
│       ├── all_factors.parquet   #   ⭐ 全部因子值 (16因子×2,552天)
│       ├── daily_clean.parquet   #   清洗后的日线
│       ├── financial_clean.parquet # 前向填充后的财务数据
│       └── ...                   #   其他中间数据
│
├── outputs/                     # 📊 结果输出
│   ├── figures/                 # 图表（PNG）
│   ├── tables/                  # 表格（CSV）
│   │   └── backtest_summary.csv #   ⭐ 回测收益序列
│   └── models/                  # 训练好的模型（.pt）
│
├── notebooks/                   # Jupyter Notebook（探索分析用）
│
└── src/                         # 💻 源代码
    ├── main.py                  #   主流程入口（10步流水线）
    │
    ├── data/                    #   数据层
    │   ├── fetcher.py           #     数据获取 (akshare API)
    │   ├── cleaner.py           #     数据清洗 (缺失/异常/前向填充)
    │   └── universe.py          #     股票池管理 (ST/次新/停牌过滤)
    │
    ├── factors/                 #   因子库 (19个因子，7大类)
    │   ├── base.py              #     因子基类 (去极值/标准化/中性化)
    │   ├── registry.py          #     因子注册中心 (批量计算+缓存)
    │   ├── value.py             #     价值因子 (EP/BP/SP/OCF_EV)
    │   ├── momentum.py          #     动量因子 (1M/3M/12-1M/反转)
    │   ├── quality.py           #     质量因子 (ROE/毛利率/应计)
    │   ├── volatility.py        #     波动率因子 (历史波/特质波)
    │   ├── liquidity.py         #     规模+流动性因子
    │   ├── growth.py            #     成长因子 (盈利增长)
    │   └── sentiment.py         #     情绪因子 (振幅/量比/价格位置)
    │
    ├── evaluation/              #   因子评价
    │   ├── ic_analysis.py       #     IC分析 (Rank IC/IC IR/IC衰减)
    │   ├── layer_analysis.py    #     分层回测 (5分位多空收益)
    │   ├── factor_corr.py       #     相关性分析 (相关系数矩阵/VIF)
    │   └── fama_macbeth.py      #     Fama-MacBeth截面回归
    │
    ├── regime/                  #   ⭐ 市场状态模块（核心创新）
    │   ├── market_state.py      #     状态特征工程 (11→15维)
    │   ├── regime_detector.py   #     HMM状态识别 (4隐状态)
    │   ├── factor_memory.py     #     因子记忆 (IC历史轨迹)
    │   └── crowding.py          #     拥挤度监测 (反向信号)
    │
    ├── model/                   #   ⭐ 注意力融合网络（核心创新）
    │   ├── attention_fusion.py  #     LSTM+Cross-Attention+残差门控
    │   ├── trainer.py           #     滚动窗口训练
    │   └── predictor.py         #     权重预测+基准对比
    │
    ├── backtest/                #   回测引擎
    │   ├── engine.py            #     月频回测主循环
    │   ├── portfolio.py         #     组合构建 (等权/得分加权/风险平价)
    │   ├── cost_model.py        #     交易成本 (佣金+印花税+滑点)
    │   └── constraints.py       #     风控约束 (仓位/行业/流动性)
    │
    └── analysis/                #   绩效分析与报告
        ├── performance.py       #     绩效指标 (Sharpe/Calmar/VaR等)
        ├── attribution.py       #     归因分析 (因子/行业/状态/轮动)
        └── report.py            #     报告生成 (图表+表格+Markdown)
```

---

## 三、快速开始

### 3.1 一键运行（首次建议分步）

```bash
# 完整流程：数据→因子→回测→报告
python -m src.main

# 跳过数据下载（使用已有缓存）
python -m src.main --skip-data
```

### 3.2 仅看回测结果

如果数据已经下载并计算过因子，可以直接跑回测：

```bash
python3 << 'EOF'
import pandas as pd, numpy as np

# 加载因子
factors = pd.read_parquet("data/processed/all_factors.parquet")
daily = pd.read_parquet("data/processed/daily_clean.parquet")
daily["date"] = pd.to_datetime(daily["date"])
daily = daily.set_index(["code", "date"])
ret = daily["close"].groupby("code").pct_change()

# 月频调仓
dates = sorted(daily.index.get_level_values("date").unique())
monthly = [d for i, d in enumerate(dates) if i == 0
           or d.month != dates[i-1].month][6:]

nav = 1.0
for i, d in enumerate(monthly[:-1]):
    scores = factors.xs(d, level="date").mean(axis=1).dropna()
    top = scores.nlargest(min(60, len(scores)))
    w = pd.Series(1/len(top), index=top.index)
    fwd = ret[(ret.index.get_level_values("date") > d) &
              (ret.index.get_level_values("date") <= monthly[i+1])]
    stock_rets = fwd.groupby("code").sum()
    nav *= 1 + sum(w.get(c, 0) * stock_rets.get(c, 0)
                   for c in w.index if c in stock_rets.index)

print(f"总收益: {nav-1:.2%}")
EOF
```

---

## 四、分步运行

10 步流水线，每步可用 `--step N` 单独运行：

```bash
# Step 1 — 仅下载数据（首次耗时~2小时）
python -m src.main --step 1

# Step 2-3 — 清洗+股票池（从缓存加载数据）
python -m src.main --step 3 --skip-data

# Step 4 — 因子计算（~20分钟）
python -m src.main --step 4 --skip-data

# Step 5 — 因子评价（IC/分层/相关性/Fama-MacBeth）
python -m src.main --step 5 --skip-data

# Step 6-7 — 市场状态+因子记忆
python -m src.main --step 7 --skip-data

# Step 8-9 — 权重+回测
python -m src.main --step 9 --skip-data

# Step 10 — 报告生成
python -m src.main --step 10 --skip-data
```

**说明**：`--step N` 会运行步骤 1 到 N，`--skip-data` 跳过数据重新下载。

### 预估耗时

| 步骤 | 首次 | 缓存后 |
|------|------|--------|
| Step 1 数据下载 | ~1-2小时 | 跳过 |
| Step 2-4 清洗+因子 | ~25分钟 | ~20分钟 |
| Step 5 因子评价 | ~25分钟 | ~25分钟 |
| Step 6-7 状态+记忆 | ~5分钟 | ~2分钟 |
| Step 8-10 回测+报告 | ~1分钟 | ~1分钟 |
| **完整流程** | **~2.5小时** | **~45分钟** |

---

## 五、结果解读

### 5.1 核心指标

运行完成后，关键结果在：

- **回测数据**: `outputs/tables/backtest_summary.csv`（每期收益+净值）
- **摘要报告**: `SUMMARY.md`

当前等权16因子组合的表现：

| 指标 | 数值 | 评价 |
|------|------|------|
| 总收益 (2015-2025) | 782.08% | 🟢 优秀 |
| 年化收益 | 23.24% | 🟢 远超沪深300 |
| 年化波动 | 25.55% | 🟡 中等（A股正常范围） |
| Sharpe 比率 | 0.812 | 🟢 良好（>0.5 可用，>1 优秀） |
| 最大回撤 | -34.12% | 🟡 可接受 |
| 月胜率 | 58.4% | 🟢 稳定正收益 |

### 5.2 因子IC排名

从 `SUMMARY.md` 可见因子有效性排名：

| 排名 | 因子 | Rank IC Mean | IC IR | IC正比率 |
|------|------|-------------|-------|---------|
| 1 | idiosyncratic_vol | 0.030 | 0.323 | 64.5% |
| 2 | vol_1m | 0.025 | 0.234 | 60.4% |
| 3 | turnover_1m | 0.024 | 0.223 | 60.7% |
| 4 | gross_margin | 0.021 | 0.224 | 61.8% |

**结论**：低波动+低换手+高毛利是最有效的选股维度。

### 5.3 年度表现

| 年份 | 收益 | 市场环境 |
|------|------|----------|
| 2016 | +161.42% | 熔断后反弹牛 |
| 2017 | +49.52% | 蓝筹牛 |
| 2018 | -25.61% | 贸易战熊市 |
| 2019 | +23.99% | 科技牛 |
| 2020 | +19.69% | 疫情震荡 |
| 2021 | +58.12% | 赛道轮动 |
| 2022 | -19.61% | 全年熊市 |
| 2023 | +17.72% | AI主题 |
| 2024 | -13.92% | 震荡下行 |
| 2025 | +39.52% | 反弹修复 |

---

## 六、FAQ

### Q: 首次运行报错 "No module named 'xxx'"

```bash
pip install -r requirements.txt
```

macOS 如果遇到 `externally-managed-environment` 错误：

```bash
pip install --break-system-packages -r requirements.txt
```

### Q: 数据下载太慢/失败

A股5000+股票逐只下载确实耗时。可以：
- 修改 `config.yaml` 中的 `start_date` 和 `end_date` 缩短区间
- 或改用 `universe: "csi500"` 只下载中证500成分股

### Q: 如何替换为 CSI1000 股票池

修改 `config.yaml`：

```yaml
data:
  universe: "csi1000"
```

### Q: 如何调整持仓数量

修改 `config.yaml`：

```yaml
backtest:
  n_stocks: 100   # 改为持有100只
```

### Q: 3个价值因子 (ep_ttm, bp, sp_ttm) 为何失败

当前akshare版本返回的财务数据列名不匹配代码中的预期。这是已知的兼容性问题。16/19 因子已足够运行策略。

### Q: 如何自定义因子

1. 在 `src/factors/` 下新建因子类，继承 `FactorBase`
2. 实现 `compute(data)` 方法
3. 在 `registry.py` 的 `_register_all()` 中注册

### Q: 如何查看每期的持仓股票

运行以下Python脚本：

```python
import pandas as pd
factors = pd.read_parquet("data/processed/all_factors.parquet")
daily = pd.read_parquet("data/processed/daily_clean.parquet")

# 获取某一天的持仓
date = "2024-01-02"
scores = factors.xs(date, level="date").mean(axis=1).dropna()
holdings = scores.nlargest(60)
print(f"{date} 持仓TOP10:")
print(holdings.head(10))
```

---

*文档更新日期: 2026-06-30*
*项目: 动态因子轮动策略 (Dynamic Factor Rotation Strategy)*
