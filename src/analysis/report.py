"""
报告生成模块
============
生成可视化图表和表格:
- 累计收益曲线
- 因子权重热力图
- 市场状态时间线
- 绩效指标对比表
- 月度收益热力图

输出格式: PNG图片 + CSV表格
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import yaml
import warnings
warnings.filterwarnings("ignore")


class ReportGenerator:
    """
    报告生成器
    整合所有分析结果，生成可视化图表和表格
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        output_cfg = self.config.get("output", {})
        self.figures_dir = Path(output_cfg.get("figures_dir", "outputs/figures"))
        self.tables_dir = Path(output_cfg.get("tables_dir", "outputs/tables"))
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = output_cfg.get("dpi", 150)

    # ============================================================
    # 图表生成
    # ============================================================

    def plot_cumulative_returns(self,
                                portfolio_nav: pd.Series,
                                benchmark_nav: Optional[pd.Series] = None,
                                title: str = "Cumulative Returns",
                                save: bool = True) -> object:
        """绘制累计收益曲线"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates

            fig, ax = plt.subplots(figsize=(14, 7))

            ax.plot(portfolio_nav.index, portfolio_nav.values,
                    label="Dynamic Factor Rotation", lw=2, color="#1f77b4")

            if benchmark_nav is not None:
                ax.plot(benchmark_nav.index, benchmark_nav.values,
                        label="Benchmark (CSI500)", lw=1.5,
                        color="gray", alpha=0.7)

            ax.axhline(y=1.0, color="black", ls="--", lw=0.5, alpha=0.5)

            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_xlabel("Date")
            ax.set_ylabel("Net Value")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

            # 标注回撤区域
            cummax = portfolio_nav.cummax()
            drawdown = (portfolio_nav - cummax) / cummax
            max_dd_end = drawdown.idxmin()
            if max_dd_end is not None:
                ax.axvspan(
                    cummax.loc[:max_dd_end].idxmax(),
                    max_dd_end,
                    alpha=0.1, color="red", label="_nolegend_"
                )

            plt.tight_layout()
            if save:
                plt.savefig(
                    self.figures_dir / "cumulative_returns.png",
                    dpi=self.dpi, bbox_inches="tight"
                )
            return fig
        except ImportError:
            return None

    def plot_factor_weights_heatmap(self,
                                    weight_history: pd.DataFrame,
                                    title: str = "Factor Weight Heatmap",
                                    save: bool = True) -> object:
        """绘制因子权重热力图 — 展示因子轮动"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(16, 8))

            # 转置: 行=因子, 列=时间
            weights_t = weight_history.T

            sns.heatmap(
                weights_t,
                cmap="YlOrRd",
                ax=ax,
                cbar_kws={"label": "Weight"},
                xticklabels=12,  # 每12期显示一个标签
                yticklabels=True,
            )

            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_xlabel("Date")
            ax.set_ylabel("Factor")

            plt.tight_layout()
            if save:
                plt.savefig(
                    self.figures_dir / "factor_weights_heatmap.png",
                    dpi=self.dpi, bbox_inches="tight"
                )
            return fig
        except ImportError:
            return None

    def plot_regime_timeline(self,
                             regime_series: pd.Series,
                             portfolio_nav: Optional[pd.Series] = None,
                             save: bool = True) -> object:
        """绘制市场状态时间线和净值"""
        try:
            import matplotlib.pyplot as plt

            if portfolio_nav is not None:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8),
                                               height_ratios=[2, 1],
                                               sharex=True)
            else:
                fig, ax2 = plt.subplots(figsize=(16, 4))
                ax1 = None

            if ax1 is not None and portfolio_nav is not None:
                ax1.plot(portfolio_nav.index, portfolio_nav.values,
                        lw=1.5, color="#1f77b4")
                ax1.set_ylabel("Net Value")
                ax1.set_title("Market Regime Timeline", fontsize=14, fontweight="bold")
                ax1.grid(True, alpha=0.3)

            # 状态颜色
            n_states = regime_series.nunique()
            colors = plt.cm.Set2(np.linspace(0, 1, max(n_states, 3)))

            for state in range(n_states):
                mask = regime_series == state
                if mask.any():
                    state_dates = regime_series[mask].index
                    for date in state_dates:
                        ax2.axvspan(
                            date, date + pd.Timedelta(days=20),
                            alpha=0.5, color=colors[state],
                            label=f"State {state}" if date == state_dates[0] else ""
                        )

            ax2.set_xlabel("Date")
            ax2.set_ylabel("Regime")
            ax2.legend(loc="upper right", fontsize=8)

            plt.tight_layout()
            if save:
                plt.savefig(
                    self.figures_dir / "regime_timeline.png",
                    dpi=self.dpi, bbox_inches="tight"
                )
            return fig
        except ImportError:
            return None

    def plot_performance_comparison(self,
                                    results: Dict[str, pd.Series],
                                    title: str = "Strategy Comparison",
                                    save: bool = True) -> object:
        """
        绘制多个策略的累计收益对比
        results: {strategy_name: nav_series}
        """
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(14, 7))

            for name, nav in results.items():
                ax.plot(nav.index, nav.values, lw=1.5, label=name)

            ax.axhline(y=1.0, color="black", ls="--", lw=0.5, alpha=0.5)
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_xlabel("Date")
            ax.set_ylabel("Net Value")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            if save:
                plt.savefig(
                    self.figures_dir / "strategy_comparison.png",
                    dpi=self.dpi, bbox_inches="tight"
                )
            return fig
        except ImportError:
            return None

    # ============================================================
    # 表格输出
    # ============================================================

    def save_metrics_table(self, metrics: Dict,
                           filename: str = "performance_metrics.csv"):
        """保存绩效指标表"""
        # 展平metrics
        flat_metrics = {}
        for k, v in metrics.items():
            if not isinstance(v, (dict, list, pd.Series, pd.DataFrame)):
                flat_metrics[k] = v

        df = pd.DataFrame([flat_metrics])
        path = self.tables_dir / filename
        df.to_csv(path, index=False)
        print(f"指标已保存至 {path}")

    def save_factor_ic_table(self, ic_df: pd.DataFrame,
                             filename: str = "factor_ic.csv"):
        """保存因子IC表"""
        path = self.tables_dir / filename
        ic_df.to_csv(path)
        print(f"因子IC表已保存至 {path}")

    def save_backtest_returns(self,
                              returns: pd.DataFrame,
                              filename: str = "backtest_returns.csv"):
        """保存回测收益序列"""
        path = self.tables_dir / filename
        returns.to_csv(path)
        print(f"回测收益已保存至 {path}")

    # ============================================================
    # HTML/Markdown 报告
    # ============================================================

    def generate_summary_markdown(self, backtest_results: Dict,
                                  factor_ic: pd.DataFrame,
                                  attribution_report: Dict,
                                  filename: str = "SUMMARY.md") -> str:
        """生成Markdown格式的摘要报告"""
        lines = []
        lines.append("# 动态因子轮动策略 — 回测报告\n")
        lines.append(f"**生成日期**: {pd.Timestamp.now().strftime('%Y-%m-%d')}\n")

        # 回测指标
        lines.append("## 1. 回测绩效\n")
        ret = backtest_results.get("returns", pd.DataFrame())
        if not ret.empty:
            nav = backtest_results.get("nav", pd.Series())
            total_ret = nav.iloc[-1] - 1 if len(nav) > 0 else 0
            n_years = len(ret) / 12.0
            ann_ret = (1 + total_ret) ** (1 / max(n_years, 0.5)) - 1
            ann_vol = ret["net_return"].std() * np.sqrt(12)
            sharpe = (ann_ret - 0.025) / ann_vol if ann_vol > 0 else 0

            lines.append(f"| 指标 | 值 |")
            lines.append(f"|------|----|")
            lines.append(f"| 总收益 | {total_ret:.2%} |")
            lines.append(f"| 年化收益 | {ann_ret:.2%} |")
            lines.append(f"| 年化波动 | {ann_vol:.2%} |")
            lines.append(f"| Sharpe | {sharpe:.3f} |")

        # 因子IC
        lines.append("\n## 2. 因子IC分析\n")
        if not factor_ic.empty:
            lines.append("| 因子 | Rank IC Mean | Rank IC IR | IC正比率 |")
            lines.append("|------|-------------|-----------|---------|")
            for factor, row in factor_ic.head(10).iterrows():
                lines.append(
                    f"| {factor} | {row.get('rank_ic_mean', 0):.4f} | "
                    f"{row.get('rank_ic_ir', 0):.3f} | "
                    f"{row.get('rank_ic_pos_ratio', 0):.1%} |"
                )

        # 归因
        lines.append("\n## 3. 归因分析\n")
        if "rotation_attribution" in attribution_report:
            rot = attribution_report["rotation_attribution"]
            if rot:
                lines.append(f"- 轮动Alpha: {rot.get('rotation_alpha', 0):.4f}")
                lines.append(f"- 轮动IR: {rot.get('rotation_ir', 0):.3f}")

        md_content = "\n".join(lines)
        path = Path(filename)
        path.write_text(md_content, encoding="utf-8")
        print(f"报告已保存至 {path}")

        return md_content
