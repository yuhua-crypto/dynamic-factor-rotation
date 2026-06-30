"""
分层回测分析 (Layer / Quantile Analysis)
========================================
按因子值将股票分为N层，计算每层的等权收益:
- 验证因子的单调性 (因子值越大，收益越高/越低)
- 计算Top-Bottom多空收益
- 分析各层的收益特征

这是检验因子有效性的关键手段:
一个好的因子应该呈现单调的分层收益特征。
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")


class LayerAnalyzer:
    """
    分层回测分析器
    将股票按因子值分为N组，计算各组收益
    """

    def __init__(self, n_groups: int = 5):
        self.n_groups = n_groups

    # ============================================================
    # 主接口
    # ============================================================

    def analyze(self, factor_values: pd.Series,
                forward_returns: pd.Series,
                n_groups: int = None) -> pd.DataFrame:
        """
        分层回测
        返回每组的平均前向收益
        """
        if n_groups is None:
            n_groups = self.n_groups

        aligned = pd.DataFrame({
            "factor": factor_values,
            "fwd_ret": forward_returns
        }).dropna()

        if len(aligned) < n_groups * 10:
            raise ValueError(f"数据量不足: {len(aligned)} 条")

        # 按日期对每期截面分组
        results = []
        for date, group in aligned.groupby("date"):
            if len(group) < n_groups * 2:
                continue

            # 按因子值排序分组
            group = group.sort_values("factor")
            # 使用百分位排名分组 (避免qcut的duplicate edge问题)
            group["rank_pct"] = group["factor"].rank(pct=True)
            try:
                group["group"] = pd.cut(
                    group["rank_pct"], bins=n_groups,
                    labels=[f"Q{i+1}" for i in range(n_groups)]
                )
            except ValueError:
                # 数据分布极端时回退
                group["group"] = "Q3"

            # 每组平均收益
            layer_ret = group.groupby("group")["fwd_ret"].mean()
            layer_ret.name = date
            results.append(layer_ret)

        if not results:
            raise ValueError("没有足够数据做分层分析")

        result_df = pd.DataFrame(results)
        return result_df

    def analyze_with_ic(self, factor_values: pd.Series,
                        forward_returns: pd.Series) -> Dict:
        """
        综合分层分析 (含统计检验)
        """
        layer_returns = self.analyze(factor_values, forward_returns)

        n = self.n_groups
        summary = {
            "layer_returns": layer_returns,
            "mean_returns": layer_returns.mean(),
            "std_returns": layer_returns.std(),
            "sharpe": layer_returns.mean() / layer_returns.std() * np.sqrt(12),
            "top_bottom_spread": layer_returns[f"Q{n}"].mean()
                                 - layer_returns["Q1"].mean(),
            "monotonic_score": self._monotonic_score(layer_returns),
            "win_rate": (layer_returns[f"Q{n}"] > layer_returns["Q1"]).mean(),
        }

        # Top-bottom 多空收益统计
        spread = layer_returns[f"Q{n}"] - layer_returns["Q1"]
        summary["spread_t_stat"] = (
            spread.mean() / spread.std() * np.sqrt(len(spread))
            if spread.std() > 0 else 0
        )

        return summary

    def _monotonic_score(self, layer_returns: pd.DataFrame) -> float:
        """
        单调性得分
        检查分组收益是否呈单调递增/递减
        """
        means = layer_returns.mean().values
        n = len(means)

        if n < 2:
            return 0.0

        # 统计相邻组之间的正差异对数
        diffs = np.diff(means)
        pos_diffs = (diffs > 0).sum()
        neg_diffs = (diffs < 0).sum()

        # 如果全部递增或全部递减 → 得分1.0
        if pos_diffs == n - 1 or neg_diffs == n - 1:
            return 1.0
        elif max(pos_diffs, neg_diffs) >= n / 2:
            return 0.5
        else:
            return 0.0

    # ============================================================
    # 批量分层分析
    # ============================================================

    def analyze_all_factors(self, factors_df: pd.DataFrame,
                            forward_returns: pd.Series,
                            n_groups: int = 5) -> pd.DataFrame:
        """
        对所有因子进行分层分析
        """
        results = []
        for col in factors_df.columns:
            try:
                analysis = self.analyze_with_ic(
                    factors_df[col], forward_returns
                )
                results.append({
                    "factor": col,
                    "top_bottom_spread": analysis["top_bottom_spread"],
                    "spread_t_stat": analysis["spread_t_stat"],
                    "monotonic_score": analysis["monotonic_score"],
                    "long_win_rate": analysis["win_rate"],
                    "top_sharpe": analysis["sharpe"].get(f"Q{n_groups}", np.nan),
                    "bottom_sharpe": analysis["sharpe"].get("Q1", np.nan),
                })
            except Exception as e:
                pass  # skip failed factors

        if not results:
            return pd.DataFrame()
        result_df = pd.DataFrame(results).set_index("factor")
        return result_df.sort_values("spread_t_stat", ascending=False)


def plot_layer_returns(layer_returns: pd.DataFrame,
                       title: str = "Layer Returns"):
    """绘制分层收益图 (需要matplotlib)"""
    try:
        import matplotlib.pyplot as plt

        cum_ret = (1 + layer_returns).cumprod()

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 左: 累计收益
        axes[0].set_title(f"{title} - Cumulative Returns")
        for col in cum_ret.columns:
            axes[0].plot(cum_ret.index, cum_ret[col].values, label=col, lw=1.5)
        axes[0].legend(loc="upper left", fontsize=8)
        axes[0].axhline(y=1, color="gray", ls="--", lw=0.5)
        axes[0].grid(True, alpha=0.3)

        # 右: 平均收益柱状图
        mean_ret = layer_returns.mean()
        colors = ["#d73027" if i == len(mean_ret) - 1
                  else "#4575b4" if i == 0
                  else "#91bfdb"
                  for i in range(len(mean_ret))]
        axes[1].bar(mean_ret.index, mean_ret.values, color=colors, edgecolor="black")
        axes[1].set_title(f"{title} - Mean Returns by Group")
        axes[1].axhline(y=0, color="gray", ls="--")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig
    except ImportError:
        return None
