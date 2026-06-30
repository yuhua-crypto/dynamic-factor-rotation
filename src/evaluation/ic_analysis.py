"""
IC分析模块 (Information Coefficient)
=====================================
因子评价的核心工具:
- Rank IC (Spearman): 因子值与未来收益的秩相关系数
- Pearson IC: 因子值与未来收益的线性相关系数
- IC衰减: 因子预测能力随时间衰减的速度
- IC_IR: IC的均值和标准差之比 (衡量因子稳定性)
- 滚动IC: IC随时间的变化趋势
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")


class ICAnalyzer:
    """
    IC分析器
    评估因子对未来收益的预测能力
    """

    def __init__(self):
        pass

    # ============================================================
    # 主接口
    # ============================================================

    def compute_ic(self, factor_values: pd.Series,
                   forward_returns: pd.Series,
                   method: str = "rank") -> pd.Series:
        """
        计算截面IC序列
        参数:
            factor_values: 因子值 (MultiIndex: code × date)
            forward_returns: 前向收益 (同MultiIndex)
            method: "rank" | "pearson"
        返回:
            IC序列 (index=date)
        """
        # 确保对齐
        aligned = pd.DataFrame({
            "factor": factor_values,
            "fwd_ret": forward_returns
        }).dropna()

        if method == "rank":
            ic = aligned.groupby("date").apply(
                lambda g: stats.spearmanr(g["factor"], g["fwd_ret"])[0]
                if len(g) >= 10 else np.nan
            )
        else:
            ic = aligned.groupby("date").apply(
                lambda g: stats.pearsonr(g["factor"], g["fwd_ret"])[0]
                if len(g) >= 10 else np.nan
            )

        return ic.dropna()

    def compute_ic_summary(self, factor_values: pd.Series,
                           forward_returns: pd.Series) -> Dict:
        """计算IC汇总统计"""
        rank_ic = self.compute_ic(factor_values, forward_returns, "rank")
        pearson_ic = self.compute_ic(factor_values, forward_returns, "pearson")

        summary = {}

        for name, ic_series in [("rank_ic", rank_ic), ("pearson_ic", pearson_ic)]:
            if len(ic_series) == 0:
                continue

            ic_mean = ic_series.mean()
            ic_std = ic_series.std()
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0
            ic_pos_ratio = (ic_series > 0).mean()
            ic_t_stat = ic_mean / (ic_std / np.sqrt(len(ic_series))) if ic_std > 0 else 0

            summary[name] = {
                "mean": ic_mean,
                "std": ic_std,
                "ir": ic_ir,
                "pos_ratio": ic_pos_ratio,
                "t_stat": ic_t_stat,
                "n_obs": len(ic_series),
            }

        return summary

    def compute_ic_decay(self, factor_values: pd.Series,
                         returns_data: pd.DataFrame,
                         periods: List[int] = None) -> pd.DataFrame:
        """
        IC衰减分析
        计算因子对不同持有期收益的IC
        参数:
            periods: [1, 5, 10, 20, 60] (1日, 1周, 2周, 1月, 3月)
        """
        if periods is None:
            periods = [1, 5, 10, 20, 60]

        results = {}
        for period in periods:
            # 计算前向期收益
            fwd_ret = returns_data.groupby("code")["close"].pct_change(
                period
            ).shift(-period)

            ic_summary = self.compute_ic_summary(factor_values, fwd_ret)
            results[f"T+{period}"] = ic_summary.get("rank_ic", {}).get("mean", np.nan)

        return pd.Series(results, name="ic_decay")

    def compute_rolling_ic(self, factor_values: pd.Series,
                           forward_returns: pd.Series,
                           window: int = 12) -> pd.Series:
        """
        滚动IC (用于观察因子有效性变化趋势)
        window: 滚动窗口月数
        """
        rank_ic = self.compute_ic(factor_values, forward_returns, "rank")

        if len(rank_ic) < window:
            return rank_ic

        rolling = rank_ic.rolling(window, min_periods=max(3, window // 2))
        rolling_ic_mean = rolling.mean()
        rolling_ic_std = rolling.std()

        result = pd.DataFrame({
            "ic": rank_ic,
            "ic_mean": rolling_ic_mean,
            "ic_vol": rolling_ic_std,
        })

        return result

    # ============================================================
    # 批量IC分析
    # ============================================================

    def analyze_all_factors(self, factors_df: pd.DataFrame,
                            forward_returns: pd.Series) -> pd.DataFrame:
        """
        对所有因子计算IC汇总
        返回: DataFrame, index=因子名, columns=IC指标
        """
        results = []
        for col in factors_df.columns:
            summary = self.compute_ic_summary(
                factors_df[col], forward_returns
            )
            row = {"factor": col}

            for ic_type in ["rank_ic", "pearson_ic"]:
                if ic_type in summary:
                    row.update({
                        f"{ic_type}_mean": summary[ic_type]["mean"],
                        f"{ic_type}_std": summary[ic_type]["std"],
                        f"{ic_type}_ir": summary[ic_type]["ir"],
                        f"{ic_type}_pos_ratio": summary[ic_type]["pos_ratio"],
                    })

            results.append(row)

        result_df = pd.DataFrame(results).set_index("factor")
        return result_df.sort_values("rank_ic_ir", ascending=False)


def print_ic_report(ic_df: pd.DataFrame):
    """格式化打印IC报告"""
    print("\n" + "=" * 80)
    print("因子IC分析报告")
    print("=" * 80)
    print(f"{'因子':<25} {'Rank IC Mean':>13} {'Rank IC IR':>11} "
          f"{'IC正比率':>9} {'Rank IC t':>10}")
    print("-" * 80)

    for factor, row in ic_df.iterrows():
        ic_mean = row.get("rank_ic_mean", np.nan)
        ic_ir = row.get("rank_ic_ir", np.nan)
        pos_ratio = row.get("rank_ic_pos_ratio", np.nan)
        t_stat = row.get("rank_ic_t_stat", np.nan) if hasattr(row, 'get') else np.nan

        # 显著性标记
        sig = ""
        if abs(ic_ir) > 0.5:
            sig = " ***"
        elif abs(ic_ir) > 0.3:
            sig = " **"
        elif abs(ic_ir) > 0.1:
            sig = " *"

        print(f"{factor:<25} {ic_mean:>13.4f} {ic_ir:>11.3f} "
              f"{pos_ratio:>9.1%} {t_stat:>10.2f}{sig}")

    print("-" * 80)
    print("*** p<0.01  ** p<0.05  * p<0.1")
