"""
Fama-MacBeth回归分析
=====================
经典的因子检验框架，两步法:
  Step 1 (时间序列): 对每只股票回归因子暴露，估计beta
  Step 2 (截面): 每期用收益对beta做截面回归，得到风险溢价

本模块的实现:
- 截面因子溢价估计 (简化版)
- 对每个因子在每期做截面回归: ret_i = α + γ * factor_i + ε
- 汇总各期系数得到因子溢价的时间序列
- 计算溢价均值和t统计量
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")


class FamaMacBeth:
    """
    Fama-MacBeth 截面回归分析
    """

    def __init__(self):
        pass

    # ============================================================
    # 单因子截面回归
    # ============================================================

    def single_factor(self, factor_values: pd.Series,
                      forward_returns: pd.Series) -> Dict:
        """
        单因子Fama-MacBeth
        每期截面回归: r_i = γ_0 + γ_1 * factor_i + ε_i
        """
        aligned = pd.DataFrame({
            "factor": factor_values,
            "ret": forward_returns
        }).dropna()

        premiums = []
        for date, group in aligned.groupby("date"):
            if len(group) < 30:
                continue

            X = np.column_stack([
                np.ones(len(group)),
                group["factor"].values
            ])
            y = group["ret"].values

            try:
                from numpy.linalg import lstsq
                beta, _, _, _ = lstsq(X, y)
                premiums.append({
                    "date": date,
                    "intercept": beta[0],
                    "premium": beta[1],
                })
            except Exception:
                continue

        if not premiums:
            return {"error": "无法计算截面回归"}

        premium_df = pd.DataFrame(premiums)

        # 统计检验
        premium_mean = premium_df["premium"].mean()
        premium_std = premium_df["premium"].std()
        n = len(premium_df)
        t_stat = premium_mean / (premium_std / np.sqrt(n)) if premium_std > 0 else 0
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))

        return {
            "premium_mean": premium_mean,
            "premium_std": premium_std,
            "t_stat": t_stat,
            "p_value": p_value,
            "annualized_premium": premium_mean * 12,  # 月频年化
            "n_periods": n,
            "premium_series": premium_df.set_index("date")["premium"],
        }

    # ============================================================
    # 多因子截面回归
    # ============================================================

    def multi_factor(self, factors_df: pd.DataFrame,
                     forward_returns: pd.Series) -> pd.DataFrame:
        """
        多因子Fama-MacBeth
        每期: r_i = γ_0 + Σ γ_k * factor_{i,k} + ε_i
        返回各因子的风险溢价和时间序列
        """
        # 对齐
        aligned = pd.concat([
            factors_df,
            forward_returns.rename("fwd_ret")
        ], axis=1).dropna()

        factors = factors_df.columns.tolist()
        premiums_list = {f: [] for f in factors}

        for date in aligned.index.get_level_values("date").unique():
            group = aligned.xs(date, level="date")
            if len(group) < len(factors) * 5:
                continue

            X = np.column_stack([
                np.ones(len(group)),
                group[factors].values
            ])
            y = group["fwd_ret"].values
            valid = ~np.isnan(y) & ~np.isnan(X).any(axis=1)

            if valid.sum() < len(factors) * 3:
                continue

            try:
                from numpy.linalg import lstsq
                beta, _, _, _ = lstsq(X[valid], y[valid])

                for i, f in enumerate(factors):
                    premiums_list[f].append({
                        "date": date,
                        "premium": beta[i + 1],
                    })
            except Exception:
                continue

        # 汇总
        results = []
        for f in factors:
            if not premiums_list[f]:
                continue

            df = pd.DataFrame(premiums_list[f])
            premium_mean = df["premium"].mean()
            premium_std = df["premium"].std()
            n = len(df)
            t_stat = premium_mean / (premium_std / np.sqrt(n)) if premium_std > 0 else 0

            results.append({
                "factor": f,
                "premium_mean": premium_mean,
                "premium_std": premium_std,
                "t_stat": t_stat,
                "annualized_premium": premium_mean * 12,
                "n_periods": n,
            })

        return pd.DataFrame(results).set_index("factor").sort_values(
            "t_stat", ascending=False
        )

    # ============================================================
    # 报告
    # ============================================================

    def print_report(self, results_df: pd.DataFrame):
        """打印多因子FM回归报告"""
        print("\n" + "=" * 70)
        print("Fama-MacBeth 多因子截面回归结果")
        print("=" * 70)
        print(f"{'因子':<25} {'溢价(月)':>10} {'年化溢价':>10} "
              f"{'t值':>8} {'显著性':>8}")
        print("-" * 70)

        for factor, row in results_df.iterrows():
            sig = ""
            if abs(row["t_stat"]) > 2.58:
                sig = "***"
            elif abs(row["t_stat"]) > 1.96:
                sig = "**"
            elif abs(row["t_stat"]) > 1.64:
                sig = "*"

            print(f"{factor:<25} {row['premium_mean']:>10.4f} "
                  f"{row['annualized_premium']:>10.4f} "
                  f"{row['t_stat']:>8.2f} {sig:>8}")

        print("-" * 70)
        print("*** 1%  ** 5%  * 10% 显著性水平")
