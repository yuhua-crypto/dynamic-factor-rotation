"""
绩效归因模块
============
分解策略收益来源，回答"收益从哪来？"

归因方法:
1. 因子归因: 将组合收益分解为各因子暴露×因子收益
2. 行业归因: 行业配置贡献 vs 行业内选股贡献
3. 市场状态归因: 不同市场状态下的收益分解
4. 因子轮动归因: 因子权重变化带来的收益增减
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


class AttributionAnalyzer:
    """
    绩效归因分析器
    """

    def __init__(self):
        pass

    # ============================================================
    # 因子归因
    # ============================================================

    def factor_attribution(self,
                           portfolio_returns: pd.Series,
                           factor_exposures: pd.DataFrame,  # date × factor
                           factor_returns: pd.DataFrame) -> pd.DataFrame:
        """
        因子归因: 将组合收益分解为因子贡献

        组合收益 ≈ Σ(因子暴露 × 因子收益) + 特异收益

        参数:
            portfolio_returns: 组合收益时间序列
            factor_exposures: 每期因子暴露 (组合在各因子上的暴露)
            factor_returns: 每期因子收益 (例如: 因子多空收益)
        """
        if factor_exposures.empty or factor_returns.empty:
            return pd.DataFrame()

        # 对齐
        common_dates = (
            set(portfolio_returns.index) &
            set(factor_exposures.index) &
            set(factor_returns.index)
        )
        common_dates = sorted(common_dates)

        if len(common_dates) < 2:
            return pd.DataFrame()

        contributions = {}
        residuals = {}

        for date in common_dates:
            exposure = factor_exposures.loc[date]
            factor_ret = factor_returns.loc[date]

            # 因子贡献 = 暴露 × 因子收益
            contrib = exposure * factor_ret
            for f, v in contrib.items():
                contributions.setdefault(f, []).append({
                    "date": date, "value": v
                })

            # 特异收益 = 组合收益 - Σ(暴露×因子收益)
            predicted_ret = (exposure * factor_ret).sum()
            actual_ret = portfolio_returns.loc[date]
            residuals[date] = actual_ret - predicted_ret

        # 构建DataFrame
        contrib_df = pd.DataFrame()
        for factor, values in contributions.items():
            df = pd.DataFrame(values).set_index("date")["value"]
            contrib_df[factor] = df

        contrib_df["specific_return"] = pd.Series(residuals)

        return contrib_df

    # ============================================================
    # 行业归因
    # ============================================================

    def industry_attribution(self,
                             portfolio_weights: pd.DataFrame,
                             benchmark_weights: pd.DataFrame,
                             industry_returns: pd.DataFrame) -> Dict:
        """
        Brinson行业归因

        配置效应 = Σ(行业实际权重 - 行业基准权重) × 基准行业收益
        选股效应 = Σ(行业实际权重) × (实际行业收益 - 基准行业收益)
        """
        # 实现简化版
        allocation_effect = {}
        selection_effect = {}

        for date in portfolio_weights.index:
            if date not in benchmark_weights.index or date not in industry_returns.index:
                continue

            pw = portfolio_weights.loc[date]
            bw = benchmark_weights.loc[date]
            ir = industry_returns.loc[date]

            # 配置效应
            alloc = (pw - bw) * ir
            allocation_effect[date] = alloc.sum()

            # 选股效应 (简化: 无法分离, 合并到配置效应)
            selection_effect[date] = 0.0

        return {
            "allocation_effect": pd.Series(allocation_effect),
            "selection_effect": pd.Series(selection_effect),
        }

    # ============================================================
    # 市场状态归因
    # ============================================================

    def regime_attribution(self,
                           portfolio_returns: pd.Series,
                           regime_labels: pd.Series) -> pd.DataFrame:
        """
        不同市场状态下策略表现分析
        """
        df = pd.DataFrame({
            "return": portfolio_returns,
            "regime": regime_labels.reindex(
                portfolio_returns.index, method="ffill"
            )
        }).dropna()

        if len(df) == 0:
            return pd.DataFrame()

        results = []
        for regime, group in df.groupby("regime"):
            n_periods = len(group)
            avg_return = group["return"].mean()
            cum_return = (1 + group["return"]).prod() - 1
            win_rate = (group["return"] > 0).mean()
            volatility = group["return"].std() * np.sqrt(12)

            results.append({
                "regime": regime,
                "n_periods": n_periods,
                "avg_return": avg_return,
                "cumulative_return": cum_return,
                "win_rate": win_rate,
                "annual_volatility": volatility,
                "sharpe": (avg_return * 12 - 0.025) / volatility if volatility > 0 else 0,
            })

        result_df = pd.DataFrame(results).set_index("regime")
        return result_df.sort_values("cumulative_return", ascending=False)

    # ============================================================
    # 因子轮动归因
    # ============================================================

    def factor_rotation_attribution(self,
                                    factor_weights: pd.DataFrame,  # date × factor
                                    factor_returns: pd.DataFrame,
                                    benchmark_weights: pd.DataFrame = None) -> Dict:
        """
        因子轮动归因
        分析因子权重动态变化带来的收益影响

        动态收益 - 静态等权收益 = 因子轮动的附加值
        """
        dates = sorted(factor_weights.index)

        # 等权基准收益
        if benchmark_weights is not None:
            n_factors = factor_weights.shape[1]
            equal_weight = np.ones(n_factors) / n_factors

            dynamic_rets = []
            static_rets = []

            for date in dates:
                if date in factor_returns.index:
                    fr = factor_returns.loc[date]
                    fw_dyn = factor_weights.loc[date]
                    fw_static = pd.Series(equal_weight, index=fw_dyn.index)

                    # 对齐因子名
                    common = set(fr.index) & set(fw_dyn.index)
                    if len(common) > 0:
                        dynamic_rets.append(
                            (fw_dyn[list(common)] * fr[list(common)]).sum()
                        )
                        static_rets.append(
                            (fw_static[list(common)] * fr[list(common)]).sum()
                        )

            if dynamic_rets and static_rets:
                dynamic_series = pd.Series(dynamic_rets, index=dates[:len(dynamic_rets)])
                static_series = pd.Series(static_rets, index=dates[:len(static_rets)])
                rotation_value = dynamic_series - static_series

                return {
                    "dynamic_cumulative": (1 + dynamic_series).prod() - 1,
                    "static_cumulative": (1 + static_series).prod() - 1,
                    "rotation_alpha": rotation_value.mean() * 12,
                    "rotation_ir": (
                        rotation_value.mean() / rotation_value.std() * np.sqrt(12)
                        if rotation_value.std() > 0 else 0
                    ),
                    "rotation_series": rotation_value,
                }

        return {}

    # ============================================================
    # 综合归因报告
    # ============================================================

    def full_attribution_report(self,
                                portfolio_returns: pd.Series,
                                factor_exposures: pd.DataFrame,
                                factor_returns: pd.DataFrame,
                                factor_weights: pd.DataFrame,
                                regime_labels: pd.Series) -> Dict:
        """综合归因报告"""
        report = {}

        # 1. 因子归因
        print("计算因子归因...")
        report["factor_contributions"] = self.factor_attribution(
            portfolio_returns, factor_exposures, factor_returns
        )

        # 2. 市场状态归因
        print("计算市场状态归因...")
        report["regime_attribution"] = self.regime_attribution(
            portfolio_returns, regime_labels
        )

        # 3. 因子轮动归因
        print("计算因子轮动归因...")
        report["rotation_attribution"] = self.factor_rotation_attribution(
            factor_weights, factor_returns
        )

        # 4. 汇总
        self._print_attribution_summary(report)

        return report

    def _print_attribution_summary(self, report: Dict):
        """打印归因摘要"""
        print("\n" + "=" * 60)
        print("  绩效归因摘要")
        print("=" * 60)

        # 因子贡献排名
        if "factor_contributions" in report:
            fc = report["factor_contributions"]
            if not fc.empty:
                total_contrib = fc.sum()
                print("\n  因子贡献排名:")
                for factor, contrib in total_contrib.sort_values(
                    ascending=False
                ).items():
                    if factor != "specific_return":
                        print(f"    {factor:<25s}: {contrib:+.4f}")
                print(f"    {'特异收益':<25s}: "
                      f"{total_contrib.get('specific_return', 0):+.4f}")

        # 状态归因
        if "regime_attribution" in report:
            ra = report["regime_attribution"]
            if not ra.empty:
                print("\n  各市场状态表现:")
                for regime, row in ra.iterrows():
                    print(f"    状态{regime}: 累计收益={row['cumulative_return']:.2%}, "
                          f"胜率={row['win_rate']:.1%}")

        # 轮动归因
        if "rotation_attribution" in report:
            rot = report["rotation_attribution"]
            if rot:
                print(f"\n  因子轮动附加值:")
                print(f"    动态策略: {rot['dynamic_cumulative']:.2%}")
                print(f"    静态等权: {rot['static_cumulative']:.2%}")
                print(f"    轮动Alpha: {rot['rotation_alpha']:.2%}")
                print(f"    轮动IR: {rot['rotation_ir']:.3f}")
