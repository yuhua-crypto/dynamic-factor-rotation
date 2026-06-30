"""
绩效分析模块
============
计算策略的核心绩效指标:

收益指标:
- 累计收益、年化收益
- 月度/年度收益
- 超额收益 (vs 基准)

风险指标:
- 年化波动率
- 最大回撤 (含回撤区间)
- 下行波动率
- VaR / CVaR

风险调整收益:
- Sharpe Ratio
- Calmar Ratio
- Sortino Ratio
- Information Ratio
- Omega Ratio

交易指标:
- 换手率
- 交易成本占比
- 持仓集中度

时序分析:
- 滚动1年Sharpe
- 滚动1年收益
- 月度收益热力图数据
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


class PerformanceAnalyzer:
    """
    绩效分析器
    """

    def __init__(self, risk_free_rate: float = 0.025):
        self.rf = risk_free_rate

    # ============================================================
    # 核心指标计算
    # ============================================================

    def compute_all(self, returns: pd.Series,
                    benchmark_returns: Optional[pd.Series] = None,
                    turnovers: Optional[pd.Series] = None) -> Dict:
        """
        计算所有绩效指标
        """
        metrics = {}

        # 收益指标
        metrics.update(self.compute_return_metrics(returns))

        # 风险指标
        metrics.update(self.compute_risk_metrics(returns))

        # 风险调整收益
        metrics.update(self.compute_risk_adjusted(returns))

        # 超额收益 (vs 基准)
        if benchmark_returns is not None:
            metrics.update(self.compute_excess_metrics(
                returns, benchmark_returns
            ))

        # 交易指标
        if turnovers is not None:
            metrics.update(self.compute_trading_metrics(turnovers))

        return metrics

    # ============================================================
    # 收益指标
    # ============================================================

    def compute_return_metrics(self, returns: pd.Series) -> Dict:
        """收益指标"""
        if len(returns) == 0:
            return {}

        n_periods = len(returns)
        n_years = n_periods / 12.0  # 假设月频

        cumulative = (1 + returns).prod() - 1
        annual_return = (1 + cumulative) ** (1.0 / max(n_years, 0.5)) - 1.0

        # 正收益率
        win_rate = (returns > 0).mean()

        # 平均收益
        avg_return = returns.mean()

        # 收益偏度和峰度
        skewness = returns.skew()
        kurtosis = returns.kurtosis()

        return {
            "cumulative_return": cumulative,
            "annual_return": annual_return,
            "avg_monthly_return": avg_return,
            "win_rate": win_rate,
            "return_skewness": skewness,
            "return_kurtosis": kurtosis,
        }

    # ============================================================
    # 风险指标
    # ============================================================

    def compute_risk_metrics(self, returns: pd.Series) -> Dict:
        """风险指标"""
        if len(returns) == 0:
            return {}

        annual_vol = returns.std() * np.sqrt(12)

        # 下行波动率
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_vol = downside_returns.std() * np.sqrt(12)
        else:
            downside_vol = 0.0

        # 最大回撤
        nav = (1 + returns).cumprod()
        cummax = nav.cummax()
        drawdown = (nav - cummax) / cummax
        max_dd = drawdown.min()
        max_dd_end = drawdown.idxmin() if len(drawdown) > 0 else None

        # 最大回撤开始日期
        if max_dd_end is not None:
            peak = cummax.loc[:max_dd_end].idxmax()
            max_dd_start = peak
            # 恢复日期
            recovery_mask = (nav.loc[max_dd_end:] >= cummax.loc[max_dd_end])
            if recovery_mask.any():
                max_dd_recovery = recovery_mask[recovery_mask].index[0]
            else:
                max_dd_recovery = None
        else:
            max_dd_start = None
            max_dd_recovery = None

        # VaR (95%)
        var_95 = returns.quantile(0.05)

        # CVaR (Expected Shortfall)
        cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95

        return {
            "annual_volatility": annual_vol,
            "downside_volatility": downside_vol,
            "max_drawdown": max_dd,
            "max_dd_start": max_dd_start,
            "max_dd_end": max_dd_end,
            "max_dd_recovery": max_dd_recovery,
            "var_95": var_95,
            "cvar_95": cvar_95,
        }

    # ============================================================
    # 风险调整收益
    # ============================================================

    def compute_risk_adjusted(self, returns: pd.Series) -> Dict:
        """风险调整收益"""
        if len(returns) == 0:
            return {}

        n_years = len(returns) / 12.0
        annual_return = (1 + (1 + returns).prod() - 1) ** (1.0 / max(n_years, 0.5)) - 1.0
        annual_vol = returns.std() * np.sqrt(12)

        excess_return = annual_return - self.rf

        # Sharpe
        sharpe = excess_return / annual_vol if annual_vol > 0 else 0

        # Calmar
        nav = (1 + returns).cumprod()
        cummax = nav.cummax()
        max_dd = ((nav - cummax) / cummax).min()
        calmar = annual_return / abs(max_dd) if max_dd != 0 else 0

        # Sortino
        downside_std = returns[returns < 0].std() * np.sqrt(12)
        sortino = excess_return / downside_std if downside_std and downside_std > 0 else 0

        return {
            "sharpe_ratio": sharpe,
            "calmar_ratio": calmar,
            "sortino_ratio": sortino,
        }

    # ============================================================
    # 超额收益
    # ============================================================

    def compute_excess_metrics(self, portfolio_returns: pd.Series,
                               benchmark_returns: pd.Series) -> Dict:
        """相对基准的指标"""
        # 对齐
        aligned = pd.DataFrame({
            "port": portfolio_returns,
            "bench": benchmark_returns
        }).dropna()

        if len(aligned) == 0:
            return {}

        excess = aligned["port"] - aligned["bench"]

        # 信息比率
        ir = excess.mean() / excess.std() * np.sqrt(12) if excess.std() > 0 else 0

        # 超额收益
        cumulative_excess = (1 + excess).prod() - 1

        # 跟踪误差
        tracking_error = excess.std() * np.sqrt(12)

        # 超额胜率
        win_rate_vs_bench = (excess > 0).mean()

        # Alpha (简化: 超额收益均值)
        alpha = excess.mean() * 12  # 年化

        return {
            "information_ratio": ir,
            "cumulative_excess": cumulative_excess,
            "tracking_error": tracking_error,
            "win_rate_vs_bench": win_rate_vs_bench,
            "annual_alpha": alpha,
        }

    # ============================================================
    # 交易指标
    # ============================================================

    def compute_trading_metrics(self, turnovers: pd.Series) -> Dict:
        """交易相关指标"""
        if len(turnovers) == 0:
            return {}

        return {
            "avg_turnover": turnovers.mean(),
            "max_turnover": turnovers.max(),
            "annual_turnover": turnovers.sum(),  # 年化换手率
        }

    # ============================================================
    # 滚动指标
    # ============================================================

    def compute_rolling_metrics(self, returns: pd.Series,
                                window_months: int = 12) -> pd.DataFrame:
        """
        滚动指标
        返回: DataFrame with rolling sharpe, return, vol
        """
        min_periods = max(3, window_months // 2)

        rolling_ret = returns.rolling(window_months, min_periods=min_periods).apply(
            lambda x: (1 + x).prod() - 1
        )

        rolling_vol = returns.rolling(window_months, min_periods=min_periods).std() * np.sqrt(12)

        rolling_sharpe = (rolling_ret - self.rf * window_months / 12) / (
            rolling_vol / np.sqrt(12) * np.sqrt(window_months)
        )

        rolling_max_dd = returns.rolling(window_months, min_periods=min_periods).apply(
            lambda x: self._max_drawdown(x)
        )

        result = pd.DataFrame({
            "rolling_return": rolling_ret,
            "rolling_vol": rolling_vol,
            "rolling_sharpe": rolling_sharpe,
            "rolling_max_dd": rolling_max_dd,
        })

        return result

    @staticmethod
    def _max_drawdown(returns):
        """计算最大回撤"""
        if len(returns) < 2:
            return 0.0
        nav = (1 + pd.Series(returns)).cumprod()
        cummax = nav.cummax()
        dd = (nav - cummax) / cummax
        return dd.min()

    # ============================================================
    # 月度收益矩阵
    # ============================================================

    def compute_monthly_heatmap(self, returns: pd.Series) -> pd.DataFrame:
        """
        构建月度收益矩阵 (用于热力图)
        行=年份, 列=月份
        """
        df = pd.DataFrame({
            "return": returns,
            "year": returns.index.year,
            "month": returns.index.month,
        })

        heatmap = df.pivot_table(
            values="return",
            index="year",
            columns="month",
            aggfunc="sum"
        )

        return heatmap

    # ============================================================
    # 年度统计
    # ============================================================

    def compute_annual_stats(self, returns: pd.Series) -> pd.DataFrame:
        """年度收益统计"""
        df = pd.DataFrame({
            "return": returns,
            "year": returns.index.year,
        })

        annual = df.groupby("year")["return"].agg([
            ("annual_return", lambda x: (1 + x).prod() - 1),
            ("monthly_vol", "std"),
            ("win_months", lambda x: (x > 0).sum()),
            ("total_months", "count"),
        ])
        annual["annual_vol"] = annual["monthly_vol"] * np.sqrt(12)
        annual["sharpe"] = (
            annual["annual_return"] - self.rf
        ) / annual["annual_vol"].replace(0, np.nan)

        return annual

    # ============================================================
    # 综合报告打印
    # ============================================================

    def print_report(self, metrics: Dict):
        """格式化打印绩效报告"""
        print("\n" + "=" * 60)
        print("  PERFORMANCE REPORT")
        print("=" * 60)

        sections = [
            ("Returns", [
                "cumulative_return", "annual_return",
                "avg_monthly_return", "win_rate"
            ]),
            ("Risk", [
                "annual_volatility", "downside_volatility",
                "max_drawdown", "var_95", "cvar_95"
            ]),
            ("Risk-Adjusted", [
                "sharpe_ratio", "calmar_ratio", "sortino_ratio"
            ]),
            ("vs Benchmark", [
                "information_ratio", "cumulative_excess",
                "tracking_error", "annual_alpha"
            ]),
        ]

        for section_name, keys in sections:
            print(f"\n  [{section_name}]")
            for k in keys:
                if k in metrics and metrics[k] is not None:
                    v = metrics[k]
                    if isinstance(v, float):
                        if "ratio" in k or "sharpe" in k:
                            print(f"    {k:<25s}: {v:>10.3f}")
                        elif "rate" in k or "win" in k:
                            print(f"    {k:<25s}: {v:>10.1%}")
                        else:
                            print(f"    {k:<25s}: {v:>10.2%}")
                    else:
                        print(f"    {k:<25s}: {str(v):>10s}")

        print("=" * 60)
