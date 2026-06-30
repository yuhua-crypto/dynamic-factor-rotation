"""
回测引擎 (Backtest Engine)
===========================
月频调仓的回测引擎，模拟真实的投资组合管理流程。

核心流程 (每月):
1. 获取当期因子得分和权重
2. 构建投资组合 (选股+赋权+约束)
3. 计算交易成本
4. 记录组合净值
5. 到下一个月

设计特点:
- 事件驱动 vs 向量化: 选择向量化 (月频不需要到日频精度)
- 复权处理: 使用后复权价格计算收益
- 分红处理: 后复权已包含分红
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple, Callable
from datetime import datetime, timedelta
import yaml
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from .portfolio import PortfolioConstructor
from .cost_model import CostModel


class BacktestEngine:
    """
    月频回测引擎
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        backtest_cfg = self.config["backtest"]
        self.rebalance_freq = backtest_cfg.get("rebalance_freq", "monthly")
        self.rebalance_day = backtest_cfg.get("rebalance_day", "first")

        self.portfolio_constructor = PortfolioConstructor(config_path)
        self.cost_model = CostModel(config_path)

        # 基准配置
        self.benchmark_name = self.config["data"]["universe"]

    # ============================================================
    # 主回测接口
    # ============================================================

    def run(self, daily_data: pd.DataFrame,
            factor_scores: pd.DataFrame,  # date × stock_code, 复合得分
            industry_map: Optional[pd.Series] = None,
            benchmark_returns: Optional[pd.Series] = None,
            start_date: str = None,
            end_date: str = None,
            verbose: bool = True) -> Dict:
        """
        执行回测

        参数:
            daily_data: 日线数据 (含必要字段)
            factor_scores: 每期的股票综合得分
            industry_map: 行业分类
            benchmark_returns: 基准日收益
            start_date, end_date: 回测区间

        返回:
            包含所有回测结果的字典
        """
        if verbose:
            print("=" * 60)
            print("开始回测...")
            print("=" * 60)

        # 准备数据
        daily_data = daily_data.copy()
        daily_data["date"] = pd.to_datetime(daily_data["date"])

        # 确定调仓日期
        rebalance_dates = self._get_rebalance_dates(
            daily_data, start_date, end_date
        )
        if verbose:
            print(f"调仓日期: {len(rebalance_dates)} 期")

        # 回测主循环
        portfolio_returns = []
        portfolio_nav = [1.0]
        weight_history = {}
        turnover_history = {}
        cost_history = {}
        holdings_history = {}

        current_weights = None

        # 确保factor_scores可用
        if isinstance(factor_scores.index, pd.MultiIndex):
            # MultiIndex [code, date] → 按date提取
            score_dates = pd.to_datetime(factor_scores.index.get_level_values("date").unique())
        else:
            score_dates = pd.to_datetime(factor_scores.index)

        for i, rebal_date in enumerate(rebalance_dates):
            rebal_date = pd.Timestamp(rebal_date)
            # 获取当期得分
            mask = score_dates <= rebal_date
            if mask.any():
                closest_date = score_dates[mask][-1]
                if isinstance(factor_scores.index, pd.MultiIndex):
                    scores = factor_scores.xs(closest_date, level="date")
                else:
                    scores = factor_scores.loc[closest_date]
            else:
                continue

            # 构建组合
            new_weights, turnover = self.portfolio_constructor.rebalance(
                scores=scores,
                old_weights=current_weights,
                universe_df=daily_data,
                industry_map=industry_map,
                date=rebal_date,
            )

            if len(new_weights) == 0:
                if verbose:
                    print(f"  {rebal_date.strftime('%Y-%m-%d')}: 无可用股票，跳过")
                continue

            # 记录
            weight_history[rebal_date] = new_weights
            turnover_history[rebal_date] = turnover

            # 计算交易成本
            cost = self.cost_model.compute_rebalance_cost(
                current_weights if current_weights is not None
                else pd.Series(dtype=float),
                new_weights
            )
            cost_history[rebal_date] = cost

            # 持仓收益 (从调仓日到下个调仓日)
            next_date = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else None
            period_return = self._compute_period_return(
                new_weights, daily_data, rebal_date, next_date
            )

            # 扣除成本
            net_return = period_return - cost
            portfolio_returns.append({
                "date": rebal_date,
                "gross_return": period_return,
                "cost": cost,
                "net_return": net_return,
            })

            portfolio_nav.append(portfolio_nav[-1] * (1 + net_return))
            holdings_history[rebal_date] = list(new_weights.index[:20])  # 前20持仓
            current_weights = new_weights

            if verbose and (i == 0 or i % 12 == 0):
                print(f"  {rebal_date.strftime('%Y-%m-%d')}: "
                      f"持仓{len(new_weights)}只, "
                      f"换手率{turnover:.1%}, "
                      f"净值{portfolio_nav[-1]:.4f}")

        # 汇总结果
        results = self._build_results(
            portfolio_returns, portfolio_nav, weight_history,
            turnover_history, cost_history, holdings_history,
            rebalance_dates, benchmark_returns
        )

        if verbose:
            self._print_summary(results)

        return results

    # ============================================================
    # 调仓日期
    # ============================================================

    def _get_rebalance_dates(self, daily_data: pd.DataFrame,
                             start_date: str = None,
                             end_date: str = None) -> List[pd.Timestamp]:
        """获取调仓日期列表"""
        all_dates = sorted(daily_data["date"].unique())
        all_dates = pd.DatetimeIndex(all_dates)

        if start_date:
            all_dates = all_dates[all_dates >= pd.Timestamp(start_date)]
        if end_date:
            all_dates = all_dates[all_dates <= pd.Timestamp(end_date)]

        if self.rebalance_freq == "monthly":
            # 每月第一个交易日 (或最后一个)
            dates_df = pd.DataFrame({"date": all_dates})
            dates_df["year_month"] = dates_df["date"].dt.to_period("M")

            if self.rebalance_day == "first":
                rebal_dates = dates_df.groupby("year_month")["date"].min()
            else:
                rebal_dates = dates_df.groupby("year_month")["date"].max()

            return sorted(rebal_dates.values)

        return sorted(all_dates)

    # ============================================================
    # 收益计算
    # ============================================================

    def _compute_period_return(self, weights: pd.Series,
                                daily_data: pd.DataFrame,
                                start_date,
                                end_date=None) -> float:
        """计算持仓期间收益"""
        stocks = weights.index.tolist()

        # 筛选相关数据
        mask = (
            daily_data["date"] > start_date
        ) & (
            daily_data["code"].isin(stocks)
        )
        if end_date is not None:
            mask = mask & (daily_data["date"] <= end_date)

        period_data = daily_data[mask]

        if len(period_data) == 0:
            return 0.0

        # 每只股票期间收益 (后复权收盘价)
        stock_returns = {}
        for code in stocks:
            code_data = period_data[period_data["code"] == code].sort_values("date")
            if len(code_data) >= 2:
                start_price = code_data["close"].iloc[0]
                end_price = code_data["close"].iloc[-1]
                if start_price > 0:
                    stock_returns[code] = end_price / start_price - 1.0
            elif len(code_data) == 1:
                # 只有一天，用当日涨跌
                stock_returns[code] = code_data["pct_change"].iloc[0] / 100.0

        # 组合加权收益
        total_return = 0.0
        total_weight = 0.0
        for code, w in weights.items():
            if code in stock_returns:
                total_return += w * stock_returns[code]
                total_weight += w

        if total_weight > 0:
            return total_return / total_weight
        return 0.0

    # ============================================================
    # 结果构建
    # ============================================================

    def _build_results(self, returns, nav, weights,
                       turnovers, costs, holdings,
                       dates, benchmark_returns) -> Dict:
        """构建完整结果字典"""
        if len(returns) == 0:
            return {"returns": pd.DataFrame(), "nav": pd.Series(), "weights": {}}
        returns_df = pd.DataFrame(returns)
        if "date" in returns_df.columns:
            returns_df = returns_df.set_index("date")
        nav_series = pd.Series(nav[1:], index=returns_df.index, name="nav")

        # 基准对比
        if benchmark_returns is not None:
            benchmark_returns = benchmark_returns.sort_index()
            # 对齐到调仓日
            bench_period = []
            for i, date in enumerate(returns_df.index):
                if i + 1 < len(returns_df.index):
                    end_date = returns_df.index[i + 1]
                else:
                    end_date = benchmark_returns.index[-1]
                period_bench = benchmark_returns.loc[
                    (benchmark_returns.index > date) &
                    (benchmark_returns.index <= end_date)
                ]
                if len(period_bench) > 0:
                    bench_period.append((1 + period_bench).prod() - 1)
                else:
                    bench_period.append(0.0)
            returns_df["benchmark_return"] = bench_period

            bench_nav = (1 + returns_df["benchmark_return"]).cumprod()
        else:
            bench_nav = None

        return {
            "returns": returns_df,
            "nav": nav_series,
            "benchmark_nav": bench_nav,
            "weights": weights,
            "turnovers": pd.Series(turnovers, name="turnover"),
            "costs": pd.Series(costs, name="cost"),
            "holdings": holdings,
            "rebalance_dates": dates,
        }

    def _print_summary(self, results: Dict):
        """打印回测摘要"""
        returns = results["returns"]
        nav = results["nav"]

        if len(returns) == 0 or len(nav) == 0:
            print("没有回测结果")
            return

        total_return = nav.iloc[-1] - 1.0
        n_years = len(returns) / 12.0
        annual_return = (nav.iloc[-1]) ** (1.0 / max(n_years, 0.5)) - 1.0
        annual_vol = returns["net_return"].std() * np.sqrt(12)

        # 最大回撤
        cummax = nav.cummax()
        drawdown = (nav - cummax) / cummax
        max_dd = drawdown.min()

        sharpe = (annual_return - 0.025) / annual_vol if annual_vol > 0 else 0
        calmar = annual_return / abs(max_dd) if max_dd != 0 else 0

        # 胜率
        win_rate = (returns["net_return"] > 0).mean()

        # 信息比率
        if "benchmark_return" in returns.columns:
            excess = returns["net_return"] - returns["benchmark_return"]
            ir = excess.mean() / excess.std() * np.sqrt(12) if excess.std() > 0 else 0
        else:
            ir = np.nan

        print(f"\n{'='*50}")
        print(f"  回测结果摘要")
        print(f"{'='*50}")
        print(f"  总收益:     {total_return:.2%}")
        print(f"  年化收益:   {annual_return:.2%}")
        print(f"  年化波动:   {annual_vol:.2%}")
        print(f"  Sharpe:     {sharpe:.3f}")
        print(f"  Calmar:     {calmar:.3f}")
        print(f"  IR:         {ir:.3f}")
        print(f"  最大回撤:   {max_dd:.2%}")
        print(f"  月胜率:     {win_rate:.1%}")
        print(f"  平均换手率: {results['turnovers'].mean():.1%}")
        print(f"{'='*50}")
