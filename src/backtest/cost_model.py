"""
交易成本模型
============
A股实际交易成本:
- 佣金: 0.03% (双边)
- 印花税: 0.05% (仅卖出)
- 滑点: 0.05% (双边, 冲击成本)
- 过户费: 0.001% (双边, 可忽略)

综合:
- 买入成本: commission + slippage = 0.08%
- 卖出成本: commission + stamp_duty + slippage = 0.13%
- 往返成本: ~0.21%
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple
import yaml


class CostModel:
    """
    A股交易成本模型
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        cost_cfg = config["backtest"]["cost"]

        self.commission = cost_cfg.get("commission", 0.0003)
        self.stamp_duty = cost_cfg.get("stamp_duty", 0.0005)
        self.slippage = cost_cfg.get("slippage", 0.0005)

    # ============================================================
    # 单边成本
    # ============================================================

    @property
    def buy_cost(self) -> float:
        """买入成本率"""
        return self.commission + self.slippage

    @property
    def sell_cost(self) -> float:
        """卖出成本率 (含印花税)"""
        return self.commission + self.stamp_duty + self.slippage

    @property
    def round_trip_cost(self) -> float:
        """往返成本率"""
        return self.buy_cost + self.sell_cost

    # ============================================================
    # 组合交易成本计算
    # ============================================================

    def compute_turnover_cost(self, turnover: pd.Series) -> pd.Series:
        """
        从换手率计算交易成本
        turnover: 每期换手率 (单边)
        成本 = turnover × round_trip_cost / 2
        """
        return turnover * self.round_trip_cost / 2

    def compute_rebalance_cost(self,
                               old_weights: pd.Series,
                               new_weights: pd.Series) -> float:
        """
        计算调仓交易成本
        成本 = Σ |new_w_i - old_w_i| × (buy_cost if buy else sell_cost)
        简化: 使用平均往返成本
        """
        # 对齐
        aligned = pd.DataFrame({
            "old": old_weights,
            "new": new_weights
        }).fillna(0)

        turnover = (aligned["new"] - aligned["old"]).abs().sum()

        return turnover * self.round_trip_cost / 2

    def compute_portfolio_cost_series(self,
                                      weight_history: pd.DataFrame) -> pd.Series:
        """
        计算组合调仓成本时间序列
        weight_history: DataFrame (date × stock_code)
        """
        costs = {}
        prev_weights = None

        for date, row in weight_history.iterrows():
            if prev_weights is not None:
                cost = self.compute_rebalance_cost(prev_weights, row)
            else:
                cost = row.abs().sum() * self.buy_cost  # 初始建仓
            costs[date] = cost
            prev_weights = row

        return pd.Series(costs, name="trading_cost")

    def adjust_return_for_cost(self, portfolio_return: float,
                               turnover: float) -> float:
        """从收益中扣除交易成本"""
        cost = turnover * self.round_trip_cost / 2
        return portfolio_return - cost

    def summary(self) -> Dict:
        """成本参数摘要"""
        return {
            "commission": f"{self.commission * 100:.3f}%",
            "stamp_duty": f"{self.stamp_duty * 100:.3f}%",
            "slippage": f"{self.slippage * 100:.3f}%",
            "buy_cost_bps": round(self.buy_cost * 10000, 1),
            "sell_cost_bps": round(self.sell_cost * 10000, 1),
            "round_trip_bps": round(self.round_trip_cost * 10000, 1),
        }
