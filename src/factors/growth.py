"""
成长因子 (Growth Factors)
==========================
- earnings_growth: 净利润同比增长率

注意: 成长因子的方向性因市场环境而异:
- 牛市中成长股表现好 (正相关)
- 熊市中价值股表现好 (成长因子负相关)
因此成长因子的方向需要结合市场状态判断
"""

import pandas as pd
import numpy as np
from .base import FactorBase


class EarningsGrowth(FactorBase):
    """
    盈利增长因子
    净利润同比增长率 (YoY)
    值越大 → 增长越快
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("earnings_growth", "growth", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        # 尝试直接获取同比增长率
        if "earnings_growth_yoy" in df.columns:
            growth = pd.to_numeric(
                df.set_index(["code", "date"])["earnings_growth_yoy"],
                errors="coerce"
            )
            return growth.clip(lower=-5, upper=10)

        if "净利润同比增长率" in df.columns:
            growth = pd.to_numeric(
                df.set_index(["code", "date"])["净利润同比增长率"],
                errors="coerce"
            )
            # 如果已经是百分比，转为小数
            if growth.abs().max() > 100:
                growth = growth / 100.0
            return growth.clip(lower=-5, upper=10)

        # 手动计算: 从净利润计算同比增长
        net_profit = self._get_net_profit(df)
        if net_profit is not None:
            # 按季度同比 (约252个交易日)
            growth = net_profit.groupby("code").apply(
                lambda x: x.pct_change(252)
            )
            if isinstance(growth, pd.DataFrame):
                growth = growth.iloc[:, 0]
            return growth.clip(lower=-5, upper=10)

        # Fallback: 用价格动量近似 (向量化)
        df = df.sort_values(["code", "date"])
        close = df.set_index(["code", "date"])["close"]
        shifted = close.groupby("code").shift(63)
        growth = (close - shifted) / shifted
        return growth.clip(lower=-0.5, upper=2.0)

    def _get_net_profit(self, df: pd.DataFrame):
        for c in ["net_profit", "净利润"]:
            if c in df.columns:
                return pd.to_numeric(
                    df.set_index(["code", "date"])[c],
                    errors="coerce"
                )
        return None
