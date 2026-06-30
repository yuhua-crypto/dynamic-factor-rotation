"""
流动性与规模因子 (Liquidity & Size Factors)
============================================
- ln_cap: 对数市值 (规模因子)
- turnover_1m: 换手率因子

规模效应 (Size Effect):
小盘股长期收益高于大盘股（在中国市场显著）

换手率效应:
异常高换手率通常意味着投机性交易，
低换手率股票长期表现更好

性能优化: groupby().rolling() 原生操作替代 apply(lambda: rolling)
"""

import pandas as pd
import numpy as np
from .base import FactorBase


class SizeFactor(FactorBase):
    """规模因子（对数市值）— 小市值 → 高得分"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("ln_cap", "liquidity", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        market_cap = self._estimate_market_cap(df)

        # 对数市值
        ln_cap = np.log(market_cap)

        # 小市值得高分 → 取负值
        result = -ln_cap
        return result

    def _estimate_market_cap(self, df: pd.DataFrame) -> pd.Series:
        """估算市值"""
        idx = df.set_index(["code", "date"]).index
        if "amount" in df.columns and "turnover" in df.columns:
            turnover = df["turnover"].replace(0, np.nan)
            mkt_cap = df["amount"] / (turnover / 100.0)
            mkt_cap = mkt_cap.clip(lower=5e7, upper=5e12)
            mkt_cap.index = idx
            return mkt_cap
        else:
            return df.set_index(["code", "date"])["close"] * 1e8


class TurnoverFactor(FactorBase):
    """换手率因子 (21日平均换手率) — 低换手率 → 高得分"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("turnover_1m", "liquidity", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])
        idx = df.set_index(["code", "date"]).index

        if "turnover" not in df.columns:
            if "amount" in df.columns:
                amount_series = pd.Series(
                    df.set_index(["code", "date"])["amount"].values, index=idx
                )
                proxy = amount_series / (
                    df.set_index(["code", "date"])["close"] * 1e8
                )
                return (-proxy).clip(lower=-0.5, upper=0.5)
            else:
                return pd.Series(0.0, index=idx)

        turnover = pd.Series(df["turnover"].values, index=idx)

        # 21日平均换手率 (向量化groupby.rolling)
        avg_turnover = turnover.groupby("code").rolling(
            21, min_periods=10
        ).mean()
        if isinstance(avg_turnover.index, pd.MultiIndex) and avg_turnover.index.nlevels > 2:
            avg_turnover.index = avg_turnover.index.droplevel(0)
        avg_turnover = avg_turnover.reindex(idx)

        # 取对数处理偏态分布
        log_turnover = np.log(avg_turnover.replace(0, np.nan))

        # 低换手得高分 → 取负
        result = -log_turnover
        return result.clip(lower=-5, upper=5)
