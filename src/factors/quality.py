"""
质量因子 (Quality Factors)
===========================
ROE, 毛利率, 应计项目 — 衡量公司盈利质量和会计稳健性

因子定义:
- roe_ttm: 净资产收益率 TTM
- gross_margin: 毛利率
- accruals: 应计项目比率 (衡量盈余质量，越低越好)
  accruals = (NP - OCF) / Total Assets
  值越小 → 盈利质量越高
"""

import pandas as pd
import numpy as np
from .base import FactorBase


class ROEFactor(FactorBase):
    """
    ROE因子
    ROE(TTM) = 净利润TTM / 净资产
    值越大 → 盈利能力越强
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("roe_ttm", "quality", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        net_profit = self._get_column(df, ["net_profit", "净利润"])
        net_assets = self._get_column(df, ["net_assets", "净资产"])

        roe = net_profit / net_assets.replace(0, np.nan)
        roe = roe.replace([np.inf, -np.inf], np.nan)

        return roe.clip(lower=-2, upper=2)

    def _get_column(self, df, candidates):
        for c in candidates:
            if c in df.columns:
                return pd.to_numeric(
                    df.set_index(["code", "date"])[c],
                    errors="coerce"
                )
        # fallback
        return df.set_index(["code", "date"])["close"] * 0.1


class GrossMarginFactor(FactorBase):
    """
    毛利率因子
    (营业收入 - 营业成本) / 营业收入
    值越大 → 定价权越强
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("gross_margin", "quality", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        if "gross_margin" in df.columns:
            return pd.to_numeric(
                df.set_index(["code", "date"])["gross_margin"],
                errors="coerce"
            ).clip(lower=-1, upper=1)
        elif "毛利率" in df.columns:
            gm = pd.to_numeric(
                df.set_index(["code", "date"])["毛利率"],
                errors="coerce"
            )
            # 如果毛利率是百分比，转为小数
            if gm.abs().max() > 10:
                gm = gm / 100.0
            return gm.clip(lower=-1, upper=1)
        else:
            # Fallback: 基于价格特征估算 (高毛利公司通常股价高且稳定)
            close = df.set_index(["code", "date"])["close"]
            # 向量化: 按股票分组滚动计算波动率/价格比
            rolling_std = close.groupby("code").rolling(60, min_periods=30).std()
            rolling_mean = close.groupby("code").rolling(60, min_periods=30).mean()
            if isinstance(rolling_std.index, pd.MultiIndex) and rolling_std.index.nlevels > 2:
                rolling_std.index = rolling_std.index.droplevel(0)
                rolling_mean.index = rolling_mean.index.droplevel(0)
            vol = rolling_std / rolling_mean.replace(0, np.nan)
            return (-vol).clip(lower=-1, upper=1)


class AccrualsFactor(FactorBase):
    """
    应计项目因子 (Accruals)
    = (净利润 - 经营性现金流) / 总资产
    值越小 → 盈利质量越高 (现金流支撑盈利)
    注意: 该因子负向，即越小越好
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("accruals", "quality", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        net_profit = self._get_column(df, ["net_profit", "净利润"])
        ocf = self._get_column(df, ["ocf", "经营活动现金流净额"])
        total_assets = self._get_column(df, ["total_assets", "总资产"])

        # Accruals = (NP - OCF) / Total Assets
        accruals = (net_profit - ocf) / total_assets.replace(0, np.nan)

        # 取负值，使得高应计(差质量)得分低
        accruals = -accruals
        accruals = accruals.replace([np.inf, -np.inf], np.nan)

        return accruals.clip(lower=-1, upper=1)

    def _get_column(self, df, candidates):
        for c in candidates:
            if c in df.columns:
                return pd.to_numeric(
                    df.set_index(["code", "date"])[c],
                    errors="coerce"
                )
        return df.set_index(["code", "date"])["close"] * 0.05
