"""
价值因子 (Value Factors)
=========================
EP, BP, SP, OCF/EV — 经典的估值指标，数值越大表示越被低估

因子定义:
- ep_ttm: 净利润TTM / 总市值 (earnings yield)
- bp: 净资产 / 总市值 (book-to-price)
- sp_ttm: 营业收入TTM / 总市值 (sales yield)
- ocf_ev: 经营性现金流 / 企业价值
"""

import pandas as pd
import numpy as np
from .base import FactorBase


class EPFactor(FactorBase):
    """
    EP因子 (Earnings Yield = 1/PE)
    净利润TTM / 总市值
    值越大 → 估值越低 → 预期收益越高
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("ep_ttm", "value", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])

        # 净利润TTM (从财务数据获取)
        net_profit = self._get_ttm_profit(df)

        # 总市值 (收盘价 * 总股本，用成交额/换手率估算)
        market_cap = self._estimate_market_cap(df)

        # EP = Net Profit TTM / Market Cap
        ep = net_profit / market_cap

        # 负值设为NaN (亏损公司EP无意义)
        ep = ep.where(ep > 0, np.nan)

        return ep.clip(lower=-1, upper=1)

    def _get_ttm_profit(self, df: pd.DataFrame) -> pd.Series:
        """获取TTM净利润"""
        if "net_profit" in df.columns:
            return df.set_index(["code", "date"])["net_profit"]
        elif "净利润" in df.columns:
            return pd.to_numeric(
                df.set_index(["code", "date"])["净利润"],
                errors="coerce"
            )
        else:
            raise ValueError("无法获取净利润数据")

    def _estimate_market_cap(self, df: pd.DataFrame) -> pd.Series:
        """估算总市值 (成交额/换手率*100 作为近似)"""
        if "amount" in df.columns and "turnover" in df.columns:
            turnover = df["turnover"].replace(0, np.nan)
            # 市值 ≈ 成交额 / 换手率 (换手率为百分比)
            mkt_cap = df["amount"] / (turnover / 100.0)
            mkt_cap = mkt_cap.clip(lower=1e8, upper=1e13)  # 合理范围
            return mkt_cap.reset_index(drop=True)
        else:
            # Fallback: 假设价格是主要的市值代理
            return df.set_index(["code", "date"])["close"] * 1e8


class BPFactor(FactorBase):
    """
    BP因子 (Book-to-Price = 1/PB)
    净资产 / 总市值
    值越大 → 估值越低
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("bp", "value", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        book_value = self._get_book_value(df)
        market_cap = self._estimate_market_cap(df)

        bp = book_value / market_cap
        bp = bp.where(bp > 0, np.nan)
        return bp.clip(lower=-1, upper=5)

    def _get_book_value(self, df: pd.DataFrame) -> pd.Series:
        if "net_assets" in df.columns:
            return df.set_index(["code", "date"])["net_assets"]
        elif "净资产" in df.columns:
            return pd.to_numeric(
                df.set_index(["code", "date"])["净资产"],
                errors="coerce"
            )
        else:
            # 如果无净资产数据，用收盘价作粗略代理
            return df.set_index(["code", "date"])["close"] * 0.5

    def _estimate_market_cap(self, df: pd.DataFrame) -> pd.Series:
        if "amount" in df.columns and "turnover" in df.columns:
            turnover = df["turnover"].replace(0, np.nan)
            mkt_cap = df["amount"] / (turnover / 100.0)
            return mkt_cap.clip(lower=1e8, upper=1e13).reset_index(drop=True)
        return df.set_index(["code", "date"])["close"] * 1e8


class SPFactor(FactorBase):
    """
    SP因子 (Sales Yield = 1/PS)
    营业收入TTM / 总市值
    值越大 → 估值越低
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("sp_ttm", "value", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        revenue = self._get_revenue(df)
        market_cap = self._estimate_market_cap(df)

        sp = revenue / market_cap
        sp = sp.where(sp > 0, np.nan)
        return sp.clip(lower=-1, upper=5)

    def _get_revenue(self, df: pd.DataFrame) -> pd.Series:
        if "revenue" in df.columns:
            return df.set_index(["code", "date"])["revenue"]
        elif "营业收入" in df.columns:
            return pd.to_numeric(
                df.set_index(["code", "date"])["营业收入"],
                errors="coerce"
            )
        else:
            return df.set_index(["code", "date"])["close"] * 0.3

    def _estimate_market_cap(self, df: pd.DataFrame) -> pd.Series:
        if "amount" in df.columns and "turnover" in df.columns:
            turnover = df["turnover"].replace(0, np.nan)
            mkt_cap = df["amount"] / (turnover / 100.0)
            return mkt_cap.clip(lower=1e8, upper=1e13).reset_index(drop=True)
        return df.set_index(["code", "date"])["close"] * 1e8


class OCFFactor(FactorBase):
    """
    OCF/EV因子
    经营性现金流 / 企业价值
    现金流相对于企业价值越高，估值越合理
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("ocf_ev", "value", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()

        ocf = self._get_ocf(df)
        ev = self._estimate_ev(df)

        ocf_ev = ocf / ev
        return ocf_ev.clip(lower=-1, upper=1)

    def _get_ocf(self, df: pd.DataFrame) -> pd.Series:
        if "ocf" in df.columns:
            return df.set_index(["code", "date"])["ocf"]
        elif "经营活动现金流净额" in df.columns:
            return pd.to_numeric(
                df.set_index(["code", "date"])["经营活动现金流净额"],
                errors="coerce"
            )
        else:
            return df.set_index(["code", "date"])["close"] * 0.05

    def _estimate_ev(self, df: pd.DataFrame) -> pd.Series:
        """
        EV = Market Cap + Total Debt - Cash
        简化: 用市值+负债-流动资产估算
        """
        mkt_cap = None
        if "amount" in df.columns and "turnover" in df.columns:
            turnover = df["turnover"].replace(0, np.nan)
            mkt_cap = df["amount"] / (turnover / 100.0)
            mkt_cap = mkt_cap.clip(lower=1e8, upper=1e13)
            mkt_cap.index = df.set_index(["code", "date"]).index
        else:
            mkt_cap = df.set_index(["code", "date"])["close"] * 1e8

        debt = pd.Series(0, index=mkt_cap.index)
        if "total_liabilities" in df.columns:
            debt = df.set_index(["code", "date"])["total_liabilities"].fillna(0)
        elif "总负债" in df.columns:
            debt = pd.to_numeric(
                df.set_index(["code", "date"])["总负债"],
                errors="coerce"
            ).fillna(0)

        return mkt_cap + debt * 0.5  # 简化EV
