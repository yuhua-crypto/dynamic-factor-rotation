"""
动量因子 (Momentum Factors) — 多尺度
=====================================
经典的动量效应，但构建了4个不同时间尺度的因子:
- ret_1m: 短期动量 (21交易日 ≈ 1月)
- ret_3m: 中期动量 (63交易日 ≈ 3月)
- ret_12m_1m: 长期动量剔除短期反转 (252交易日，跳过最近21日)
- ret_1m_reversal: 超短期反转 (5交易日)

设计理念:
不同尺度的动量捕捉不同市场参与者的行为模式:
- 超短期反转: 流动性提供者获利
- 短期动量: 趋势跟随者
- 中期动量: 机构调仓效应
- 长期动量剔除短期: 基本面趋势 (学术标准定义)

性能优化: 使用groupby().shift()替代apply(lambda: pct_change)，完全向量化
"""

import pandas as pd
import numpy as np
from .base import FactorBase


def _group_pct_change(df, col, period):
    """向量化: 分组计算pct_change = (close - shift(period)) / shift(period)"""
    df = df.sort_values(["code", "date"])
    shifted = df.groupby("code")[col].shift(period)
    result = (df[col] - shifted) / shifted
    result.index = df.set_index(["code", "date"]).index
    return result


class Ret1MMomentum(FactorBase):
    """短期动量因子 (21个交易日)"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("ret_1m", "momentum", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        ret_1m = _group_pct_change(df, "close", 21)
        return ret_1m.clip(lower=-0.8, upper=2.0)


class Ret3MMomentum(FactorBase):
    """中期动量因子 (63个交易日)"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("ret_3m", "momentum", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        ret_3m = _group_pct_change(df, "close", 63)
        return ret_3m.clip(lower=-0.9, upper=3.0)


class Ret12M1MMomentum(FactorBase):
    """长期动量因子 (252交易日，剔除最近21日)"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("ret_12m_1m", "momentum", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        ret_252 = _group_pct_change(df, "close", 252)
        ret_21 = _group_pct_change(df, "close", 21)
        # 12m-1m = ret_252 - 0.5*ret_21
        result = ret_252 - ret_21 * 0.5
        return result.clip(lower=-0.9, upper=4.0)


class ShortReversal(FactorBase):
    """超短期反转因子 (5个交易日)"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("ret_1m_reversal", "momentum", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        ret_5d = _group_pct_change(df, "close", 5)
        # 反转: 取负号
        return (-ret_5d).clip(lower=-0.3, upper=0.3)
