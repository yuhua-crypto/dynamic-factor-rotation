"""
情绪与另类因子 (Sentiment & Alternative Factors)
=================================================
基于市场微观结构的因子:
- amplitude_1m: 振幅因子 (高振幅 → 分歧大)
- volume_ratio: 量比因子 (放量 → 短期关注度高)
- price_position: 价格位置因子 (超买超卖)

这些因子与其他类别的因子相关性较低，
为因子组合提供独特的alpha来源。

性能优化: groupby().rolling() 原生操作替代 apply(lambda: rolling)
"""

import pandas as pd
import numpy as np
from .base import FactorBase


def _gb_rolling(series, window, min_periods, func):
    """向量化: groupby rolling 操作并清理MultiIndex"""
    gb = series.groupby("code")
    if func == "mean":
        result = gb.rolling(window, min_periods=min_periods).mean()
    elif func == "max":
        result = gb.rolling(window, min_periods=min_periods).max()
    elif func == "min":
        result = gb.rolling(window, min_periods=min_periods).min()
    elif func == "std":
        result = gb.rolling(window, min_periods=min_periods).std()
    else:
        raise ValueError(f"Unknown func: {func}")
    # 清理groupby.rolling多加的MultiIndex层级
    if isinstance(result.index, pd.MultiIndex) and result.index.nlevels > 2:
        result.index = result.index.droplevel(0)
    return result


class AmplitudeFactor(FactorBase):
    """振幅因子 — 过去21日平均振幅"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("amplitude_1m", "sentiment", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])
        idx = df.set_index(["code", "date"]).index

        if "high" in df.columns and "low" in df.columns:
            amplitude = pd.Series(
                (df["high"] - df["low"]) / df.groupby("code")["close"].shift(1),
                index=idx
            )
        elif "amplitude" in df.columns:
            amplitude = pd.Series(
                df.set_index(["code", "date"])["amplitude"] / 100.0,
                index=idx
            )
        else:
            ret = df.groupby("code")["close"].pct_change()
            ret.index = idx
            amplitude = ret.abs()

        # 21日平均振幅 (向量化)
        avg_amplitude = _gb_rolling(amplitude, 21, 10, "mean")
        avg_amplitude = avg_amplitude.reindex(idx)

        # 低振幅 → 高得分
        result = -avg_amplitude
        return result.clip(lower=-0.3, upper=0.3)


class VolumeRatioFactor(FactorBase):
    """量比因子 — 5日均量 / 20日均量"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("volume_ratio", "sentiment", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])
        idx = df.set_index(["code", "date"]).index

        if "volume" in df.columns:
            vol_series = pd.Series(df["volume"].values, index=idx)
        else:
            vol_series = pd.Series(
                df.set_index(["code", "date"]).get("amount", df["close"]).values,
                index=idx
            )

        # 向量化rolling
        vol_5d = _gb_rolling(vol_series, 5, 3, "mean")
        vol_20d = _gb_rolling(vol_series, 20, 10, "mean")

        ratio = vol_5d / vol_20d.replace(0, np.nan)
        result = (ratio - 1.0).reindex(idx)

        return result.clip(lower=-0.95, upper=5.0)


class PricePositionFactor(FactorBase):
    """价格位置因子 — (close - low) / (high - low)"""

    def __init__(self, config_path="config.yaml"):
        super().__init__("price_position", "sentiment", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])
        idx = df.set_index(["code", "date"]).index

        close = pd.Series(df["close"].values, index=idx)

        # 向量化rolling max/min
        high_60 = _gb_rolling(close, 60, 30, "max")
        low_60 = _gb_rolling(close, 60, 30, "min")

        denom = (high_60 - low_60).replace(0, np.nan)
        position = (close - low_60) / denom

        # 中心化: 0.5为中心，偏低(超卖)得正分
        result = 0.5 - position
        return result.clip(lower=-1, upper=1)
