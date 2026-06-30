"""
波动率因子 (Volatility Factors)
================================
- vol_1m: 历史波动率 (21交易日)
- idiosyncratic_vol: 特质波动率 (CAPM残差的波动率)

低波动率异象 (Low Volatility Anomaly):
实证发现低波动率股票未来收益高于高波动率股票，
与CAPM预测相反。这是量化投资中最稳健的异象之一。

特质波动率:
剥离市场收益后的残差波动率。学术研究表明，
高特质波动率股票未来收益更低（特质波动率之谜）。

性能优化:
- 完全向量化实现，无Python for循环
- 使用groupby().rolling()原生操作（Cython加速）
- CAPM beta通过滚动协方差/方差直接计算
"""

import pandas as pd
import numpy as np
from .base import FactorBase


class Volatility1M(FactorBase):
    """
    历史波动率因子 (21交易日)
    日收益率的年化标准差
    低波动 → 高得分 (取负值)
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("vol_1m", "volatility", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])
        idx = df.set_index(["code", "date"]).index

        # 日收益率 (先设MultiIndex)
        close = df.set_index(["code", "date"])["close"]
        ret = close.groupby("code").pct_change()

        # 21日滚动标准差
        vol = ret.groupby("code").rolling(21, min_periods=10).std()

        # 清理groupby.rolling加的层级
        if isinstance(vol.index, pd.MultiIndex) and vol.index.nlevels > 2:
            vol.index = vol.index.droplevel(0)

        vol = vol.reindex(idx)

        # 年化 + 取负
        vol = vol * np.sqrt(252)
        result = -vol

        return result.clip(lower=-3, upper=3)


class IdiosyncraticVol(FactorBase):
    """
    特质波动率因子
    = CAPM残差的标准差

    向量化计算:
    1. beta = rolling_cov(ret, mkt) / rolling_var(mkt)
    2. alpha = rolling_mean(ret) - beta * rolling_mean(mkt)
    3. residual = ret - alpha - beta * mkt
    4. idio_vol = rolling_std(residual) * sqrt(252)

    完全避免Python for循环和rolling.apply(lambda)
    """

    def __init__(self, config_path="config.yaml"):
        super().__init__("idiosyncratic_vol", "volatility", config_path)

    def compute(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        df = data.copy()
        df = df.sort_values(["code", "date"])

        idx = df.set_index(["code", "date"]).index

        # 日收益率
        ret = df.groupby("code")["close"].pct_change()
        ret.index = idx

        # 市场收益 (全市场等权平均)
        market_ret = df.groupby("date")["pct_change"].apply(
            lambda x: pd.to_numeric(x, errors="coerce").mean()
        ) / 100.0
        market_ret.index = pd.to_datetime(market_ret.index)

        # 对齐市场收益到每只股票
        mkt = market_ret.reindex(idx, level="date")

        # 构建工作DataFrame
        work = pd.DataFrame({"ret": ret, "mkt": mkt}).dropna()

        if len(work) < 100:
            return pd.Series(0.0, index=idx)

        window = 60
        min_p = 30

        # --- 向量化CAPM ---
        gb = work.groupby("code")

        # 滚动均值
        roll_ret_mean = gb["ret"].rolling(window, min_periods=min_p).mean()
        roll_mkt_mean = gb["mkt"].rolling(window, min_periods=min_p).mean()

        # 滚动 E[ret*mkt] 和 E[mkt^2]
        work["ret_mkt"] = work["ret"] * work["mkt"]
        work["mkt_sq"] = work["mkt"] ** 2

        roll_ret_mkt = gb["ret_mkt"].rolling(window, min_periods=min_p).mean()
        roll_mkt_sq = gb["mkt_sq"].rolling(window, min_periods=min_p).mean()

        # Beta = Cov(ret, mkt) / Var(mkt)
        cov = roll_ret_mkt - roll_ret_mean * roll_mkt_mean
        var = roll_mkt_sq - roll_mkt_mean ** 2
        beta = cov / var.replace(0, np.nan)

        # Alpha = E[ret] - beta * E[mkt]
        alpha = roll_ret_mean - beta * roll_mkt_mean

        # 残差 = ret - (alpha + beta * mkt)
        predicted = alpha.values + beta.values * work["mkt"].values
        residual = pd.Series(work["ret"].values - predicted, index=work.index)

        # 滚动残差标准差
        idio_vol = residual.groupby("code").rolling(
            window, min_periods=min_p
        ).std()

        # 年化
        idio_vol = idio_vol * np.sqrt(252)

        # 清理MultiIndex
        if isinstance(idio_vol.index, pd.MultiIndex) and idio_vol.index.nlevels > 2:
            idio_vol.index = idio_vol.index.droplevel(0)

        # 对齐
        idio_vol = idio_vol.reindex(idx)

        # 取负值: 低特质波动得高分
        result = -idio_vol

        return result.clip(lower=-3, upper=3)
