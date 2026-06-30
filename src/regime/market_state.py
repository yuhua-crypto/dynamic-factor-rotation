"""
市场状态特征工程
=================
构建描述当前市场状态的多维特征向量。

特征维度:
1. 趋势强度 (2维) — 指数偏离均线的程度
2. 波动率状态 (2维) — 短期和长期波动率及其变化
3. 流动性状态 (2维) — 市场成交额及其变化率
4. 风格特征 (2维) — 大小盘风格差、价值/成长风格差
5. 情绪指标 (2维) — 涨跌比、新高新低比
6. 宏观状态 (1维) — 利率变化

共11维特征向量，捕捉市场的多维度状态信息。
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import yaml
from pathlib import Path


class MarketStateFeatures:
    """
    市场状态特征工程
    从原始指数数据构建状态特征向量
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.features_config = self.config.get("regime", {}).get("features", [])

    # ============================================================
    # 主接口
    # ============================================================

    def build_features(self, index_data: pd.DataFrame,
                       daily_data: Optional[pd.DataFrame] = None,
                       risk_free_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        从指数数据构建市场状态特征矩阵
        返回: DataFrame, index=date, columns=特征名
        """
        # 获取主要指数的数据
        csi500 = self._get_index(index_data, "CSI500")
        if csi500.empty:
            # 使用上证综指作为备选
            csi500 = self._get_index(index_data, "SSE_Composite")

        if csi500.empty:
            raise ValueError("无法获取指数数据")

        csi500 = csi500.sort_values("date").set_index("date")

        features = {}

        # 1. 趋势强度
        trend_features = self._trend_strength(csi500)
        features.update(trend_features)

        # 2. 波动率状态
        vol_features = self._volatility_state(csi500)
        features.update(vol_features)

        # 3. 流动性状态
        liquidity_features = self._liquidity_state(csi500)
        features.update(liquidity_features)

        # 4. 风格特征 (如果有多个指数数据)
        style_features = self._style_features(index_data)
        features.update(style_features)

        # 5. 情绪指标 (如果有日线全市场数据)
        if daily_data is not None:
            sentiment_features = self._sentiment_features(daily_data)
            features.update(sentiment_features)

        # 6. 宏观状态 (如果有无风险利率)
        if risk_free_data is not None:
            macro_features = self._macro_features(risk_free_data)
            features.update(macro_features)

        # 合并为DataFrame
        feature_df = pd.DataFrame(features)
        feature_df = feature_df.dropna()

        # 标准化
        feature_df = self._standardize(feature_df)

        print(f"市场状态特征: {feature_df.shape[1]} 维, "
              f"{feature_df.shape[0]} 个交易日")
        return feature_df

    # ============================================================
    # 1. 趋势强度
    # ============================================================

    def _trend_strength(self, index_df: pd.DataFrame) -> Dict[str, pd.Series]:
        """趋势强度特征"""
        features = {}

        if "close" in index_df.columns:
            close = index_df["close"]

            # 均线偏离度 (20日)
            ma_20 = close.rolling(20).mean()
            features["trend_ma20_dev"] = (close - ma_20) / ma_20

            # 均线偏离度 (60日)
            ma_60 = close.rolling(60).mean()
            features["trend_ma60_dev"] = (close - ma_60) / ma_60

            # 趋势方向 (20日均线斜率)
            features["trend_slope_20"] = ma_20.pct_change(20)

        return features

    # ============================================================
    # 2. 波动率状态
    # ============================================================

    def _volatility_state(self, index_df: pd.DataFrame) -> Dict[str, pd.Series]:
        """波动率状态特征"""
        features = {}

        if "close" in index_df.columns:
            daily_ret = index_df["close"].pct_change()

            # 短期实现波动率 (20日)
            vol_20 = daily_ret.rolling(20).std() * np.sqrt(252)
            features["vol_20d"] = vol_20

            # 中期实现波动率 (60日)
            vol_60 = daily_ret.rolling(60).std() * np.sqrt(252)
            features["vol_60d"] = vol_60

            # 波动率变化 (短期相对中期)
            features["vol_change"] = vol_20 / vol_60 - 1.0

            # 波动率趋势
            features["vol_trend"] = vol_20.pct_change(20)

        return features

    # ============================================================
    # 3. 流动性状态
    # ============================================================

    def _liquidity_state(self, index_df: pd.DataFrame) -> Dict[str, pd.Series]:
        """流动性状态特征"""
        features = {}

        if "amount" in index_df.columns:
            amount = index_df["amount"]

            # 成交额相对20日均值
            avg_amount_20 = amount.rolling(20).mean()
            features["volume_ratio"] = amount / avg_amount_20 - 1.0

            # 成交额变化率
            features["volume_change"] = amount.pct_change(20)

        # 也可以用换手率 (如果有)
        if "turnover" in index_df.columns:
            turnover = index_df["turnover"]
            avg_turnover_20 = turnover.rolling(20).mean()
            features["turnover_ratio"] = turnover / avg_turnover_20 - 1.0

        return features

    # ============================================================
    # 4. 风格特征
    # ============================================================

    def _style_features(self, index_data: pd.DataFrame) -> Dict[str, pd.Series]:
        """风格特征 — 大小盘、价值/成长"""
        features = {}

        csi500 = self._get_index(index_data, "CSI500")
        csi1000 = self._get_index(index_data, "CSI1000")
        csi300 = self._get_index(index_data, "CSI300")

        # 大小盘风格: CSI1000 vs CSI300 的相对收益
        if not csi500.empty and not csi300.empty:
            csi500 = csi500.set_index("date").sort_index()
            csi300 = csi300.set_index("date").sort_index()

            ret_500 = csi500["close"].pct_change()
            ret_300 = csi300["close"].pct_change()

            # 相对强弱 (20日累计)
            style_spread = (1 + ret_500).rolling(20).apply(
                lambda x: np.prod(x), raw=True
            ) - (1 + ret_300).rolling(20).apply(
                lambda x: np.prod(x), raw=True
            )
            features["size_style"] = style_spread

        # 价值/成长风格 (用波动率代理: 低波≈价值, 高波≈成长)
        if not csi500.empty:
            if "date" in csi500.columns:
                csi500 = csi500.set_index("date").sort_index()
            ret = csi500["close"].pct_change()
            vol = ret.rolling(20).std()
            low_vol = ret.rolling(20).apply(
                lambda x: x[x < x.quantile(0.5)].mean()
            )
            high_vol = ret.rolling(20).apply(
                lambda x: x[x > x.quantile(0.5)].mean()
            )
            if low_vol.notna().any() and high_vol.notna().any():
                features["value_growth"] = low_vol - high_vol

        return features

    # ============================================================
    # 5. 情绪指标
    # ============================================================

    def _sentiment_features(self, daily_data: pd.DataFrame) -> Dict[str, pd.Series]:
        """市场情绪特征"""
        features = {}

        try:
            df = daily_data.copy()
            df["date"] = pd.to_datetime(df["date"])

            # 涨跌比: 上涨家数 / 总家数
            daily_stats = df.groupby("date").agg(
                up_ratio=("pct_change", lambda x: (x > 0).mean()),
                adv_dec_ratio=("pct_change", lambda x:
                    (x > 2).sum() / max((x < -2).sum(), 1)
                ),
                avg_ret=("pct_change", "mean"),
                ret_dispersion=("pct_change", "std"),
                total_amount=("amount", "sum"),
            )

            features["up_ratio"] = daily_stats["up_ratio"]
            features["adv_dec_ratio"] = np.log(daily_stats["adv_dec_ratio"].replace(0, 1))
            features["ret_dispersion"] = daily_stats["ret_dispersion"]

            # 成交额变化
            features["total_amount_change"] = daily_stats["total_amount"].pct_change(20)

        except Exception:
            pass

        return features

    # ============================================================
    # 6. 宏观状态
    # ============================================================

    def _macro_features(self, risk_free_data: pd.DataFrame) -> Dict[str, pd.Series]:
        """宏观状态特征"""
        features = {}

        if "rate" in risk_free_data.columns:
            rf = risk_free_data.set_index("date")["rate"].sort_index()

            # 利率水平
            features["rate_level"] = rf

            # 利率变化 (60日)
            features["rate_change"] = rf.diff(60)

        return features

    # ============================================================
    # 辅助函数
    # ============================================================

    def _get_index(self, index_data: pd.DataFrame,
                   name: str) -> pd.DataFrame:
        """从指数数据中提取特定指数"""
        if "index_name" in index_data.columns:
            return index_data[index_data["index_name"] == name].copy()
        return pd.DataFrame()

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Z-score标准化"""
        result = df.copy()
        for col in result.columns:
            mu = result[col].mean()
            sigma = result[col].std()
            if sigma > 0:
                result[col] = (result[col] - mu) / sigma
        return result
