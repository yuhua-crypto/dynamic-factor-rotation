"""
因子基类
========
定义因子的统一接口，提供截面标准化、去极值、中性化等公共操作。

设计原则:
- 所有因子继承 FactorBase
- 实现 compute() 返回 Series (MultiIndex: code × date)
- 自动去极值 → 标准化 → 中性化 → 标准化

性能优化:
- 所有截面操作使用 groupby("date").transform() 替代 Python date-loop
- 完全向量化，无 Python for-date 循环
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, List
import yaml
from scipy import stats


class FactorBase(ABC):
    """因子抽象基类"""

    def __init__(self, name: str, category: str, config_path: str = "config.yaml"):
        self.name = name
        self.category = category
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.factor_config = config.get("factors", {})
        self.neutralization = self.factor_config.get("neutralization", {})
        self.standardization = self.factor_config.get("standardization", "zscore")
        self.outlier_method = self.factor_config.get("outlier_method", "mad")
        self.outlier_n_std = self.factor_config.get("outlier_n_std", 5.0)

    # ============================================================
    # 子类必须实现
    # ============================================================

    @abstractmethod
    def compute(self, data: pd.DataFrame,
                **kwargs) -> pd.Series:
        """
        计算原始因子值
        参数:
            data: DataFrame, 含日线行情和财务数据
        返回:
            Series with MultiIndex [code, date]
        """
        pass

    # ============================================================
    # 后处理流水线
    # ============================================================

    def compute_processed(self, data: pd.DataFrame,
                          industry_map: Optional[pd.Series] = None,
                          **kwargs) -> pd.Series:
        """
        完整流水线: 计算 → 去极值 → 标准化 → 中性化 → 标准化
        """
        raw = self.compute(data, **kwargs)

        if raw is None or len(raw) == 0:
            raise ValueError(f"因子 {self.name} 计算返回空值")

        if not isinstance(raw.index, pd.MultiIndex):
            return raw

        # 清理索引
        raw = raw.copy()
        raw = raw.replace([np.inf, -np.inf], np.nan)

        # 1. 去极值
        processed = self._winsorize(raw)

        # 2. 截面标准化
        processed = self._cross_sectional_standardize(processed)

        # 3. 中性化 (行业 + 市值)
        if self.neutralization.get("enabled", True):
            processed = self._neutralize(
                processed, data, industry_map
            )

        # 4. 再次标准化
        processed = self._cross_sectional_standardize(processed)

        return processed

    # ============================================================
    # 去极值 (向量化)
    # ============================================================

    def _winsorize(self, series: pd.Series) -> pd.Series:
        """截面去极值"""
        if self.outlier_method == "mad":
            return self._mad_winsorize(series, self.outlier_n_std)
        elif self.outlier_method == "winsorize":
            return self._pct_winsorize(series)
        else:
            return series

    def _mad_winsorize(self, series: pd.Series,
                       n_std: float = 5.0) -> pd.Series:
        """
        MAD (Median Absolute Deviation) 去极值 — 向量化
        """
        gb = series.groupby("date")
        median = gb.transform("median")
        mad = (series - median).abs().groupby("date").transform("median")
        mad_scaled = mad * 1.4826
        upper = median + n_std * mad_scaled
        lower = median - n_std * mad_scaled
        return series.clip(lower, upper)

    def _pct_winsorize(self, series: pd.Series,
                       lower_pct: float = 0.01,
                       upper_pct: float = 0.99) -> pd.Series:
        """百分位去极值 — 向量化"""
        gb = series.groupby("date")
        lo = gb.transform("quantile", lower_pct)
        hi = gb.transform("quantile", upper_pct)
        return series.clip(lo, hi)

    # ============================================================
    # 截面标准化 (向量化)
    # ============================================================

    def _cross_sectional_standardize(self, series: pd.Series) -> pd.Series:
        """截面Z-score标准化 — 向量化"""
        if self.standardization == "rank":
            return self._rank_standardize(series)

        gb = series.groupby("date")
        mu = gb.transform("mean")
        sigma = gb.transform("std")
        sigma = sigma.replace(0, np.nan)
        result = (series - mu) / sigma
        result = result.fillna(0.0)
        return result

    def _rank_standardize(self, series: pd.Series) -> pd.Series:
        """Rank标准化: rank → [0,1] → z-score"""
        def _rank_zscore(x: pd.Series) -> pd.Series:
            xv = x.values
            ranked = stats.rankdata(xv, nan_policy="omit")
            valid = ~np.isnan(xv)
            n_valid = valid.sum()
            if n_valid <= 1:
                return pd.Series(0.0, index=x.index)
            ranked_norm = (ranked[valid] - 1) / (n_valid - 1)
            mu = np.mean(ranked_norm)
            sigma = np.std(ranked_norm)
            out = np.zeros(len(xv))
            out[valid] = (ranked_norm - mu) / sigma if sigma > 0 else 0
            return pd.Series(out, index=x.index)

        return series.groupby("date").transform(_rank_zscore)

    # ============================================================
    # 中性化
    # ============================================================

    def _neutralize(self, series: pd.Series,
                    data: pd.DataFrame,
                    industry_map: Optional[pd.Series] = None) -> pd.Series:
        """
        因子中性化: 截面回归取残差
        factor ~ industry_dummies + log(market_cap)
        """
        methods = self.neutralization.get("methods", [])
        if not methods:
            return series

        result = series.copy()

        # 市值中性化
        if "market_cap" in methods:
            if "amount" in data.columns and "turnover" in data.columns:
                size_proxy = np.log(
                    (data["amount"] / (data["turnover"].replace(0, np.nan) / 100.0))
                    .clip(lower=5e7, upper=5e12)
                )
            elif "amount" in data.columns:
                size_proxy = np.log(data["amount"].clip(lower=1e6))
            elif "turnover" in data.columns:
                size_proxy = data["turnover"]
            else:
                size_proxy = None

            if size_proxy is not None:
                size_proxy.index = series.index
                result = self._regress_out(result, size_proxy)

        # 行业中性化
        if "industry" in methods and industry_map is not None:
            result = self._industry_neutralize(result, industry_map)

        return result

    def _regress_out(self, y: pd.Series, x: pd.Series) -> pd.Series:
        """对每个截面回归取残差"""
        def _resid(g):
            yv = g.values.astype(float)
            xv = x.reindex(g.index).values.astype(float)
            valid = ~(np.isnan(yv) | np.isnan(xv))
            if valid.sum() < 10:
                return pd.Series(0.0, index=g.index)
            X = np.column_stack([np.ones(valid.sum()), xv[valid]])
            from numpy.linalg import lstsq
            beta, _, _, _ = lstsq(X, yv[valid])
            resid = yv - (beta[0] + beta[1] * xv)
            return pd.Series(resid, index=g.index)

        return y.groupby("date").transform(_resid)

    def _industry_neutralize(self, series: pd.Series,
                             industry_map: pd.Series) -> pd.Series:
        """行业中性化"""
        def _ind_resid(g):
            codes = [c for c, d in g.index]
            y = g.values.astype(float)
            ind = industry_map.reindex(codes)
            dummies = pd.get_dummies(ind, drop_first=True)
            if dummies.shape[1] == 0:
                return pd.Series(0.0, index=g.index)
            X = np.column_stack([np.ones(len(y)), dummies.values])
            valid = ~np.isnan(y)
            if valid.sum() < 10:
                return pd.Series(0.0, index=g.index)
            from numpy.linalg import lstsq
            beta, _, _, _ = lstsq(X[valid], y[valid])
            resid = y - X @ beta
            return pd.Series(resid, index=g.index)

        return series.groupby("date").transform(_ind_resid)


# ============================================================
# 通用因子计算辅助函数
# ============================================================

def rolling_apply(group, col: str, window: int, func: str = "mean"):
    """对分组数据做滚动计算"""
    if func == "mean":
        return group[col].rolling(window, min_periods=max(5, window // 2)).mean()
    elif func == "std":
        return group[col].rolling(window, min_periods=max(5, window // 2)).std()
    elif func == "sum":
        return group[col].rolling(window, min_periods=max(5, window // 2)).sum()
    elif func == "skew":
        return group[col].rolling(window, min_periods=max(10, window // 2)).skew()
    elif func == "max":
        return group[col].rolling(window, min_periods=max(5, window // 2)).max()
    elif func == "min":
        return group[col].rolling(window, min_periods=max(5, window // 2)).min()
    else:
        raise ValueError(f"Unknown function: {func}")


def compute_ret(df: pd.DataFrame, period: int = 1) -> pd.Series:
    """计算给定持有期的收益率"""
    df = df.sort_values(["code", "date"])
    ret = df.groupby("code")["close"].pct_change(period)
    return ret
