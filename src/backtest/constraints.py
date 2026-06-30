"""
风控约束模块
============
组合构建中的约束条件:
1. 个股权重上限 (≤5%)
2. 行业权重上限 (≤25%)
3. 行业偏离度限制 (相对基准±10%)
4. 流动性过滤
5. 涨跌停不可交易
6. 停牌处理
7. 组合中股票数量约束
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Set, Tuple
import yaml
import warnings
warnings.filterwarnings("ignore")


class PortfolioConstraints:
    """
    组合风控约束管理器
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        constraint_cfg = config["backtest"]["constraints"]

        self.max_single_weight = constraint_cfg.get("max_single_weight", 0.05)
        self.max_industry_weight = constraint_cfg.get("max_industry_weight", 0.25)
        self.max_industry_deviation = constraint_cfg.get("max_industry_deviation", 0.10)

    # ============================================================
    # 约束应用
    # ============================================================

    def apply_all(self, weights: pd.Series,
                  universe_df: pd.DataFrame,
                  industry_map: Optional[pd.Series] = None,
                  benchmark_weights: Optional[pd.Series] = None,
                  date=None) -> pd.Series:
        """
        对所有约束进行应用

        参数:
            weights: 原始权重 (index=stock_code)
            universe_df: 包含过滤标记的日线数据
            industry_map: 股票→行业映射
            benchmark_weights: 基准权重
            date: 当前日期

        返回:
            调整后的权重 (已归一化)
        """
        w = weights.copy()

        # 1. 剔除不可交易股票
        w = self._filter_untradable(w, universe_df, date)

        if len(w) == 0:
            return pd.Series(dtype=float)

        # 2. 个股权重上限
        w = self._apply_single_stock_limit(w)

        # 3. 行业权重上限
        if industry_map is not None:
            w = self._apply_industry_limit(w, industry_map)

        # 4. 行业偏离度
        if industry_map is not None and benchmark_weights is not None:
            w = self._apply_industry_deviation(
                w, industry_map, benchmark_weights
            )

        # 5. 重新归一化
        w = w / w.sum()

        return w

    # ============================================================
    # 单约束实现
    # ============================================================

    def _filter_untradable(self, weights: pd.Series,
                           universe_df: pd.DataFrame,
                           date=None) -> pd.Series:
        """剔除不可交易的股票"""
        if date is not None:
            date = pd.Timestamp(date)

        tradable_codes = set()

        if date is not None and "date" in universe_df.columns:
            day_data = universe_df[universe_df["date"] == date]
        else:
            day_data = universe_df

        for _, row in day_data.iterrows():
            code = row.get("code")
            if code is None:
                continue

            is_ok = True

            # 停牌
            if row.get("is_suspended", 0) == 1:
                is_ok = False
            # 涨跌停
            if row.get("is_limit_up", 0) == 1 or row.get("is_limit_down", 0) == 1:
                is_ok = False
            # 低流动性
            if row.get("low_liquidity", 0) == 1:
                is_ok = False

            if is_ok:
                tradable_codes.add(code)

        # 只保留可交易股票的权重
        valid_weights = weights[weights.index.isin(tradable_codes)]
        return valid_weights

    def _apply_single_stock_limit(self, weights: pd.Series) -> pd.Series:
        """个股权重上限"""
        w = weights.copy()
        excess = w[w > self.max_single_weight] - self.max_single_weight
        w[w > self.max_single_weight] = self.max_single_weight

        # 将超出部分按比例分配给其他股票 (不超过上限)
        if excess.sum() > 0:
            available = w[w < self.max_single_weight]
            if len(available) > 0:
                room = self.max_single_weight - available
                allocatable = room.sum()
                if allocatable > 0:
                    add_amount = np.minimum(
                        excess.sum() * room / allocatable,
                        room
                    )
                    w.loc[available.index] += add_amount

        return w

    def _apply_industry_limit(self, weights: pd.Series,
                              industry_map: pd.Series) -> pd.Series:
        """行业权重上限"""
        w = weights.copy()

        # 计算行业权重
        industry_weights = w.groupby(
            lambda code: self._get_industry(code, industry_map)
        ).sum()

        # 对超出上限的行业进行缩减
        for ind, iw in industry_weights.items():
            if iw > self.max_industry_weight:
                scale = self.max_industry_weight / iw
                ind_codes = [
                    c for c in w.index
                    if self._get_industry(c, industry_map) == ind
                ]
                w.loc[ind_codes] *= scale

        return w

    def _apply_industry_deviation(self, weights: pd.Series,
                                  industry_map: pd.Series,
                                  benchmark_weights: pd.Series) -> pd.Series:
        """行业偏离度约束"""
        w = weights.copy()

        # 计算组合行业权重
        port_ind_weights = w.groupby(
            lambda code: self._get_industry(code, industry_map)
        ).sum()

        # 计算基准行业权重
        bench_ind_weights = benchmark_weights.groupby(
            lambda code: self._get_industry(code, industry_map)
        ).sum()

        # 检查偏离
        for ind in port_ind_weights.index:
            pw = port_ind_weights.get(ind, 0)
            bw = bench_ind_weights.get(ind, 0)
            deviation = pw - bw

            if abs(deviation) > self.max_industry_deviation:
                # 向基准靠拢
                target = bw + np.sign(deviation) * self.max_industry_deviation
                scale = target / pw if pw > 0 else 0
                ind_codes = [
                    c for c in w.index
                    if self._get_industry(c, industry_map) == ind
                ]
                w.loc[ind_codes] *= max(scale, 0)

        return w

    def _get_industry(self, code: str,
                      industry_map: pd.Series) -> str:
        """获取股票行业"""
        if industry_map is not None and code in industry_map.index:
            return industry_map.loc[code]
        return "未知行业"

    # ============================================================
    # 实用工具
    # ============================================================

    def check_constraints(self, weights: pd.Series,
                          industry_map: Optional[pd.Series] = None) -> Dict:
        """检查权重是否满足所有约束"""
        report = {
            "total_weight": weights.sum(),
            "n_stocks": len(weights),
            "max_single": weights.max(),
            "min_single": weights.min(),
            "violations": [],
        }

        # 检查个股权重
        over_limit = weights[weights > self.max_single_weight]
        if len(over_limit) > 0:
            report["violations"].append(
                f"{len(over_limit)}只股票超过个股权重上限"
            )

        # 检查行业权重
        if industry_map is not None:
            ind_weights = weights.groupby(
                lambda c: self._get_industry(c, industry_map)
            ).sum()
            over_ind = ind_weights[ind_weights > self.max_industry_weight]
            if len(over_ind) > 0:
                report["violations"].append(
                    f"{len(over_ind)}个行业超过行业权重上限"
                )

        return report
