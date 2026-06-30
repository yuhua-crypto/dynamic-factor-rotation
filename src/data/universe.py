"""
股票池管理模块
==============
管理可投资股票池：
- ST/*ST股票过滤
- 次新股过滤（上市不满N天）
- 停牌过滤
- 中证500/中证1000成分股筛选
- 流动性过滤（最小日成交额）
- 涨跌停过滤
"""

import pandas as pd
import numpy as np
from typing import Optional, Set, List, Tuple
import yaml
from pathlib import Path


class StockUniverse:
    """
    股票池管理器
    - 多层过滤确保可交易性
    - 每个交易日生成有效股票清单
    - 支持多种股票池模式 (CSI500/CSI1000/全A)
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.universe_type = self.config["data"]["universe"]
        self.filters = self.config["universe_filter"]

        # 预加载可转债/ST等需要特殊处理的数据
        self._st_cache: Set[str] = set()
        self._index_members: dict = {}

    # ============================================================
    # 主接口
    # ============================================================

    def filter(self, daily_data: pd.DataFrame,
               industry_data: Optional[pd.DataFrame] = None,
               index_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        对日线数据应用所有过滤条件
        返回: 每个交易日有效的股票池 (date × code MultiIndex 或 DataFrame)
        """
        print("=" * 60)
        print(f"开始构建股票池 (模式: {self.universe_type})...")
        print("=" * 60)

        df = daily_data.copy()

        # 0. 确保日期格式
        df["date"] = pd.to_datetime(df["date"])

        # 统计初始规模
        initial_codes = df["code"].nunique()
        print(f"  初始: {initial_codes}只股票")

        # 1. ST 过滤
        if self.filters.get("exclude_st", True):
            df = self._filter_st(df)
            print(f"  ST过滤后: {df['code'].nunique()}只")

        # 2. 次新股过滤
        if self.filters.get("min_listed_days", 0) > 0:
            df = self._filter_newly_listed(df)
            print(f"  次新股过滤后: {df['code'].nunique()}只")

        # 3. 停牌过滤 (仅在需要时剔除停牌日)
        if self.filters.get("exclude_suspended", True):
            df = self._mark_suspended(df)
            # 不删除，在下游使用时过滤
            print(f"  停牌标记完成")

        # 4. 指数成分股筛选
        if self.universe_type in ("csi500", "csi1000", "csi300"):
            df = self._filter_index_member(df, index_data)
            print(f"  {self.universe_type.upper()}成分股筛选后: "
                  f"{df['code'].nunique()}只")

        # 5. 全A模式下剔除最小市值
        elif self.universe_type == "all_a":
            df = self._filter_min_market_cap(df)

        # 6. 流动性过滤
        df = self._filter_liquidity(df)

        # 7. 涨跌停标记 (不剔除，仅标记不可交易)
        df = self._mark_limit_hit(df)

        print(f"  最终股票池: {df[df['is_suspended']==0]['code'].nunique() if 'is_suspended' in df.columns else df['code'].nunique()}只活跃股票")
        return df

    # ============================================================
    # 过滤函数
    # ============================================================

    def _filter_st(self, df: pd.DataFrame) -> pd.DataFrame:
        """剔除ST/*ST股票"""
        # 通过股票名称判断
        if "name" in df.columns:
            st_mask = df["name"].str.contains("ST|\\*ST", case=True, na=False)
            df = df[~st_mask].copy()
        return df

    def _filter_newly_listed(self, df: pd.DataFrame) -> pd.DataFrame:
        """剔除上市不满指定天数的股票"""
        min_days = self.filters.get("min_listed_days", 180)

        # 找到每只股票首次出现日期
        first_date = df.groupby("code")["date"].min()
        df = df.merge(
            first_date.rename("first_date"),
            on="code",
            how="left"
        )
        df["listed_days"] = (df["date"] - df["first_date"]).dt.days
        df = df[df["listed_days"] >= min_days].copy()
        df = df.drop(columns=["first_date", "listed_days"])

        return df

    def _mark_suspended(self, df: pd.DataFrame) -> pd.DataFrame:
        """标记停牌股票 (不删除，下游按需过滤)"""
        if "is_suspended" not in df.columns:
            # 判断依据: 成交额为0，或换手率为0，或价格为NaN
            df["is_suspended"] = (
                (df.get("amount", 0).fillna(0) <= 0) |
                (df.get("turnover", 0).fillna(0) <= 0) |
                (df.get("close", 0).isna())
            ).astype(int)

        return df

    def _filter_index_member(self, df: pd.DataFrame,
                             index_data: Optional[pd.DataFrame]) -> pd.DataFrame:
        """筛选指数成分股"""
        if index_data is not None and self.universe_type.upper() in index_data["index_name"].values:
            # 从指数数据中获取成分股
            idx_name = self.universe_type.upper()
            idx_data = index_data[index_data["index_name"] == idx_name]
            # 获取该指数涵盖的股票 (简化处理: 使用全量)
            # 实际项目中应调用 akshare 获取精确成分股
            return df

        # 备选方案: 按市值排名筛选
        if "close" in df.columns and "turnover" in df.columns:
            # 估算市值 (需要流通股本数据)
            n_target = {
                "csi300": 300,
                "csi500": 500,
                "csi1000": 1000,
            }.get(self.universe_type, 500)

            # 按月计算平均市值并排名
            df["year_month"] = df["date"].dt.to_period("M")
            # 用成交额作为规模代理
            df["size_proxy"] = df.groupby("code")["amount"].transform(
                lambda x: x.rolling(20, min_periods=5).mean()
            )

            # 每月选取规模最大的N只
            result_list = []
            for (ym,), group in df.groupby("year_month"):
                if group["code"].nunique() >= n_target:
                    top_codes = group.groupby("code")["size_proxy"].last().nlargest(n_target).index
                    result_list.append(group[group["code"].isin(top_codes)])
                else:
                    result_list.append(group)

            df = pd.concat(result_list, ignore_index=True)
            df = df.drop(columns=["year_month", "size_proxy"], errors="ignore")

        return df

    def _filter_min_market_cap(self, df: pd.DataFrame) -> pd.DataFrame:
        """剔除市值最小的N%股票"""
        min_pct = self.filters.get("min_market_cap_pct", 0.20)

        if "amount" in df.columns:
            df["year_month"] = df["date"].dt.to_period("M")
            df["size_proxy"] = df.groupby("code")["amount"].transform(
                lambda x: x.rolling(20, min_periods=5).mean()
            )

            result_list = []
            for (ym,), group in df.groupby("year_month"):
                threshold = group.groupby("code")["size_proxy"].last().quantile(min_pct)
                result_list.append(
                    group[group["size_proxy"] >= threshold]
                )

            df = pd.concat(result_list, ignore_index=True)
            df = df.drop(columns=["year_month", "size_proxy"], errors="ignore")

        return df

    def _filter_liquidity(self, df: pd.DataFrame) -> pd.DataFrame:
        """流动性过滤 - 剔除日成交额过小的股票"""
        min_amount = self.config["backtest"]["liquidity"]["min_daily_amount"]

        if "amount" in df.columns:
            # 不删除，标记低流动性
            df["low_liquidity"] = (df["amount"].fillna(0) < min_amount).astype(int)
        else:
            df["low_liquidity"] = 0

        return df

    def _mark_limit_hit(self, df: pd.DataFrame) -> pd.DataFrame:
        """标记涨跌停股票 (无法交易的)"""
        main_board_limit = self.config["backtest"]["limit"]["main_board"]

        if "pct_change" in df.columns:
            # 简化: 统一使用主板10%阈值
            df["is_limit_up"] = (df["pct_change"] >= main_board_limit * 100).astype(int)
            df["is_limit_down"] = (df["pct_change"] <= -main_board_limit * 100).astype(int)
        else:
            df["is_limit_up"] = 0
            df["is_limit_down"] = 0

        return df

    # ============================================================
    # 辅助查询
    # ============================================================

    def get_tradable(self, df: pd.DataFrame, date) -> pd.DataFrame:
        """
        获取某日可交易的股票清单
        过滤掉: 停牌、涨跌停、低流动性
        """
        mask = (
            (df["is_suspended"] == 0) &
            (df["is_limit_up"] == 0) &
            (df["is_limit_down"] == 0) &
            (df["low_liquidity"] == 0)
        )
        if "date" in df.columns:
            date_mask = df["date"] == pd.Timestamp(date)
            mask = mask & date_mask

        return df[mask].copy()

    def get_tradable_codes(self, df: pd.DataFrame, date) -> List[str]:
        """获取某日可交易的股票代码列表"""
        tradable = self.get_tradable(df, date)
        return sorted(tradable["code"].unique().tolist())
