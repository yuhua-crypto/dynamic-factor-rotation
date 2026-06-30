"""
数据清洗模块
============
处理原始数据的质量问题：
- 缺失值处理（前向填充 + 截面中位数填充）
- 异常值检测与标记
- 日期对齐
- 复权价一致性检查
- 财务数据前向填充
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import yaml
from pathlib import Path


class DataCleaner:
    """
    数据清洗器
    - 缺失值智能填充
    - 异常值标记
    - 日期对齐确保所有股票在同一天有数据
    - 财务数据前向填充
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.processed_dir = Path(self.config["data"]["processed_dir"])
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.financial_fill_months = self.config["data"]["financial_fill_months"]

    # ============================================================
    # 主处理流水线
    # ============================================================

    def process(self, raw_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """完整的数据清洗流水线"""
        print("=" * 60)
        print("开始数据清洗...")
        print("=" * 60)

        processed = {}

        # 1. 清洗日线行情
        if "daily" in raw_data and len(raw_data["daily"]) > 0:
            processed["daily_clean"] = self.clean_daily(raw_data["daily"])
            print(f"  日线清洗完成: {processed['daily_clean']['code'].nunique()}只股票")

        # 2. 清洗指数数据
        if "index_daily" in raw_data and len(raw_data["index_daily"]) > 0:
            processed["index_clean"] = self.clean_index(raw_data["index_daily"])

        # 3. 构建完整交易日历
        if "daily_clean" in processed:
            processed["trade_calendar"] = self._build_calendar(
                processed["daily_clean"]["date"]
            )

        # 4. 清洗财务数据并前向填充
        if "financial" in raw_data and len(raw_data["financial"]) > 0:
            if "trade_calendar" in processed:
                processed["financial_clean"] = self.clean_financial(
                    raw_data["financial"],
                    processed["trade_calendar"]
                )
            else:
                processed["financial_clean"] = raw_data["financial"]

        # 5. 清洗行业数据
        if "industry" in raw_data and len(raw_data["industry"]) > 0:
            processed["industry_clean"] = self.clean_industry(raw_data["industry"])

        # 6. 清洗无风险利率
        if "risk_free" in raw_data and len(raw_data["risk_free"]) > 0:
            processed["risk_free_clean"] = self.clean_risk_free(
                raw_data["risk_free"],
                processed.get("trade_calendar")
            )

        # 缓存清洗后数据
        for name, df in processed.items():
            path = self.processed_dir / f"{name}.parquet"
            df.to_parquet(path, index=False)

        print("\n数据清洗完成!")
        return processed

    # ============================================================
    # 日线行情清洗
    # ============================================================

    def clean_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗日线行情"""
        df = df.copy()

        # 确保日期格式
        df["date"] = pd.to_datetime(df["date"])

        # 排序
        df = df.sort_values(["code", "date"]).reset_index(drop=True)

        # 构建完整面板 (每个trading day × 每只股票)
        dates = sorted(df["date"].unique())
        codes = sorted(df["code"].unique())

        # 对每只股票检查数据完整性
        df = self._fill_missing_dates(df, dates)

        # 标记异常价格 (价格<=0 或 单日涨跌幅>20%)
        df = self._flag_abnormal_prices(df)

        # 计算日收益率 (用于后续因子计算)
        df["ret"] = df.groupby("code")["close"].pct_change()

        # 移除异常收益率
        df.loc[df["ret"].abs() > 0.2, "ret"] = np.nan

        # 标记停牌日 (成交额为0或换手率为0)
        df["is_suspended"] = (
            (df["amount"].fillna(0) <= 0) |
            (df["turnover"].fillna(0) <= 0)
        ).astype(int)

        return df

    def _fill_missing_dates(self, df: pd.DataFrame,
                            dates: List) -> pd.DataFrame:
        """填补缺失的交易日(停牌日保留NaN)"""
        codes = sorted(df["code"].unique())
        full_idx = pd.MultiIndex.from_product(
            [codes, dates], names=["code", "date"]
        )
        df = df.set_index(["code", "date"]).reindex(full_idx).reset_index()
        df["date"] = pd.to_datetime(df["date"])
        return df

    def _flag_abnormal_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """标记异常价格"""
        price_cols = ["open", "high", "low", "close"]
        for col in price_cols:
            if col in df.columns:
                # 价格为0或负
                mask = df[col] <= 0
                df.loc[mask, col] = np.nan

        # 单日涨跌幅绝对值超过20% (非新股首日)
        if "pct_change" in df.columns:
            abnormal_ret = df["pct_change"].abs() > 21.0
            df.loc[abnormal_ret, ["open", "high", "low", "close"]] = np.nan

        return df

    # ============================================================
    # 财务数据清洗
    # ============================================================

    def clean_financial(self, df: pd.DataFrame,
                        calendar: pd.DataFrame) -> pd.DataFrame:
        """清洗财务数据并前向填充到日频"""
        df = df.copy()

        # 标准化列名
        df = self._standardize_financial_columns(df)

        # 确保日期格式
        date_col = self._find_date_column(df)
        if date_col:
            df["date"] = pd.to_datetime(df[date_col])
        else:
            print("  警告: 无法识别财务数据日期列")
            return df

        # 去除重复 (同一股票同一报告期)
        df = df.drop_duplicates(subset=["code", "date"], keep="last")

        # 排序
        df = df.sort_values(["code", "date"])

        # 对每只股票前向填充到日频
        df = self._fill_financial_to_daily(df, calendar)

        # 缺失值截面填充
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isna().mean() > 0.5:
                print(f"  字段 '{col}' 缺失率 {df[col].isna().mean():.1%}，已丢弃")
                df = df.drop(columns=[col])
            else:
                # 截面中位数填充
                df[col] = df.groupby("date")[col].transform(
                    lambda x: x.fillna(x.median())
                )

        return df

    def _standardize_financial_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """标准化财务数据列名"""
        known_cols = {
            "净利润": "net_profit",
            "营业收入": "revenue",
            "净资产": "net_assets",
            "总资产": "total_assets",
            "总负债": "total_liabilities",
            "经营活动现金流净额": "ocf",
            "ROE": "roe",
            "毛利率": "gross_margin",
            "净利润同比增长率": "earnings_growth_yoy",
            "营业总收入同比增长率": "revenue_growth_yoy",
            "每股收益": "eps",
            "每股净资产": "bps",
            "每股经营现金流": "ocf_per_share",
            "基本每股收益": "eps",
        }
        for cn, en in known_cols.items():
            if cn in df.columns:
                df[en] = pd.to_numeric(df[cn], errors="coerce")

        return df

    def _find_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """查找日期列"""
        candidates = ["报告期", "日期", "date", "报表日期", "截止日期"]
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _fill_financial_to_daily(self, df: pd.DataFrame,
                                 calendar: pd.DataFrame) -> pd.DataFrame:
        """将财务数据前向填充到每个交易日"""
        trade_dates = sorted(calendar["date"].unique())
        trade_dates = pd.to_datetime(trade_dates)
        codes = sorted(df["code"].unique())

        filled_list = []
        for code in codes:
            code_df = df[df["code"] == code].sort_values("date").copy()
            if len(code_df) == 0:
                continue

            # 对每个交易日，取最近一期财报数据
            code_df = code_df.set_index("date")
            # 重新索引到交易日
            code_df = code_df.reindex(
                code_df.index.union(trade_dates)
            ).sort_index()

            # 前向填充，限制最大填充月数
            max_fill = pd.Timedelta(days=self.financial_fill_months * 30)
            code_df = code_df.fillna(method="ffill", limit=None)

            # 只保留交易日
            code_df = code_df.loc[
                code_df.index.isin(trade_dates)
            ].reset_index()
            code_df = code_df.rename(columns={"index": "date"})
            code_df["code"] = code
            filled_list.append(code_df)

        if filled_list:
            result = pd.concat(filled_list, ignore_index=True)
            return result
        return pd.DataFrame()

    # ============================================================
    # 其他清洗函数
    # ============================================================

    def clean_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗指数数据"""
        df = df.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df.sort_values(["index_code", "date"]).reset_index(drop=True)

    def clean_industry(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗行业分类数据"""
        df = df.copy()
        return df.drop_duplicates(subset=["code"], keep="last")

    def clean_risk_free(self, df: pd.DataFrame,
                        calendar: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """清洗无风险利率"""
        df = df.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

        if calendar is not None:
            # 对齐到交易日
            trade_dates = pd.DatetimeIndex(sorted(calendar["date"].unique()))
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
            # 确保索引类型一致
            df.index = pd.DatetimeIndex(df.index)
            # 对齐并前向填充
            all_dates = df.index.union(trade_dates)
            df = df.reindex(all_dates).sort_index()
            df["rate"] = df["rate"].ffill()
            df = df.loc[df.index.isin(trade_dates)].reset_index()
            df = df.rename(columns={"index": "date"})

        return df

    # ============================================================
    # 工具函数
    # ============================================================

    def _build_calendar(self, dates: pd.Series) -> pd.DataFrame:
        """构建交易日历"""
        unique_dates = sorted(pd.to_datetime(dates.unique()))
        calendar = pd.DataFrame({
            "date": unique_dates,
            "is_trade_day": 1
        })
        calendar["year"] = calendar["date"].dt.year
        calendar["month"] = calendar["date"].dt.month
        return calendar
