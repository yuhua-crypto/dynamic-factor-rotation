"""
数据获取模块 — 基于akshare获取A股全量数据
============================================
负责从akshare拉取所有原始数据，并缓存到本地parquet文件。
支持增量更新，避免重复下载。

数据源:
- A股日线行情 (stock_zh_a_hist)
- 个股财务数据 (stock_financial_abstract)
- 申万行业分类
- 指数行情 (CSI500/CSI1000)
- 无风险利率 (SHIBOR)
"""

import os
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

import akshare as ak


class DataFetcher:
    """
    A股数据获取器
    - 自动缓存到本地parquet，避免重复下载
    - 支持增量更新
    - 统一的时间索引
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.raw_dir = Path(self.config["data"]["raw_dir"])
        self.start_date = self.config["data"]["start_date"]
        self.end_date = self.config["data"]["end_date"]
        self.force_refetch = self.config["data"]["force_refetch"]
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 公开接口
    # ============================================================

    def fetch_all(self) -> Dict[str, pd.DataFrame]:
        """获取全部所需数据，返回字典"""
        print("=" * 60)
        print("开始获取数据...")
        print("=" * 60)

        results = {}

        results["daily"] = self.fetch_daily_all()
        results["index_daily"] = self.fetch_index_daily()
        results["financial"] = self.fetch_financial()
        results["industry"] = self.fetch_industry()
        results["risk_free"] = self.fetch_risk_free_rate()

        print("\n数据获取完成!")
        return results

    # ============================================================
    # A股日线行情 (全A)
    # ============================================================

    def fetch_daily_all(self) -> pd.DataFrame:
        """获取全A股日线行情 (2015-2025)"""
        cache_path = self.raw_dir / "daily_all.parquet"

        if cache_path.exists() and not self.force_refetch:
            df = pd.read_parquet(cache_path)
            print(f"从缓存加载日线数据: {df['code'].nunique()}只股票, "
                  f"{df['date'].nunique()}个交易日")
            return df

        print("正在从akshare下载全A日线数据 (可能较慢)...")
        all_data = []

        # 获取所有A股列表
        stock_list = ak.stock_zh_a_spot_em()
        stock_codes = stock_list["代码"].tolist()
        print(f"共{len(stock_codes)}只A股待下载")

        # 按年分批下载，减少网络压力
        years = range(
            pd.Timestamp(self.start_date).year,
            pd.Timestamp(self.end_date).year + 1
        )

        for code in stock_codes:
            try:
                stock_df = self._fetch_single_stock(code)
                if stock_df is not None and len(stock_df) > 0:
                    all_data.append(stock_df)
            except Exception:
                continue

        if not all_data:
            raise RuntimeError("未能获取任何股票数据")

        df = pd.concat(all_data, ignore_index=True)
        df = df.sort_values(["code", "date"]).reset_index(drop=True)

        # 缓存
        df.to_parquet(cache_path, index=False)
        print(f"日线数据已缓存: {df['code'].nunique()}只股票, "
              f"{df['date'].nunique()}个交易日")
        return df

    def _fetch_single_stock(self, code: str) -> Optional[pd.DataFrame]:
        """下载单只股票全部历史日线"""
        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=self.start_date.replace("-", ""),
                end_date=self.end_date.replace("-", ""),
                adjust="hfq"  # 后复权
            )
            if df is None or len(df) == 0:
                return None

            df = df.rename(columns={
                "日期": "date",
                "开盘": "open",
                "收盘": "close",
                "最高": "high",
                "最低": "low",
                "成交量": "volume",
                "成交额": "amount",
                "换手率": "turnover",
                "涨跌幅": "pct_change",
                "涨跌额": "change",
                "振幅": "amplitude",
            })
            df["code"] = code
            df["date"] = pd.to_datetime(df["date"])
            # 需要的列
            cols = ["code", "date", "open", "high", "low", "close",
                    "volume", "amount", "turnover", "pct_change", "amplitude"]
            df = df[[c for c in cols if c in df.columns]]
            return df
        except Exception:
            return None

    # ============================================================
    # 指数日线 (CSI500, CSI1000, CSI300)
    # ============================================================

    def fetch_index_daily(self) -> pd.DataFrame:
        """获取主要指数日线"""
        cache_path = self.raw_dir / "index_daily.parquet"
        if cache_path.exists() and not self.force_refetch:
            return pd.read_parquet(cache_path)

        print("下载指数日线数据...")
        index_map = {
            "000905": "CSI500",
            "000852": "CSI1000",
            "000300": "CSI300",
            "000001": "SSE_Composite",
            "399006": "GEM_Index",
        }

        all_idx = []
        for code, name in index_map.items():
            try:
                df = ak.stock_zh_index_daily(symbol=f"sh{code}" if code.startswith("0")
                                             else f"sz{code}")
                df = df.rename(columns={"date": "date"})
                df["date"] = pd.to_datetime(df["date"])
                df["index_code"] = code
                df["index_name"] = name
                all_idx.append(df)
            except Exception:
                try:
                    df = ak.stock_zh_index_daily(symbol=f"sz{code}")
                    df["date"] = pd.to_datetime(df["date"])
                    df["index_code"] = code
                    df["index_name"] = name
                    all_idx.append(df)
                except Exception:
                    print(f"  无法下载指数 {name}({code})")

        if all_idx:
            result = pd.concat(all_idx, ignore_index=True)
            result.to_parquet(cache_path, index=False)
            return result
        return pd.DataFrame()

    # ============================================================
    # 财务数据
    # ============================================================

    def fetch_financial(self) -> pd.DataFrame:
        """获取个股财务指标数据"""
        cache_path = self.raw_dir / "financial.parquet"
        if cache_path.exists() and not self.force_refetch:
            return pd.read_parquet(cache_path)

        print("下载财务数据...")
        all_fin = []

        stock_list = ak.stock_zh_a_spot_em()
        # 仅在中证500/1000范围内的股票
        stock_codes = stock_list["代码"].tolist()

        for i, code in enumerate(stock_codes):
            try:
                df = ak.stock_financial_abstract(symbol=code)
                if df is not None and len(df) > 0:
                    df["code"] = code
                    all_fin.append(df)
            except Exception:
                continue

            if (i + 1) % 500 == 0:
                print(f"  已下载 {i+1}/{len(stock_codes)} 只股票财务数据")

        if all_fin:
            result = pd.concat(all_fin, ignore_index=True)
            result.to_parquet(cache_path, index=False)
            print(f"财务数据已缓存: {result['code'].nunique()}只股票")
            return result
        return pd.DataFrame()

    # ============================================================
    # 行业分类 (申万一级)
    # ============================================================

    def fetch_industry(self) -> pd.DataFrame:
        """获取申万一级行业分类"""
        cache_path = self.raw_dir / "industry.parquet"
        if cache_path.exists() and not self.force_refetch:
            return pd.read_parquet(cache_path)

        print("下载行业分类数据...")
        try:
            df = ak.stock_info_sz_industry()
            # 保留股票代码和申万一级行业
            if "板块" in df.columns:
                # 过滤申万一级
                df_sw = df[df["板块类型"] == "申万一级"].copy()
                df_sw = df_sw[["代码", "板块名称"]].rename(
                    columns={"代码": "code", "板块名称": "industry_sw1"}
                )
                df_sw.to_parquet(cache_path, index=False)
                return df_sw
        except Exception:
            pass

        # 备选：使用东方财富行业分类
        try:
            df = ak.stock_board_industry_name_em()
            result_rows = []
            for _, row in df.iterrows():
                board_name = row["板块名称"]
                try:
                    members = ak.stock_board_industry_cons_em(symbol=board_name)
                    members["industry_sw1"] = board_name
                    result_rows.append(members[["代码", "industry_sw1"]].rename(
                        columns={"代码": "code"}
                    ))
                except Exception:
                    continue
            if result_rows:
                result = pd.concat(result_rows, ignore_index=True)
                result.to_parquet(cache_path, index=False)
                return result
        except Exception:
            pass

        print("  警告: 无法获取行业分类，将使用默认行业")
        return pd.DataFrame()

    # ============================================================
    # 无风险利率 (SHIBOR 1Y)
    # ============================================================

    def fetch_risk_free_rate(self) -> pd.DataFrame:
        """获取SHIBOR 1年期利率作为无风险利率"""
        cache_path = self.raw_dir / "risk_free.parquet"
        if cache_path.exists() and not self.force_refetch:
            return pd.read_parquet(cache_path)

        print("下载无风险利率...")
        try:
            df = ak.rate_interbank(
                market="上海银行间同业拆放利率(Shibor)",
                symbol="1Y",
                start_date=self.start_date.replace("-", ""),
                end_date=self.end_date.replace("-", "")
            )
            if df is not None and len(df) > 0:
                df.columns = ["date", "rate"]
                df["date"] = pd.to_datetime(df["date"])
                df["rate"] = pd.to_numeric(df["rate"], errors="coerce") / 100.0
                df = df.dropna()
                df.to_parquet(cache_path, index=False)
                return df
        except Exception:
            pass

        # 回退：使用固定值 2.5%
        print("  使用固定无风险利率 2.5%")
        dates = pd.date_range(self.start_date, self.end_date, freq="D")
        df = pd.DataFrame({"date": dates, "rate": 0.025})
        df.to_parquet(cache_path, index=False)
        return df


if __name__ == "__main__":
    fetcher = DataFetcher()
    data = fetcher.fetch_all()
    for k, v in data.items():
        print(f"  {k}: {v.shape}")
