"""
因子注册中心
============
统一管理所有因子:
- 注册/获取因子
- 批量计算所有因子
- 因子元数据管理
- 因子数据缓存为parquet

因子列表 (18个，含2个额外情绪因子):
  价值: ep_ttm, bp, sp_ttm, ocf_ev
  动量: ret_1m, ret_3m, ret_12m_1m, ret_1m_reversal
  质量: roe_ttm, gross_margin, accruals
  波动: vol_1m, idiosyncratic_vol
  流动性: ln_cap, turnover_1m
  成长: earnings_growth
  情绪: amplitude_1m, volume_ratio, price_position
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import yaml
from pathlib import Path
from datetime import datetime

from .base import FactorBase
from .value import EPFactor, BPFactor, SPFactor, OCFFactor
from .momentum import (
    Ret1MMomentum, Ret3MMomentum,
    Ret12M1MMomentum, ShortReversal
)
from .quality import ROEFactor, GrossMarginFactor, AccrualsFactor
from .volatility import Volatility1M, IdiosyncraticVol
from .liquidity import SizeFactor, TurnoverFactor
from .growth import EarningsGrowth
from .sentiment import AmplitudeFactor, VolumeRatioFactor, PricePositionFactor


class FactorRegistry:
    """
    因子注册中心
    管理所有因子的生命周期
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.processed_dir = Path(self.config["data"]["processed_dir"])
        self._factors: Dict[str, FactorBase] = {}
        self._metadata: Dict[str, dict] = {}
        self._register_all()

    # ============================================================
    # 因子注册
    # ============================================================

    def _register_all(self):
        """注册全部因子"""
        # 价值因子 (4)
        self.register(EPFactor())
        self.register(BPFactor())
        self.register(SPFactor())
        self.register(OCFFactor())

        # 动量因子 (4)
        self.register(Ret1MMomentum())
        self.register(Ret3MMomentum())
        self.register(Ret12M1MMomentum())
        self.register(ShortReversal())

        # 质量因子 (3)
        self.register(ROEFactor())
        self.register(GrossMarginFactor())
        self.register(AccrualsFactor())

        # 波动率因子 (2)
        self.register(Volatility1M())
        self.register(IdiosyncraticVol())

        # 流动性/规模因子 (2)
        self.register(SizeFactor())
        self.register(TurnoverFactor())

        # 成长因子 (1)
        self.register(EarningsGrowth())

        # 情绪因子 (3) — 增加多样性
        self.register(AmplitudeFactor())
        self.register(VolumeRatioFactor())
        self.register(PricePositionFactor())

    def register(self, factor: FactorBase):
        """注册单个因子"""
        self._factors[factor.name] = factor
        self._metadata[factor.name] = {
            "name": factor.name,
            "category": factor.category,
            "direction": 1,  # 1=正向(值越大预期收益越高)
        }

    # ============================================================
    # 因子计算
    # ============================================================

    def compute_all(self, data: pd.DataFrame,
                    industry_map: Optional[pd.Series] = None,
                    use_cache: bool = True) -> pd.DataFrame:
        """
        批量计算所有因子
        返回: DataFrame with MultiIndex [code, date], columns=因子名
        """
        cache_path = self.processed_dir / "all_factors.parquet"

        if use_cache and cache_path.exists():
            print("从缓存加载因子数据...")
            factors_df = pd.read_parquet(cache_path)
            # 验证因子列完整性
            missing = set(self._factors.keys()) - set(factors_df.columns)
            if not missing:
                print(f"  加载 {len(factors_df.columns)} 个因子, "
                      f"{factors_df.index.get_level_values('code').nunique()} 只股票")
                return factors_df
            else:
                print(f"  缓存缺少 {len(missing)} 个因子，仅计算缺失部分...")
                # 从缓存加载已有因子，只计算缺失的
                factor_series = {c: factors_df[c] for c in factors_df.columns}
                to_compute = {n: self._factors[n] for n in missing}
        else:
            factor_series = {}
            to_compute = self._factors

        n_to_compute = len(to_compute)
        print(f"开始计算 {n_to_compute} 个因子...")
        errors = []

        for i, (name, factor) in enumerate(to_compute.items()):
            total = n_to_compute
            try:
                print(f"  [{i+1}/{total}] 计算 {name} "
                      f"({factor.category})...", end=" ")
                raw = factor.compute(data)

                if raw is not None and len(raw) > 0:
                    # 后处理
                    processed = factor.compute_processed(data, industry_map)
                    factor_series[name] = processed
                    coverage = processed.notna().mean()
                    print(f"✓ 覆盖度 {coverage:.1%}")
                else:
                    print("✗ 返回空值")
                    errors.append(name)
            except Exception as e:
                print(f"✗ 错误: {e}")
                errors.append(name)

        if errors:
            print(f"\n警告: {len(errors)} 个因子计算失败: {errors}")

        if not factor_series:
            raise RuntimeError("所有因子计算失败")

        # 合并为DataFrame
        factors_df = pd.DataFrame(factor_series)
        factors_df.index.names = ["code", "date"]

        # 缓存
        factors_df.to_parquet(cache_path, index=True)
        print(f"\n因子数据已缓存: {factors_df.shape[1]} 个因子, "
              f"{factors_df.index.get_level_values('code').nunique()} 只股票")

        return factors_df

    def compute_single(self, name: str,
                       data: pd.DataFrame,
                       industry_map: Optional[pd.Series] = None) -> pd.Series:
        """计算单个因子"""
        if name not in self._factors:
            raise KeyError(f"未知因子: {name}")

        factor = self._factors[name]
        return factor.compute_processed(data, industry_map)

    # ============================================================
    # 查询接口
    # ============================================================

    @property
    def factor_names(self) -> List[str]:
        return list(self._factors.keys())

    @property
    def n_factors(self) -> int:
        return len(self._factors)

    def get_categories(self) -> Dict[str, List[str]]:
        """按类别分组"""
        cats = {}
        for name, meta in self._metadata.items():
            cat = meta["category"]
            cats.setdefault(cat, []).append(name)
        return cats

    def get_factor(self, name: str) -> Optional[FactorBase]:
        return self._factors.get(name)

    def get_metadata(self) -> pd.DataFrame:
        """获取因子元数据DataFrame"""
        return pd.DataFrame(self._metadata).T

    def print_summary(self):
        """打印因子清单"""
        print("\n" + "=" * 60)
        print("因子注册清单")
        print("=" * 60)
        cats = self.get_categories()
        for cat, names in cats.items():
            print(f"\n  [{cat}] ({len(names)}个):")
            for n in names:
                print(f"    - {n}")

    # ============================================================
    # 因子数据质量检查
    # ============================================================

    def quality_check(self, factors_df: pd.DataFrame) -> Dict:
        """因子数据质量检查"""
        report = {
            "n_factors": factors_df.shape[1],
            "n_stocks": factors_df.index.get_level_values("code").nunique(),
            "n_dates": factors_df.index.get_level_values("date").nunique(),
            "factor_details": []
        }

        for col in factors_df.columns:
            series = factors_df[col]
            report["factor_details"].append({
                "name": col,
                "coverage": series.notna().mean(),
                "mean": series.mean(),
                "std": series.std(),
                "skewness": series.skew(),
                "kurtosis": series.kurtosis(),
            })

        # 问题检测
        report["warnings"] = []
        for detail in report["factor_details"]:
            if detail["coverage"] < 0.5:
                report["warnings"].append(
                    f"{detail['name']}: 覆盖率过低 {detail['coverage']:.1%}"
                )
            if abs(detail["skewness"]) > 3:
                report["warnings"].append(
                    f"{detail['name']}: 偏度过大 {detail['skewness']:.2f}"
                )

        return report
