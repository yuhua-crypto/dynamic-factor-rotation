"""
因子相关性与冗余分析
====================
- 因子相关性矩阵 (截面平均)
- 因子聚类分析
- 冗余因子检测
- VIF (方差膨胀因子) 分析

目的:
- 识别高相关因子对/组
- 避免多重共线性
- 为因子选择提供依据
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")


class FactorCorrelation:
    """
    因子相关性分析器
    """

    def __init__(self):
        pass

    # ============================================================
    # 相关性矩阵
    # ============================================================

    def compute_correlation(self, factors_df: pd.DataFrame,
                            method: str = "spearman") -> pd.DataFrame:
        """
        计算因子截面相关性矩阵
        对每期计算相关性，取时间序列均值
        """
        corr_list = []

        for date in factors_df.index.get_level_values("date").unique():
            cross = factors_df.xs(date, level="date")
            if len(cross) < 10:
                continue

            if method == "spearman":
                corr = cross.corr(method="spearman")
            else:
                corr = cross.corr(method="pearson")

            corr_list.append(corr)

        if not corr_list:
            return pd.DataFrame()

        # 平均相关性矩阵
        avg_corr = sum(corr_list) / len(corr_list)
        return avg_corr

    def compute_correlation_over_time(self, factors_df: pd.DataFrame,
                                      window: int = 60) -> Dict[str, pd.Series]:
        """
        计算因子间相关性的时间序列
        返回: 配对因子的滚动相关性序列
        """
        factors = factors_df.columns
        pairs = {}

        for i, f1 in enumerate(factors):
            for f2 in factors[i + 1:]:
                pair_name = f"{f1}__{f2}"
                corr_series = []

                dates = sorted(factors_df.index.get_level_values("date").unique())
                for j, date in enumerate(dates):
                    if j < window:
                        continue
                    window_dates = dates[j - window:j]
                    mask = factors_df.index.get_level_values("date").isin(
                        window_dates
                    )
                    window_data = factors_df[mask][[f1, f2]].dropna()
                    if len(window_data) < 30:
                        continue
                    corr = stats.spearmanr(
                        window_data[f1], window_data[f2]
                    )[0]
                    corr_series.append({"date": date, "corr": corr})

                if corr_series:
                    pairs[pair_name] = pd.DataFrame(corr_series).set_index("date")["corr"]

        return pairs

    # ============================================================
    # 冗余因子检测
    # ============================================================

    def find_redundant_factors(self, factors_df: pd.DataFrame,
                               threshold: float = 0.7) -> List[Tuple[str, str, float]]:
        """
        查找高相关因子对
        返回: [(factor1, factor2, correlation), ...]
        """
        corr_matrix = self.compute_correlation(factors_df)
        factors = corr_matrix.columns
        redundant = []

        for i, f1 in enumerate(factors):
            for f2 in factors[i + 1:]:
                corr_val = abs(corr_matrix.loc[f1, f2])
                if corr_val > threshold:
                    redundant.append((f1, f2, corr_val))

        # 按相关性降序排列
        redundant.sort(key=lambda x: x[2], reverse=True)
        return redundant

    def compute_vif(self, factors_df: pd.DataFrame) -> pd.Series:
        """
        计算每个因子的VIF (方差膨胀因子)
        VIF > 5 → 存在共线性问题
        VIF > 10 → 严重共线性
        """
        vif_results = {}

        for i, col in enumerate(factors_df.columns):
            # 用其他因子回归这个因子
            y = factors_df[col].dropna()
            X = factors_df.drop(columns=[col]).loc[y.index]
            X = X.dropna()

            if len(X) < 10:
                vif_results[col] = np.nan
                continue

            # 对齐
            common_idx = y.index.intersection(X.index)
            y = y.loc[common_idx]
            X = X.loc[common_idx]

            if len(y) < 10:
                vif_results[col] = np.nan
                continue

            # 使用最小二乘回归
            try:
                from numpy.linalg import lstsq
                X_with_intercept = np.column_stack([
                    np.ones(len(X)), X.values
                ])
                beta, residuals, rank, _ = lstsq(X_with_intercept, y.values)

                y_pred = X_with_intercept @ beta
                ss_res = np.sum((y.values - y_pred) ** 2)
                ss_tot = np.sum((y.values - y.values.mean()) ** 2)

                if ss_tot == 0:
                    vif_results[col] = np.nan
                    continue

                r_squared = 1 - ss_res / ss_tot
                vif = 1.0 / (1.0 - r_squared) if r_squared < 1.0 else np.inf
                vif_results[col] = vif
            except Exception:
                vif_results[col] = np.nan

        return pd.Series(vif_results).sort_values(ascending=False)

    # ============================================================
    # 因子聚类
    # ============================================================

    def cluster_factors(self, factors_df: pd.DataFrame,
                        n_clusters: int = 5) -> Dict[int, List[str]]:
        """
        基于相关性的因子聚类
        使用层次聚类，将相似因子分组
        """
        corr_matrix = self.compute_correlation(factors_df)

        # 转为距离矩阵: distance = 1 - |correlation|
        dist_matrix = 1 - np.abs(corr_matrix.values)

        # 层次聚类
        try:
            Z = linkage(dist_matrix[np.triu_indices_from(dist_matrix, k=1)],
                       method="ward")
            clusters = fcluster(
                Z, n_clusters, criterion="maxclust"
            )
        except Exception:
            # 备选: 直接使用相关性分组
            clusters = np.arange(len(corr_matrix.columns)) % n_clusters + 1

        # 分组
        result = {}
        for i, col in enumerate(corr_matrix.columns):
            cluster_id = clusters[i]
            result.setdefault(cluster_id, []).append(col)

        return result

    # ============================================================
    # 综合报告
    # ============================================================

    def full_report(self, factors_df: pd.DataFrame) -> Dict:
        """完整的因子相关性分析报告"""
        corr_matrix = self.compute_correlation(factors_df)
        redundant = self.find_redundant_factors(factors_df)
        vif = self.compute_vif(factors_df)

        print("\n" + "=" * 60)
        print("因子相关性分析报告")
        print("=" * 60)

        if redundant:
            print(f"\n高相关因子对 (|corr| > 0.7): {len(redundant)} 对")
            for f1, f2, corr_val in redundant[:10]:  # 显示前10对
                print(f"  {f1} <-> {f2}: {corr_val:.3f}")
        else:
            print("\n未发现高相关因子对 (|corr| > 0.7)")

        if not vif.empty:
            high_vif = vif[vif > 5]
            if len(high_vif) > 0:
                print(f"\n高VIF因子 (VIF > 5): {len(high_vif)} 个")
                for factor, vif_val in high_vif.items():
                    print(f"  {factor}: VIF = {vif_val:.1f}")
            else:
                print("\n所有因子VIF均在合理范围 (< 5)")

        return {
            "corr_matrix": corr_matrix,
            "redundant_pairs": redundant,
            "vif": vif,
        }
