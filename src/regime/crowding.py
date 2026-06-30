"""
因子拥挤度监测 (Factor Crowding)
=================================
监测因子是否被过度交易，作为反向信号。

拥挤因子特征:
1. 高频多空收益: 因子被追捧时，多空组合短期收益异常高
2. 因子估值价差: 因子top-bottom的因子值差距是否处于极端位置
3. 因子换手率: 组合如果持续在高换手，说明拥挤
4. 因子收益反转风险: 拥挤因子容易发生踩踏

设计理念:
因子拥挤度是因子投资的"风险管理"维度。
当因子过于拥挤时，即使基本面有效，也可能因资金踩踏而失效。
监测拥挤度帮助我们在因子拥挤时降低配比，在因子被忽视时增加配比。
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import yaml
from scipy import stats


class CrowdingMonitor:
    """
    因子拥挤度监测器
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.crowding_threshold = self.config.get("factor_memory", {}).get(
            "crowding_threshold", 0.15
        )

    # ============================================================
    # 主接口
    # ============================================================

    def compute_crowding(self, factors_df: pd.DataFrame,
                         returns_data: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有因子的拥挤度得分
        返回: DataFrame (date × factor), 值越大越拥挤
        """
        print("计算因子拥挤度...")

        all_crowding = []

        for factor_name in factors_df.columns:
            crowding = self._single_factor_crowding(
                factors_df[factor_name], returns_data
            )
            if crowding is not None:
                crowding["factor"] = factor_name
                all_crowding.append(crowding)

        if not all_crowding:
            print("  警告: 无法计算拥挤度")
            return pd.DataFrame()

        result = pd.concat(all_crowding, ignore_index=True)
        result = result.pivot(
            index="date", columns="factor", values="crowding_score"
        )

        return result

    def _single_factor_crowding(self, factor_values: pd.Series,
                                returns_data: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        计算单个因子的拥挤度时间序列
        """
        # 准备收益数据 (对齐MultiIndex)
        idx = returns_data.set_index(["code", "date"]).index
        ret = returns_data.groupby("code")["close"].pct_change()
        ret.index = idx
        common_idx = factor_values.index.intersection(ret.index)
        if len(common_idx) < 100:
            return None

        df = pd.DataFrame({
            "factor": factor_values.reindex(common_idx),
            "ret": ret.reindex(common_idx)
        }).dropna()

        if len(df) < 100:
            return None

        # 快速版: 按月计算拥挤度 (因子多空收益的z-score)
        from scipy import stats
        df_idx = df.reset_index()
        df_idx["year_month"] = df_idx["date"].dt.to_period("M")

        monthly_scores = {}
        for ym, group in df_idx.groupby("year_month"):
            if len(group) >= 30:
                try:
                    q80 = group["factor"].quantile(0.8)
                    q20 = group["factor"].quantile(0.2)
                    top_ret = group[group["factor"] >= q80]["ret"].mean()
                    bot_ret = group[group["factor"] <= q20]["ret"].mean()
                    monthly_scores[ym] = top_ret - bot_ret
                except Exception:
                    monthly_scores[ym] = 0.0

        if len(monthly_scores) < 6:
            return None

        # z-score标准化
        score_series = pd.Series(monthly_scores).sort_index()
        mu, sigma = score_series.mean(), score_series.std()
        if sigma and sigma > 0:
            score_series = (score_series - mu) / sigma

        # 转为日频
        all_dates = sorted(df.index.get_level_values("date").unique())
        rows = []
        for d in all_dates:
            ym = pd.Timestamp(d).to_period("M")
            rows.append({
                "date": pd.Timestamp(d),
                "crowding_score": score_series.get(ym, 0.0)
            })

        return pd.DataFrame(rows)

    def _crowding_score(self, window_data: pd.DataFrame) -> float:
        """
        计算拥挤度综合得分
        综合3个维度:
        1. 多空收益是否异常高 (过去一段时间多空收益远超均值)
        2. 因子估值极端程度
        3. 因子多空收益反转风险 (近期多空收益的回撤)
        """
        dates = sorted(window_data.index.get_level_values("date").unique())
        n_dates = len(dates)

        if n_dates < 10:
            return 0.0

        # 1. 多空收益维度
        long_short_rets = []
        for d in dates:
            day_data = window_data[
                window_data.index.get_level_values("date") == d
            ]
            if len(day_data) < 20:
                continue

            q80 = day_data["factor"].quantile(0.8)
            q20 = day_data["factor"].quantile(0.2)

            top_ret = day_data[day_data["factor"] >= q80]["ret"].mean()
            bottom_ret = day_data[day_data["factor"] <= q20]["ret"].mean()
            long_short_rets.append(top_ret - bottom_ret)

        if not long_short_rets:
            return 0.0

        ls_array = np.array(long_short_rets)

        # 近期 (后一半) 多空收益相对历史 (前一半) 的异常程度
        mid = len(ls_array) // 2
        recent_ls = ls_array[mid:]
        historical_ls = ls_array[:mid]

        if len(historical_ls) > 0 and historical_ls.std() > 0:
            ls_zscore = (recent_ls.mean() - historical_ls.mean()) / historical_ls.std()
        else:
            ls_zscore = 0.0

        # 近期多空收益的回撤 (反转风险)
        if len(recent_ls) > 0:
            recent_cumsum = np.cumsum(recent_ls)
            peak = np.maximum.accumulate(recent_cumsum)
            drawdown = (peak - recent_cumsum)
            max_dd = drawdown.max() if len(drawdown) > 0 else 0
            dd_ratio = max_dd / (abs(recent_cumsum[-1]) + 1e-10) if recent_cumsum[-1] != 0 else 0
        else:
            dd_ratio = 0.0

        # 2. 因子估值极端程度
        latest_factors = window_data[
            window_data.index.get_level_values("date") == dates[-1]
        ]["factor"]
        if len(latest_factors) > 20:
            factor_spread = (
                latest_factors.quantile(0.9) - latest_factors.quantile(0.1)
            )
            # 与历史spread比较
            historical_spreads = []
            for d in dates[:-1]:
                day_factors = window_data[
                    window_data.index.get_level_values("date") == d
                ]["factor"]
                if len(day_factors) > 20:
                    spread = day_factors.quantile(0.9) - day_factors.quantile(0.1)
                    historical_spreads.append(spread)

            if historical_spreads:
                avg_spread = np.mean(historical_spreads)
                std_spread = np.std(historical_spreads)
                if std_spread > 0:
                    spread_zscore = (factor_spread - avg_spread) / std_spread
                else:
                    spread_zscore = 0.0
            else:
                spread_zscore = 0.0
        else:
            spread_zscore = 0.0

        # 3. 综合得分: 加权平均
        score = (
            min(max(ls_zscore, -3), 3) * 0.5 +      # 多空收益异常度 (权重0.5)
            min(max(spread_zscore, -3), 3) * 0.3 +   # 估值极端度 (权重0.3)
            min(max(dd_ratio, 0), 3) * 0.2            # 反转风险 (权重0.2)
        )

        return float(np.clip(score, -3, 3))

    # ============================================================
    # 拥挤度信号解读
    # ============================================================

    def get_crowding_signal(self, crowding_scores: pd.Series) -> pd.Series:
        """
        将拥挤度得分转为交易信号:
        - 拥挤 (score > threshold): 减配该因子
        - 正常: 中性
        - 被忽视 (score < -threshold): 增配该因子
        """
        signal = pd.Series(0.0, index=crowding_scores.index)
        signal[crowding_scores > self.crowding_threshold] = -1.0
        signal[crowding_scores < -self.crowding_threshold] = 1.0
        return signal

    def get_crowding_alerts(self, crowding_df: pd.DataFrame,
                            date) -> List[str]:
        """获取某日的拥挤度警报"""
        if date not in crowding_df.index:
            return []

        alerts = []
        day_crowding = crowding_df.loc[date]

        for factor, score in day_crowding.items():
            if score > self.crowding_threshold:
                alerts.append(f"⚠ {factor}: 拥挤 (score={score:.2f})")
            elif score < -self.crowding_threshold:
                alerts.append(f"💡 {factor}: 被忽视 (score={score:.2f})")

        return alerts
