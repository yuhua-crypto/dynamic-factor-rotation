"""
组合构建模块
============
将因子得分转换为投资组合权重

权重方案:
1. Equal Weight: 等权 (所有入选股票权重相同)
2. Score Weighted: 按得分比例分配权重
3. Risk Parity: 风险平价 (简化版: 按波动率倒数分配)

流程:
score → ranking → stock selection → constraint adjustment → final weights
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple
import yaml
from .constraints import PortfolioConstraints
import warnings
warnings.filterwarnings("ignore")


class PortfolioConstructor:
    """
    投资组合构建器
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        backtest_cfg = self.config["backtest"]
        self.n_stocks = backtest_cfg.get("n_stocks", 60)
        self.weight_scheme = backtest_cfg.get("weight_scheme", "score_weighted")
        self.constraints = PortfolioConstraints(config_path)

    # ============================================================
    # 主接口
    # ============================================================

    def construct(self, scores: pd.Series,
                  universe_df: pd.DataFrame,
                  industry_map: Optional[pd.Series] = None,
                  benchmark_weights: Optional[pd.Series] = None,
                  date=None) -> pd.Series:
        """
        根据得分构建投资组合

        参数:
            scores: 股票得分 (index=stock_code)
            universe_df: 可交易股票池 (含过滤标记)
            industry_map: 股票→行业映射
            benchmark_weights: 基准权重
            date: 当前日期

        返回:
            组合权重 (index=stock_code, sum=1)
        """
        if len(scores) == 0:
            return pd.Series(dtype=float)

        # 1. 剔除NaN得分
        scores = scores.dropna()

        # 2. 选取得分最高的N只股票
        n_select = min(self.n_stocks, len(scores))
        selected = scores.nlargest(n_select)

        # 3. 根据权重方案分配权重
        if self.weight_scheme == "equal":
            weights = pd.Series(1.0 / n_select, index=selected.index)
        elif self.weight_scheme == "score_weighted":
            weights = self._score_weighted(selected)
        elif self.weight_scheme == "risk_parity":
            weights = self._risk_parity(selected, universe_df, date)
        else:
            weights = pd.Series(1.0 / n_select, index=selected.index)

        # 4. 应用约束
        weights = self.constraints.apply_all(
            weights, universe_df, industry_map,
            benchmark_weights, date
        )

        return weights

    # ============================================================
    # 权重方案
    # ============================================================

    def _score_weighted(self, scores: pd.Series) -> pd.Series:
        """
        按得分比例分配权重
        w_i = softmax(score_i / temperature)
        temperature控制权重集中度
        """
        # Softmax: exp(score) / sum(exp(score))
        # 使用temperature=1.0
        scores_centered = scores - scores.mean()
        scores_clipped = scores_centered.clip(
            scores_centered.quantile(0.05),
            scores_centered.quantile(0.95)
        )

        # 数值稳定的softmax
        exp_scores = np.exp(scores_clipped - scores_clipped.max())
        weights = exp_scores / exp_scores.sum()

        return pd.Series(weights, index=scores.index)

    def _risk_parity(self, scores: pd.Series,
                     universe_df: pd.DataFrame,
                     date=None) -> pd.Series:
        """
        简化版风险平价: 按波动率倒数分配
        """
        # 获取波动率 (从universe_df)
        vol_map = {}

        if date is not None:
            date = pd.Timestamp(date)
            for code in scores.index:
                code_data = universe_df[
                    (universe_df["code"] == code)
                ]
                if len(code_data) > 10:
                    rets = code_data["close"].pct_change().dropna()
                    vol = rets.std()
                    if vol > 0:
                        vol_map[code] = vol

        if vol_map:
            inv_vol = pd.Series({
                c: 1.0 / vol_map.get(c, 0.05)
                for c in scores.index
            })
            weights = inv_vol / inv_vol.sum()
        else:
            weights = pd.Series(1.0 / len(scores), index=scores.index)

        return weights

    # ============================================================
    # 组合调整
    # ============================================================

    def adjust_for_turnover(self, new_weights: pd.Series,
                            old_weights: pd.Series,
                            max_turnover: float = 0.5) -> pd.Series:
        """
        换手率控制: 限制每期调仓幅度
        如果换手率超过max_turnover，按比例缩放调整量
        """
        aligned = pd.DataFrame({
            "new": new_weights,
            "old": old_weights
        }).fillna(0)

        turnover = (aligned["new"] - aligned["old"]).abs().sum()

        if turnover > max_turnover:
            scale = max_turnover / turnover
            adjusted = aligned["old"] + scale * (aligned["new"] - aligned["old"])
            adjusted = adjusted / adjusted.sum()
            return adjusted

        return new_weights

    def rebalance(self, scores: pd.Series,
                  old_weights: pd.Series,
                  universe_df: pd.DataFrame,
                  industry_map: Optional[pd.Series] = None,
                  date=None,
                  max_turnover: float = 0.5) -> Tuple[pd.Series, float]:
        """
        完整的调仓流程:
        1. 构建新组合
        2. 换手率控制
        3. 返回新权重和实际换手率
        """
        new_weights = self.construct(
            scores, universe_df, industry_map, date=date
        )

        # 换手率控制
        if old_weights is not None and len(old_weights) > 0:
            adjusted = self.adjust_for_turnover(
                new_weights, old_weights, max_turnover
            )
            turnover = (adjusted - old_weights.reindex(
                adjusted.index, fill_value=0
            )).abs().sum()
            return adjusted, turnover
        else:
            # 初始建仓
            turnover = new_weights.sum()  # =1.0
            return new_weights, turnover
