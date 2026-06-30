"""
因子权重预测器
==============
高层接口，整合:
- 模型加载/训练
- 因子权重预测
- 基准模型预测 (等权/IC-IR/消融)
- 权重序列生成
"""

import pandas as pd
import numpy as np
import torch
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import yaml

from .attention_fusion import (
    AttentionFusionNetwork,
    FactorWeightPredictor,
)
from .trainer import FactorModelTrainer


class WeightPredictor:
    """
    因子权重预测器 — 统一接口
    支持主模型和多个基准模型
    """

    def __init__(self, config_path: str = "config.yaml",
                 factor_names: List[str] = None):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.model_cfg = self.config.get("model", {})
        self.factor_names = factor_names or []
        self.n_factors = len(self.factor_names)

        # 模型
        self.model: Optional[AttentionFusionNetwork] = None
        self.predictor: Optional[FactorWeightPredictor] = None
        self.trainer: Optional[FactorModelTrainer] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # 模型初始化
    # ============================================================

    def build_model(self) -> AttentionFusionNetwork:
        """构建模型"""
        attn_cfg = self.model_cfg.get("attention", {})
        lstm_cfg = self.model_cfg.get("lstm", {})

        model = AttentionFusionNetwork(
            n_factors=self.n_factors,
            memory_dim=self.config.get("factor_memory", {}).get("memory_dim", 8),
            d_state=attn_cfg.get("d_state", 32),
            d_context=attn_cfg.get("d_context", 64),
            d_embed=attn_cfg.get("d_embed", 32),
            n_heads=attn_cfg.get("n_heads", 4),
            lstm_hidden=lstm_cfg.get("hidden_dim", 32),
            lstm_layers=lstm_cfg.get("n_layers", 2),
            dropout=attn_cfg.get("dropout", 0.2),
        )

        self.model = model
        self.predictor = FactorWeightPredictor(
            model, self.factor_names, self.device
        )
        self.trainer = FactorModelTrainer(
            model, self.factor_names, self.config
        )
        return model

    # ============================================================
    # 主模型预测
    # ============================================================

    def predict_weights(self, factor_memory: np.ndarray,
                        market_state: np.ndarray) -> np.ndarray:
        """预测因子权重"""
        if self.predictor is None:
            raise RuntimeError("请先调用build_model()")

        return self.predictor.predict(factor_memory, market_state)

    def predict_weight_series(self,
                              factor_memory_df: pd.DataFrame,
                              market_states_df: pd.DataFrame,
                              dates: List = None) -> pd.DataFrame:
        """
        生成因子权重时间序列
        返回: DataFrame (date × factor)
        """
        if dates is None:
            dates = sorted(market_states_df.index)

        weights_list = []

        for i, date in enumerate(dates):
            try:
                # 获取当期市场状态
                ms = market_states_df.loc[date].values.astype(np.float32)

                # 获取当期因子记忆
                fm_data = factor_memory_df.loc[
                    factor_memory_df.index.get_level_values("date") == date
                ]

                # 构建记忆矩阵
                memory_dim = self.config.get("factor_memory", {}).get("memory_dim", 8)
                fm = np.zeros((self.n_factors, memory_dim), dtype=np.float32)
                for j, f in enumerate(self.factor_names):
                    if f in fm_data.index.get_level_values("factor"):
                        fm[j] = fm_data.xs(f, level="factor").values[:memory_dim]

                weights = self.predict_weights(fm, ms)
                weights_list.append({
                    "date": pd.Timestamp(date),
                    **{f: w for f, w in zip(self.factor_names, weights)}
                })
            except Exception as e:
                continue

        if not weights_list:
            return pd.DataFrame()

        result = pd.DataFrame(weights_list).set_index("date")
        return result

    # ============================================================
    # 基准模型预测
    # ============================================================

    def predict_equal_weight(self) -> np.ndarray:
        """基准1: 等权"""
        return np.ones(self.n_factors) / self.n_factors

    def predict_ic_ir_weight(self, ic_df: pd.DataFrame,
                             lookback: int = 12) -> np.ndarray:
        """
        基准2: IC-IR加权
        因子权重 ∝ IC_IR (IC均值/IC标准差)
        """
        if ic_df is None or len(ic_df) == 0:
            return self.predict_equal_weight()

        # 使用最近的lookback个月数据
        recent_ic = ic_df.tail(lookback)

        weights = {}
        for factor_name in self.factor_names:
            if factor_name in recent_ic.columns:
                ic_series = recent_ic[factor_name].dropna()
                if len(ic_series) > 0:
                    ic_mean = ic_series.mean()
                    ic_std = ic_series.std()
                    ir = ic_mean / ic_std if ic_std > 0 else 0
                    weights[factor_name] = max(ir, 0.01)  # 最低权重

        # 归一化
        total = sum(weights.values())
        if total > 0:
            return np.array([weights.get(f, 0.01) / total
                           for f in self.factor_names])

        return self.predict_equal_weight()

    def predict_regime_equal_weight(self, regime: int,
                                    factor_performance_by_regime: Dict) -> np.ndarray:
        """
        基准4: 纯HMM状态等权切换
        在每个市场状态下，只使用在该状态下表现最好的N/2个因子
        """
        if factor_performance_by_regime is None:
            return self.predict_equal_weight()

        regime_key = str(regime)
        if regime_key not in factor_performance_by_regime:
            return self.predict_equal_weight()

        performance = factor_performance_by_regime[regime_key]

        # 取前50%的因子
        n_select = max(self.n_factors // 2, 3)
        sorted_factors = sorted(
            performance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:n_select]

        selected = set(f for f, _ in sorted_factors)
        weights = np.array([
            1.0 / n_select if f in selected else 0.0
            for f in self.factor_names
        ])

        return weights

    # ============================================================
    # 模型保存/加载
    # ============================================================

    def save_model(self, path: str):
        """保存模型权重"""
        if self.model is not None:
            torch.save({
                "model_state": self.model.state_dict(),
                "factor_names": self.factor_names,
                "n_factors": self.n_factors,
            }, path)

    def load_model(self, path: str):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device)
        self.factor_names = checkpoint["factor_names"]
        self.n_factors = checkpoint["n_factors"]
        self.build_model()
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
