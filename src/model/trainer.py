"""
模型训练器
==========
滚动窗口训练框架，专门为金融时序设计:

训练策略:
- 滚动窗口 (Walk-Forward / Expanding Window)
- 训练窗口: 36个月
- 验证窗口: 6个月
- 测试窗口: 1个月
- 步进: 每月一步

损失函数:
- 主损失: -RankIC(composite_score, forward_return)
- 正则化:
  - 因子权重变化惩罚 (避免大幅换仓)
  - Weight Decay (L2正则)
  - 注意力权重的熵惩罚 (鼓励多样性)

验证指标:
- Rank IC (前向收益)
- 分层多空收益
- 因子权重集中度
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple, Callable
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from .attention_fusion import AttentionFusionNetwork


class RankICLoss(nn.Module):
    """
    Rank IC损失函数
    最大化复合得分与未来收益的秩相关系数

    Loss = -RankIC(score, forward_return) + λ_turnover * ||w_t - w_{t-1}||²
    """

    def __init__(self, turnover_lambda: float = 0.01):
        super().__init__()
        self.turnover_lambda = turnover_lambda

    def forward(self, scores: torch.Tensor,
                returns: torch.Tensor,
                prev_weights: Optional[torch.Tensor] = None,
                curr_weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        scores: [n_factors] — 各因子得分/权重
        returns: [n_factors] — 因子对应收益
        """
        # 简单IC: scores与returns的Pearson相关系数
        valid = ~(torch.isnan(scores) | torch.isnan(returns))
        if valid.sum() >= 3:
            s_valid = scores[valid]
            r_valid = returns[valid]
            s_c = s_valid - s_valid.mean()
            r_c = r_valid - r_valid.mean()
            cov = (s_c * r_c).sum()
            denom = torch.sqrt((s_c ** 2).sum() * (r_c ** 2).sum())
            ic = cov / denom if denom > 1e-8 else torch.tensor(0.0)
        else:
            ic = torch.tensor(0.0)

        ic_loss = -ic

        # 因子权重变化惩罚
        turnover_penalty = 0.0
        if prev_weights is not None and curr_weights is not None:
            weight_change = ((curr_weights - prev_weights) ** 2).sum()
            turnover_penalty = self.turnover_lambda * weight_change

        total_loss = ic_loss + turnover_penalty

        metrics = {
            "ic_loss": ic_loss.item(),
            "turnover_penalty": turnover_penalty if isinstance(turnover_penalty, float)
            else turnover_penalty.item(),
        }

        return total_loss, metrics


class FactorModelTrainer:
    """
    因子融合模型训练器
    实现滚动窗口训练和验证
    """

    def __init__(self, model: AttentionFusionNetwork,
                 factor_names: List[str],
                 config: dict = None):
        self.model = model
        self.factor_names = factor_names
        self.config = config or {}

        train_cfg = self.config.get("model", {}).get("training", {})
        self.train_window = train_cfg.get("train_window_months", 36)
        self.valid_window = train_cfg.get("valid_window_months", 6)
        self.test_window = train_cfg.get("test_window_months", 1)
        self.batch_size = train_cfg.get("batch_size", 64)
        self.lr = train_cfg.get("learning_rate", 0.001)
        self.weight_decay = train_cfg.get("weight_decay", 0.0001)
        self.max_epochs = train_cfg.get("max_epochs", 200)
        self.patience = train_cfg.get("early_stopping_patience", 20)
        self.turnover_lambda = train_cfg.get("turnover_lambda", 0.01)

        self.criterion = RankICLoss(self.turnover_lambda)

        # 训练历史
        self.history: List[Dict] = []

    # ============================================================
    # 主训练接口
    # ============================================================

    def train_walk_forward(self,
                           factors_df: pd.DataFrame,
                           factor_memory_df: pd.DataFrame,
                           market_states_df: pd.DataFrame,
                           forward_returns: pd.Series,
                           n_windows: int = None) -> List[Dict]:
        """
        滚动窗口训练

        参数:
            factors_df: 因子值 [code × date, factors]
            factor_memory_df: 因子记忆 [date × factor, memory_features]
            market_states_df: 市场状态 [date, features]
            forward_returns: 前向收益 [code × date]
            n_windows: 训练窗口数 (None=全部)

        返回:
            每个窗口的训练结果列表
        """
        dates = sorted(market_states_df.index)
        window_size = self.train_window + self.valid_window + self.test_window

        if n_windows is None:
            n_windows = len(dates) - window_size

        results = []
        print(f"\n开始滚动训练: {n_windows} 个窗口, "
              f"每窗口 {window_size} 个月")

        for w in range(n_windows):
            # 划分数据集
            train_end = w + self.train_window
            valid_end = train_end + self.valid_window
            test_end = valid_end + self.test_window

            train_dates = dates[w:train_end]
            valid_dates = dates[train_end:valid_end]
            test_dates = dates[valid_end:test_end]

            print(f"\n  窗口 {w+1}/{n_windows}: "
                  f"训练 {dates[w].strftime('%Y-%m')}~{dates[train_end-1].strftime('%Y-%m')}, "
                  f"验证 {dates[train_end].strftime('%Y-%m')}~{dates[valid_end-1].strftime('%Y-%m')}, "
                  f"测试 {dates[valid_end].strftime('%Y-%m')}~{dates[test_end-1].strftime('%Y-%m')}")

            # 准备训练数据
            train_data = self._prepare_window_data(
                factors_df, factor_memory_df, market_states_df,
                forward_returns, train_dates
            )
            valid_data = self._prepare_window_data(
                factors_df, factor_memory_df, market_states_df,
                forward_returns, valid_dates
            )

            if train_data is None or valid_data is None:
                print("    跳过: 数据不足")
                continue

            # 训练
            train_result = self._train_one_window(
                train_data, valid_data
            )

            # 测试
            if len(test_dates) > 0:
                test_data = self._prepare_window_data(
                    factors_df, factor_memory_df, market_states_df,
                    forward_returns, test_dates
                )
                if test_data is not None:
                    test_result = self._evaluate(test_data, "test")
                    train_result.update({
                        f"test_{k}": v for k, v in test_result.items()
                    })

            train_result["window"] = w
            train_result["train_period"] = (
                f"{dates[w].strftime('%Y-%m')}-{dates[test_end-1].strftime('%Y-%m')}"
            )
            results.append(train_result)
            self.history.append(train_result)

        return results

    # ============================================================
    # 单窗口训练
    # ============================================================

    def _train_one_window(self, train_data: Dict,
                          valid_data: Dict) -> Dict:
        """训练单个窗口"""
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

        best_valid_ic = -np.inf
        best_state = None
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model.train()

            # 训练步
            train_metrics = self._train_step(train_data, optimizer)

            # 验证步
            valid_metrics = self._evaluate(valid_data, "valid")

            scheduler.step(valid_metrics.get("ic_loss", 0))

            # 早停检查
            valid_ic = valid_metrics.get("rank_ic", -np.inf)
            if valid_ic > best_valid_ic:
                best_valid_ic = valid_ic
                best_state = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                break

            if epoch % 20 == 0:
                print(f"    Epoch {epoch}: train_ic={train_metrics.get('rank_ic', 0):.4f}, "
                      f"valid_ic={valid_ic:.4f}")

        # 恢复最佳模型
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_valid_ic": best_valid_ic,
            "final_epoch": epoch + 1,
            **valid_metrics
        }

    def _train_step(self, data: Dict, optimizer) -> Dict:
        """单步训练"""
        optimizer.zero_grad()

        # 前向传播 (添加batch维度)
        factor_memory = torch.FloatTensor(data["factor_memory"]).unsqueeze(0)
        market_state = torch.FloatTensor(data["market_state"]).unsqueeze(0)

        weights, attention = self.model(factor_memory, market_state)
        weights = weights.squeeze(0)  # 移除batch维度

        # 计算复合得分 (对齐因子数量: weights可能包含失败因子)
        factor_values = torch.FloatTensor(data["factor_values"])
        n_vals = factor_values.shape[-1]
        weights = weights[:n_vals] if weights.shape[-1] > n_vals else weights
        factor_values = factor_values[:weights.shape[-1]] if factor_values.shape[-1] > weights.shape[-1] else factor_values
        scores = (weights * factor_values).sum(dim=-1)

        # 损失
        returns = torch.FloatTensor(data["returns"])
        returns = returns[:n_vals] if len(returns) > n_vals else returns

        loss, metrics = self.criterion(scores, returns)

        # 额外指标
        with torch.no_grad():
            metrics["rank_ic"] = -metrics["ic_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()

        return metrics

    # ============================================================
    # 评估
    # ============================================================

    def _evaluate(self, data: Dict, prefix: str) -> Dict:
        """评估模型"""
        self.model.eval()

        with torch.no_grad():
            factor_memory = torch.FloatTensor(data["factor_memory"]).unsqueeze(0)
            market_state = torch.FloatTensor(data["market_state"]).unsqueeze(0)

            weights, attention = self.model(factor_memory, market_state)
            weights = weights.squeeze(0)

            # 复合得分 (对齐因子数量)
            factor_values = torch.FloatTensor(data["factor_values"])
            n_vals = factor_values.shape[-1]
            w = weights[:n_vals] if weights.shape[-1] > n_vals else weights
            fv = factor_values[:w.shape[-1]] if factor_values.shape[-1] > w.shape[-1] else factor_values
            scores = (w * fv).sum(dim=-1)

            # Rank IC
            returns = torch.FloatTensor(data["returns"])
            ic = self._compute_rank_ic(scores, returns)

            # 因子权重信息
            weight_concentration = (
                (weights ** 2).sum() / (weights.sum() ** 2)
            ).item()  # HHI

        return {
            f"{prefix}_rank_ic": ic,
            f"{prefix}_weight_hhi": weight_concentration,
            "weights": weights.numpy().tolist(),
        }

    # ============================================================
    # 数据准备
    # ============================================================

    def _prepare_window_data(self,
                             factors_df: pd.DataFrame,
                             factor_memory_df: pd.DataFrame,
                             market_states_df: pd.DataFrame,
                             forward_returns: pd.Series,
                             dates: List) -> Optional[Dict]:
        """为训练窗口准备数据"""
        # 过滤日期
        dates = pd.to_datetime(dates)
        factor_memory_window = factor_memory_df.loc[
            factor_memory_df.index.get_level_values("date").isin(dates)
        ]
        market_state_window = market_states_df.loc[
            market_states_df.index.isin(dates)
        ]

        if len(factor_memory_window) == 0 or len(market_state_window) == 0:
            return None

        # 因子值 (取截面均值作为代理)
        factor_values = []
        for d in dates:
            if d in factors_df.index.get_level_values("date"):
                cross = factors_df.xs(d, level="date")
                factor_values.append(cross.mean().values)

        if not factor_values:
            return None

        factor_values = np.array(factor_values)

        # 因子记忆 (平均各日期)
        memory_data = factor_memory_window.groupby("factor").mean()
        n_factors = len(self.factor_names)
        memory_dim = memory_data.shape[1]
        factor_memory = np.zeros((n_factors, memory_dim))

        for i, f in enumerate(self.factor_names):
            if f in memory_data.index:
                factor_memory[i] = memory_data.loc[f].values

        # 市场状态 (平均)
        market_state = market_state_window.mean(axis=0).values

        # 收益 (截面均值)
        returns = np.zeros(n_factors)
        for i, f in enumerate(self.factor_names):
            # 用因子对应的前向收益近似
            returns[i] = forward_returns.loc[
                forward_returns.index.get_level_values("date").isin(dates)
            ].mean()

        return {
            "factor_values": factor_values,
            "factor_memory": factor_memory,
            "market_state": market_state,
            "returns": returns,
        }

    # ============================================================
    # 静态方法
    # ============================================================

    @staticmethod
    def _compute_rank_ic(scores: torch.Tensor,
                         returns: torch.Tensor) -> float:
        """计算Rank IC"""
        from scipy import stats

        s = scores.numpy()
        r = returns.numpy()
        valid = ~(np.isnan(s) | np.isnan(r))

        if valid.sum() < 10:
            return 0.0

        ic, _ = stats.spearmanr(s[valid], r[valid])
        return float(ic) if not np.isnan(ic) else 0.0
