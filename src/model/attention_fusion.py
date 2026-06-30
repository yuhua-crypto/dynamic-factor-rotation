"""
注意力因子融合网络 (Attention Factor Fusion Network)
=====================================================
核心创新架构 — 市场状态驱动 + 注意力机制的因子动态赋权

架构总览:
---------

  ┌─────────────────────────────────────────────────────────┐
  │                    ATTENTION FUSION                      │
  │                                                          │
  │  输入1: Factor Memory [N_factors × T × D_memory]        │
  │         ↓                                                │
  │      [LSTM Encoder]  — 捕捉因子表现的时序规律           │
  │         ↓                                                │
  │      Factor Context [N_factors × D_context]              │
  │                                                          │
  │  输入2: Market State [1 × D_state]                       │
  │         ↓                                                │
  │      [MLP Projection]  — 市场状态嵌入                   │
  │         ↓                                                │
  │      State Embedding [1 × D_embed]                       │
  │                                                          │
  │  融合: Cross-Attention                                    │
  │      Q = State Embedding                                 │
  │      K, V = Factor Context                               │
  │         ↓                                                │
  │      Attention Weights [N_factors]  — 动态因子权重      │
  │         ↓                                                │
  │      [Residual Connection]  — 加入长期均值               │
  │         ↓                                                │
  │      Final Weights [N_factors]  — 最终因子权重           │
  └─────────────────────────────────────────────────────────┘

设计原理:
1. LSTM编码因子记忆 → 捕捉"这个因子最近表现如何？趋势如何？"
2. MLP编码市场状态 → 捕捉"当前市场适合什么类型的因子？"
3. Cross-Attention → 让市场状态"查询"哪些因子在当前环境下应该有效
4. 残差连接 → 保留因子的长期平均权重，避免模型过于极端
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Tuple


class FactorLSTMEncoder(nn.Module):
    """
    因子记忆时序编码器
    将每个因子的记忆时间序列编码为一个固定维度的上下文向量
    输入: [batch, n_factors, seq_len, memory_dim]
    输出: [batch, n_factors, d_context]
    """

    def __init__(self, memory_dim: int, hidden_dim: int = 32,
                 n_layers: int = 2, dropout: float = 0.1,
                 d_context: int = 64):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=memory_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=True,
        )

        # 双向LSTM → 合并后投影到context维度
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, d_context),
            nn.LayerNorm(d_context),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_context, d_context),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch * n_factors, seq_len, memory_dim]
        返回: [batch * n_factors, d_context]
        """
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 取最后一个时间步的双向输出拼接
        # h_n: [n_layers * 2, batch*n_factors, hidden_dim]
        last_forward = h_n[-2, :, :]  # 前向最后层
        last_backward = h_n[-1, :, :]  # 后向最后层
        combined = torch.cat([last_forward, last_backward], dim=-1)

        # 投影到context维度
        context = self.projection(combined)
        return context


class MarketStateEncoder(nn.Module):
    """
    市场状态编码器
    将多维市场状态特征映射到低维嵌入空间
    输入: [batch, d_state]
    输出: [batch, d_embed]
    """

    def __init__(self, d_state: int, d_embed: int = 32,
                 hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_state, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, d_embed),
            nn.LayerNorm(d_embed),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, d_state]
        返回: [batch, d_embed]
        """
        return self.net(x)


class MultiHeadFactorAttention(nn.Module):
    """
    多头因子注意力机制
    Query: 市场状态嵌入
    Key/Value: 因子上下文

    多个注意力头可以捕捉不同类型的因子-市场状态关系:
    - 一个头可能关注"趋势市该用动量因子"
    - 另一个头可能关注"高波市该用低波因子"
    - 等等
    """

    def __init__(self, d_context: int = 64, d_embed: int = 32,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()

        assert d_embed % n_heads == 0, "d_embed must be divisible by n_heads"
        assert d_context % n_heads == 0, "d_context must be divisible by n_heads"

        self.n_heads = n_heads
        self.d_k = d_embed // n_heads
        self.d_v = d_context // n_heads
        self.scale = np.sqrt(self.d_k)

        # Query投影 (从state embedding)
        self.W_q = nn.Linear(d_embed, d_embed, bias=False)

        # Key/Value投影 (从factor context)
        self.W_k = nn.Linear(d_context, d_embed, bias=False)
        self.W_v = nn.Linear(d_context, d_context, bias=False)

        # 输出投影
        self.W_o = nn.Linear(d_context, d_context)

        self.dropout = nn.Dropout(dropout)

    def forward(self, state_embed: torch.Tensor,
                factor_context: torch.Tensor) -> torch.Tensor:
        """
        state_embed: [batch, 1, d_embed]  — Query
        factor_context: [batch, n_factors, d_context]  — Key/Value

        返回: attention_weights [batch, n_factors]
        """
        batch_size = state_embed.shape[0]
        n_factors = factor_context.shape[1]

        # 投影
        Q = self.W_q(state_embed)  # [batch, 1, d_embed]
        K = self.W_k(factor_context)  # [batch, n_factors, d_embed]
        V = self.W_v(factor_context)  # [batch, n_factors, d_context]

        # 多头切分
        Q = Q.view(batch_size, 1, self.n_heads, self.d_k).transpose(1, 2)
        # [batch, n_heads, 1, d_k]

        K = K.view(batch_size, n_factors, self.n_heads, self.d_k).transpose(1, 2)
        # [batch, n_heads, n_factors, d_k]

        V = V.view(batch_size, n_factors, self.n_heads, self.d_v).transpose(1, 2)
        # [batch, n_heads, n_factors, d_v]

        # Attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        # [batch, n_heads, 1, n_factors]

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        attn_output = torch.matmul(attn_weights, V)
        # [batch, n_heads, 1, d_v]

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, 1, -1
        )
        # [batch, 1, d_context]

        # 输出投影
        output = self.W_o(attn_output)
        # [batch, 1, d_context]

        # 平均多头注意力权重作为因子权重
        factor_weights = attn_weights.mean(dim=1).squeeze(1)
        # [batch, n_factors]

        return factor_weights


class AttentionFusionNetwork(nn.Module):
    """
    完整的注意力因子融合网络
    三个组件:
    1. FactorLSTMEncoder — 因子记忆 → 因子上下文
    2. MarketStateEncoder — 市场状态 → 状态嵌入
    3. MultiHeadFactorAttention — 注意力融合 → 因子权重
    """

    def __init__(self, n_factors: int, memory_dim: int = 8,
                 d_state: int = 11, d_context: int = 64,
                 d_embed: int = 32, n_heads: int = 4,
                 lstm_hidden: int = 32, lstm_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()

        self.n_factors = n_factors
        self.d_context = d_context
        self.d_embed = d_embed

        # 长期平均权重 (可学习的基线)
        self.long_term_weights = nn.Parameter(
            torch.ones(n_factors) / n_factors
        )

        # 三个子模块
        self.factor_encoder = FactorLSTMEncoder(
            memory_dim=memory_dim,
            hidden_dim=lstm_hidden,
            n_layers=lstm_layers,
            dropout=dropout,
            d_context=d_context,
        )

        self.state_encoder = MarketStateEncoder(
            d_state=d_state,
            d_embed=d_embed,
            dropout=dropout,
        )

        self.attention = MultiHeadFactorAttention(
            d_context=d_context,
            d_embed=d_embed,
            n_heads=n_heads,
            dropout=dropout,
        )

        # 残差连接的门控 (控制短期调整 vs 长期均值的权重)
        self.gate = nn.Sequential(
            nn.Linear(d_embed + d_context, 1),
            nn.Sigmoid()
        )

    def forward(self, factor_memory: torch.Tensor,
                market_state: torch.Tensor,
                seq_len: int = 12) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        参数:
            factor_memory: [batch, n_factors, total_seq, memory_dim]
                或 [batch, n_factors, memory_dim] (单期)
            market_state: [batch, d_state]
            seq_len: 时序长度 (如果factor_memory含多期)

        返回:
            factor_weights: [batch, n_factors]  — 动态因子权重
            attention_raw: [batch, n_factors]  — 注意力原始权重(用于分析)
        """
        batch_size = market_state.shape[0]
        n_factors = factor_memory.shape[1]

        # 1. 编码因子记忆
        if factor_memory.dim() == 4:
            # [batch, n_factors, seq, memory_dim]
            fm_flat = factor_memory.reshape(batch_size * n_factors,
                                             factor_memory.shape[2],
                                             factor_memory.shape[3])
        elif factor_memory.dim() == 3:
            # [batch, n_factors, memory_dim] — 添加虚拟时间维
            fm_flat = factor_memory.unsqueeze(2)
            fm_flat = fm_flat.reshape(batch_size * n_factors, 1,
                                      factor_memory.shape[2])
        elif factor_memory.dim() == 2:
            # [n_factors, memory_dim] — 添加batch和时间维
            factor_memory = factor_memory.unsqueeze(0).unsqueeze(2)
            # [1, n_factors, 1, memory_dim]
            batch_size = 1
            n_factors = factor_memory.shape[1]
            fm_flat = factor_memory.reshape(batch_size * n_factors, 1,
                                            factor_memory.shape[3])
        else:
            raise ValueError(f"factor_memory维度错误: {factor_memory.shape}")

        factor_context = self.factor_encoder(fm_flat)
        # [batch * n_factors, d_context]

        factor_context = factor_context.view(batch_size, n_factors, self.d_context)
        # [batch, n_factors, d_context]

        # 2. 编码市场状态
        state_embed = self.state_encoder(market_state)
        # [batch, d_embed]
        state_embed = state_embed.unsqueeze(1)  # [batch, 1, d_embed]

        # 3. 注意力融合
        attention_weights = self.attention(state_embed, factor_context)
        # [batch, n_factors]

        # 4. 残差门控 — 决定多少来自注意力，多少来自长期均值
        # 门控输入: state_embed + 因子上下文的均值
        global_context = factor_context.mean(dim=1)  # [batch, d_context]
        gate_input = torch.cat([
            state_embed.squeeze(1),
            global_context
        ], dim=-1)
        gate_value = self.gate(gate_input)  # [batch, 1]

        # 最终权重 = gate * attention_weights + (1-gate) * long_term_weights
        long_term = F.softmax(self.long_term_weights, dim=0).unsqueeze(0)
        # [1, n_factors]

        final_weights = (
            gate_value * attention_weights +
            (1 - gate_value) * long_term
        )

        # Softmax确保权重和为1
        final_weights = F.softmax(final_weights, dim=-1)

        return final_weights, attention_weights

    def get_long_term_weights(self) -> np.ndarray:
        """获取学习的长期均值权重 (用于分析)"""
        with torch.no_grad():
            return F.softmax(self.long_term_weights, dim=0).cpu().numpy()


class FactorWeightPredictor:
    """
    因子权重预测器
    封装模型推理，提供友好的Python接口
    """

    def __init__(self, model: AttentionFusionNetwork,
                 factor_names: list, device: str = "cpu"):
        self.model = model
        self.factor_names = factor_names
        self.device = device
        self.model.to(device)
        self.model.eval()

    def predict(self, factor_memory: np.ndarray,
                market_state: np.ndarray) -> np.ndarray:
        """
        预测因子权重

        参数:
            factor_memory: [n_factors, memory_dim] 或 [n_factors, seq_len, memory_dim]
            market_state: [d_state]

        返回:
            weights: [n_factors] (和为1)
        """
        self.model.eval()

        with torch.no_grad():
            # 转为tensor
            if factor_memory.ndim == 2:
                fm = torch.FloatTensor(factor_memory).unsqueeze(0).unsqueeze(2)
                # [1, n_factors, 1, memory_dim]
            else:
                fm = torch.FloatTensor(factor_memory).unsqueeze(0)
                # [1, n_factors, seq_len, memory_dim]

            ms = torch.FloatTensor(market_state).unsqueeze(0)
            # [1, d_state]

            fm = fm.to(self.device)
            ms = ms.to(self.device)

            weights, attention = self.model(fm, ms)

        return weights.squeeze(0).cpu().numpy()

    def predict_with_attention(self, factor_memory: np.ndarray,
                               market_state: np.ndarray) -> Dict[str, np.ndarray]:
        """预测并返回注意力权重用于分析"""
        self.model.eval()

        with torch.no_grad():
            if factor_memory.ndim == 2:
                fm = torch.FloatTensor(factor_memory).unsqueeze(0).unsqueeze(2)
            else:
                fm = torch.FloatTensor(factor_memory).unsqueeze(0)

            ms = torch.FloatTensor(market_state).unsqueeze(0)
            fm = fm.to(self.device)
            ms = ms.to(self.device)

            weights, attention = self.model(fm, ms)

        return {
            "final_weights": weights.squeeze(0).cpu().numpy(),
            "attention_weights": attention.squeeze(0).cpu().numpy(),
            "long_term_weights": self.model.get_long_term_weights(),
        }

    def reset_long_term_weights(self, weights: np.ndarray):
        """设置长期均值权重（用于基线实验）"""
        with torch.no_grad():
            self.model.long_term_weights.copy_(
                torch.FloatTensor(np.log(weights + 1e-8))
            )
