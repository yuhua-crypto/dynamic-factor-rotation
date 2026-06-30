"""
HMM市场状态识别
================
使用隐马尔可夫模型 (Hidden Markov Model) 识别市场所处的隐状态。

设计理念:
- 市场状态是不可直接观测的"隐变量"
- 通过可观测的市场特征(价格、波动率、成交量等)推断隐状态
- 不同的隐状态对应不同的市场环境(牛市、熊市、震荡等)

HMM的优势:
- 自然适合时序状态识别
- 状态转移概率可解释
- 无需标注数据(无监督学习)

使用:
- hmmlearn的GaussianHMM
- 3-5个隐状态
- 状态标签后验解释
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
import yaml
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

try:
    from hmmlearn import hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("hmmlearn 未安装，将使用K-Means聚类作为替代")


class RegimeDetector:
    """
    市场状态识别器
    - HMM模型训练
    - 状态序列解码
    - 状态特征分析
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.n_states = self.config.get("regime", {}).get("n_states", 4)
        self.state_labels = self.config.get("regime", {}).get("state_labels", {})
        self.model = None
        self._state_stats: Optional[pd.DataFrame] = None

    # ============================================================
    # 主接口
    # ============================================================

    def fit_predict(self, features: pd.DataFrame,
                    cov_type: str = "full") -> pd.Series:
        """
        训练HMM并预测状态序列
        参数:
            features: 市场状态特征矩阵 (index=date, columns=features)
            cov_type: 协方差矩阵类型 ("full"|"diag"|"spherical"|"tied")
        返回:
            状态序列 (index=date, values=state_id 0..n_states-1)
        """
        X = features.values
        dates = features.index

        # 处理缺失值
        if np.isnan(X).any():
            # 前向填充缺失值
            X = pd.DataFrame(X).fillna(method="ffill").fillna(0).values

        if HMM_AVAILABLE:
            states = self._fit_hmm(X, cov_type)
        else:
            print("使用K-Means作为HMM替代方案")
            states = self._fit_kmeans(X)

        # 后处理: 确保状态标签一致
        states = self._refine_states(states, features)

        result = pd.Series(states, index=dates, name="regime")
        print(f"HMM识别完成: {self.n_states} 个状态")

        # 分析每个状态的特征
        self._analyze_states(features, result)

        return result

    def _fit_hmm(self, X: np.ndarray, cov_type: str) -> np.ndarray:
        """训练GaussianHMM"""
        n_components = self.n_states
        n_features = X.shape[1]

        # 尝试多种初始化
        best_score = -np.inf
        best_model = None

        for seed in range(5):
            try:
                model = hmm.GaussianHMM(
                    n_components=n_components,
                    covariance_type=cov_type,
                    n_iter=500,
                    random_state=seed,
                    tol=1e-4,
                    verbose=False,
                )
                model.fit(X)
                score = model.score(X)
                if score > best_score:
                    best_score = score
                    best_model = model
            except Exception as e:
                continue

        if best_model is None:
            print("HMM训练失败，使用K-Means替代")
            return self._fit_kmeans(X)

        self.model = best_model

        # 解码状态序列
        states = best_model.predict(X)

        # 打印模型信息
        print(f"HMM训练成功: log-likelihood={best_score:.1f}")
        print(f"  转移矩阵:\n{best_model.transmat_}")

        return states

    def _fit_kmeans(self, X: np.ndarray) -> np.ndarray:
        """K-Means聚类作为HMM的备选方案"""
        from sklearn.cluster import KMeans

        kmeans = KMeans(
            n_clusters=self.n_states,
            random_state=42,
            n_init=10,
        )
        states = kmeans.fit_predict(X)

        # 构建简易转移矩阵
        transmat = np.zeros((self.n_states, self.n_states))
        for i in range(len(states) - 1):
            transmat[states[i], states[i + 1]] += 1
        transmat = transmat / transmat.sum(axis=1, keepdims=True)
        print(f"  K-Means转移矩阵:\n{np.round(transmat, 3)}")

        return states

    def _refine_states(self, states: np.ndarray,
                       features: pd.DataFrame) -> np.ndarray:
        """
        后处理优化状态标签:
        - 确保状态ID按"风险"排序 (从低波到高波)
        - 合并过短的伪状态段 (最小持续10天)
        """
        refined = states.copy()

        # 按波动率排序状态标签
        if "vol_20d" in features.columns:
            vol_by_state = {}
            for s in range(self.n_states):
                mask = refined == s
                if mask.sum() > 0:
                    vol_by_state[s] = features["vol_20d"].values[mask].mean()

            # 按波动率从小到大重新编号
            sorted_states = sorted(vol_by_state.items(), key=lambda x: x[1])
            state_map = {old: new for new, (old, _) in enumerate(sorted_states)}
            refined = np.array([state_map[s] for s in refined])

        # 合并过短的段 (最小持续10个交易日)
        min_duration = 10
        i = 0
        while i < len(refined):
            current_state = refined[i]
            j = i + 1
            while j < len(refined) and refined[j] == current_state:
                j += 1

            duration = j - i
            if duration < min_duration and i > 0:
                # 合并到前一个状态
                refined[i:j] = refined[i - 1]

            i = j

        return refined

    # ============================================================
    # 状态特征分析
    # ============================================================

    def _analyze_states(self, features: pd.DataFrame,
                        states: pd.Series):
        """分析每个市场状态的特征"""
        results = []

        for s in range(self.n_states):
            mask = states == s
            if mask.sum() == 0:
                continue

            state_features = features.loc[mask]

            row = {
                "state": s,
                "n_days": mask.sum(),
                "pct_of_total": mask.mean(),
            }

            for col in features.columns:
                row[f"{col}_mean"] = state_features[col].mean()
                row[f"{col}_std"] = state_features[col].std()

            results.append(row)

        self._state_stats = pd.DataFrame(results).set_index("state")
        self._print_state_summary()

    def _print_state_summary(self):
        """打印状态摘要"""
        if self._state_stats is None:
            return

        print("\n" + "=" * 60)
        print("市场状态特征分析")
        print("=" * 60)

        for state, row in self._state_stats.iterrows():
            label = self.state_labels.get(str(state), f"状态{state}")
            print(f"\n  [{state}] {label} "
                  f"(占比 {row['pct_of_total']:.1%}, {row['n_days']}天)")
            print(f"    波动率: {row.get('vol_20d_mean', 0):.3f}, "
                  f"趋势: {row.get('trend_ma20_dev_mean', 0):.3f}")
            print(f"    涨跌比: {row.get('up_ratio_mean', 0):.3f}, "
                  f"量比: {row.get('volume_ratio_mean', 0):.3f}")

    # ============================================================
    # 查询接口
    # ============================================================

    def get_state(self, date) -> Optional[int]:
        """查询某日的市场状态 (需要先调用fit_predict)"""
        # 最近的已知状态
        return None  # 由外部调用者维护

    def get_state_stats(self) -> Optional[pd.DataFrame]:
        return self._state_stats

    def get_transition_matrix(self) -> Optional[np.ndarray]:
        """获取状态转移矩阵"""
        if self.model is not None and HMM_AVAILABLE:
            return self.model.transmat_
        return None

    def predict_next_state_prob(self, features: pd.DataFrame) -> np.ndarray:
        """预测下一个状态的概率分布"""
        if self.model is None:
            return np.ones(self.n_states) / self.n_states

        X = features.values[-1:].reshape(1, -1)
        if np.isnan(X).any():
            X = np.nan_to_num(X, nan=0.0)

        try:
            return self.model.predict_proba(X)[0]
        except Exception:
            return np.ones(self.n_states) / self.n_states
