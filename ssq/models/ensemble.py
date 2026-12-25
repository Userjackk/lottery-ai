import numpy as np
from ..config import RED_MAX, BLUE_MAX, RED_COUNT


class EnsembleModel:
    """多模型加权融合 + 唯一单注选号（AICP 2.0 规则）"""

    def __init__(self, weights: dict[str, float] = None,
                 blue_weights: dict[str, float] = None):
        self.weights = weights or {"baseline": 0.25, "xgboost": 0.45, "lstm": 0.3}
        self.blue_weights = blue_weights or {"baseline": 0.5, "xgboost": 0.0, "lstm": 0.5}

    def combine(
        self,
        predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """融合多个模型的预测概率（逐模型归一化后加权求和）"""
        red_combined = np.zeros(RED_MAX)
        blue_combined = np.zeros(BLUE_MAX)
        red_total_weight = 0
        blue_total_weight = 0

        for name, (red_p, blue_p) in predictions.items():
            red_norm = red_p / (red_p.sum() + 1e-10)
            blue_norm = blue_p / (blue_p.sum() + 1e-10)
            w_red = self.weights.get(name, 0)
            if w_red > 0:
                red_combined += w_red * red_norm
                red_total_weight += w_red
            w_blue = self.blue_weights.get(name, 0)
            if w_blue > 0:
                blue_combined += w_blue * blue_norm
                blue_total_weight += w_blue

        if red_total_weight > 0:
            red_combined /= red_total_weight
        if blue_total_weight > 0:
            blue_combined /= blue_total_weight

        return red_combined, blue_combined

    def generate_recommendations(
        self,
        red_probs: np.ndarray,
        blue_probs: np.ndarray,
        n_sets: int = 1,
        draws: list[dict] = None,
    ) -> list[dict]:
        """唯一单注选号：红球取最终排序分数最高的 6 个（升序），蓝球取最高的 1 个。

        - 固定只返回一注；不再生成备选/多注组合（n_sets/draws 仅为兼容旧调用保留，被忽略）
        - 不做约束过滤或历史拟合挑号；并列时按号码升序保证确定性
        """
        red_probs = np.asarray(red_probs, dtype=float)
        blue_probs = np.asarray(blue_probs, dtype=float)
        if red_probs.shape[0] < RED_MAX or blue_probs.shape[0] < BLUE_MAX:
            raise ValueError("概率向量长度非法")
        sorted_red = sorted(range(RED_MAX), key=lambda i: (-red_probs[i], i))
        sorted_blue = sorted(range(BLUE_MAX), key=lambda i: (-blue_probs[i], i))
        red = sorted(int(r + 1) for r in sorted_red[:RED_COUNT])
        blue = int(sorted_blue[0] + 1)
        conf = float(red_probs[sorted_red[:RED_COUNT]].mean() * 100 * RED_COUNT)
        return [{
            "red": red,
            "blue": blue,
            "confidence": min(conf, 95),
            "style": "唯一单注",
        }]
