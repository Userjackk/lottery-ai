import numpy as np
from ..config import RED_MAX, BLUE_MAX, RED_COUNT, FUSION_CONFIG_VERSION, MODEL_VERSION, FEATURE_VERSION


class BaselineModel:
    """平滑频率基线模型：红蓝同口径，边际入选概率总和分别为 6 与 1"""

    def __init__(self, window: int = 50, alpha: float = 5.0):
        self.window = window
        self.alpha = alpha
        self.red_weights = None
        self.blue_weights = None
        self.red_marginal = None
        self.blue_marginal = None

    def fit(self, draws: list[dict]):
        if not draws:
            return
        recent = draws[-min(self.window, len(draws)):]
        n = len(recent)
        red_count = np.zeros(RED_MAX)
        blue_count = np.zeros(BLUE_MAX)
        for d in recent:
            for key in [f"red{k}" for k in range(1, 7)]:
                red_count[d[key] - 1] += 1
            blue_count[d["blue"] - 1] += 1

        # 参数化平滑边际概率：未见号码不为 0；红球总和恒为 6，蓝球总和恒为 1
        red_marginal = (red_count + self.alpha * (RED_COUNT / RED_MAX)) / (n + self.alpha)
        blue_marginal = (blue_count + self.alpha * (1 / BLUE_MAX)) / (n + self.alpha)
        self.red_marginal = red_marginal
        self.blue_marginal = blue_marginal
        # 排序分数（归一化）：融合/推荐只消费排序，不解释为概率
        self.red_weights = red_marginal / red_marginal.sum()
        self.blue_weights = blue_marginal / blue_marginal.sum()

    def predict_proba(self) -> tuple[np.ndarray, np.ndarray]:
        """返回归一化排序分数（接口沿用，红球与蓝球各和为 1）"""
        return self.red_weights.copy(), self.blue_weights.copy()

    def predict_marginal(self) -> tuple[np.ndarray, np.ndarray]:
        """返回边际概率（每个号码出现的概率估计）"""
        return self.red_marginal.copy(), self.blue_marginal.copy()

    def meta(self) -> dict:
        return {
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "fusion_config_version": FUSION_CONFIG_VERSION,
            "baseline_name": "smoothed_frequency",
            "window": self.window,
            "alpha": self.alpha,
        }
