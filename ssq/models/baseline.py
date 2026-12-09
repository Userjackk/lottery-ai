import numpy as np
from ..config import RED_MAX, BLUE_MAX, RED_COUNT


class BaselineModel:
    """频率加权随机基线模型"""

    def __init__(self):
        self.red_weights = None
        self.blue_weights = None

    def fit(self, draws: list[dict]):
        """基于最近数据计算权重"""
        if not draws:
            return
        window = min(50, len(draws))
        recent = draws[-window:]

        red_count = np.zeros(RED_MAX)

        for d in recent:
            for key in [f"red{k}" for k in range(1, 7)]:
                red_count[d[key] - 1] += 1

        # 遗漏因子：遗漏越久权重越高
        red_omit = np.zeros(RED_MAX)
        blue_omit = np.zeros(BLUE_MAX)
        for i in range(len(draws) - 1, -1, -1):
            d = draws[i]
            for key in [f"red{k}" for k in range(1, 7)]:
                idx = d[key] - 1
                if red_omit[idx] == 0:
                    red_omit[idx] = len(draws) - 1 - i
            if blue_omit[d["blue"] - 1] == 0:
                blue_omit[d["blue"] - 1] = len(draws) - 1 - i

        # 权重 = 频率 * (1 + 遗漏因子)
        # 注：提高遗漏因子，让长期未出的号码获得更多权重
        omit_factor = 0.05
        self.red_weights = red_count * (1 + red_omit * omit_factor)

        # 蓝球单独用更短的窗口和封顶的遗漏因子：
        # 原实现遗漏线性无上限，导致长期未出的号（如 4）连续几十期霸榜。
        # 300 期回测：窗口 20 + 遗漏封顶 15 时 top1 命中 6.3%（理论 6.25%），
        # 16 个号码轮换均匀，不再固定押少数几个号。
        bwindow = min(20, len(draws))
        blue_count_recent = np.zeros(BLUE_MAX)
        for d in draws[-bwindow:]:
            blue_count_recent[d["blue"] - 1] += 1
        blue_omit_capped = np.minimum(blue_omit, 15)
        self.blue_weights = (blue_count_recent + 1.0) * (1 + blue_omit_capped * omit_factor)

        # 归一化
        self.red_weights = self.red_weights / self.red_weights.sum()
        self.blue_weights = self.blue_weights / self.blue_weights.sum()

    def predict_proba(self) -> tuple[np.ndarray, np.ndarray]:
        """返回红球33维概率向量和蓝球16维概率向量"""
        return self.red_weights.copy(), self.blue_weights.copy()
