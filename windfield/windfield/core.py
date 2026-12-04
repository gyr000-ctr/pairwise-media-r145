"""windfield 核心 API（初始未实现，仅标准库）。"""


class WindField:
    def __init__(self, octaves, tol):
        """构造"""
        raise NotImplementedError

    def sample(self, p, t):
        """采样"""
        raise NotImplementedError

    def divergence(self, p, t):
        """散度"""
        raise NotImplementedError
