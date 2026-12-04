"""cloudplane 核心 API（初始未实现，仅标准库）。"""


class CloudPlane:
    def __init__(self, heights, steps):
        """构造"""
        raise NotImplementedError

    def hits(self, ray):
        """交点"""
        raise NotImplementedError

    def transmittance(self, ray):
        """透射率"""
        raise NotImplementedError
