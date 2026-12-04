"""skylut 核心 API（初始未实现，仅标准库）。"""


class SkyLut:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def sample(self, elev, azim):
        """查表"""
        raise NotImplementedError

    def bake(self):
        """烘焙"""
        raise NotImplementedError
