"""sunsprite 核心 API（初始未实现，仅标准库）。"""


class SunSprite:
    def __init__(self, diameter, halo):
        """构造"""
        raise NotImplementedError

    def brightness(self, cos_angle, occlusion):
        """亮度"""
        raise NotImplementedError

    def disc_edge(self):
        """盘面边界"""
        raise NotImplementedError
