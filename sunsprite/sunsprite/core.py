"""太阳精灵：角直径盘面投影 + 晕半径衰减 + 遮挡淡出（仅 Python 标准库）。

坐标与模型约定
--------------
* ``diameter`` 是太阳盘面的**角直径**，单位弧度，必须为有限正数；
  盘面角半径 ``r_d = diameter / 2``。
* ``halo`` 是光晕的特征角半径（衰减尺度），单位弧度，必须为有限正数。
* :meth:`SunSprite.brightness` 的第一个参数 ``cos_angle`` 是视线方向与
  太阳中心方向夹角 θ 的余弦（图形渲染中即两个单位方向的点积），
  θ = acos(cos_angle)。
* :meth:`SunSprite.disc_edge` 返回盘面边界在同一余弦坐标下的解析投影值
  ``cos(diameter / 2)``，与 brightness 内部的盘面判定阈值完全一致；
  它与解析式 ``math.cos(diameter / 2)`` 的差别只有一次 libm 舍入，
  远小于题面要求的 1e-9。

径向亮度（未遮挡）是分段函数：

    θ <= diameter / 2  -> 1.0                # 按角直径投影出的硬边盘面
    θ >  diameter / 2  -> halo_profile(θ)     # 按晕半径做高斯衰减

光晕核 ``halo_profile(r) = exp(-(r / halo)^2)`` 对 r >= 0 严格单调递减、
取值 (0, 1]，并且在二维角平面上能量有限：

    ∫_0^∞ 2π r · exp(-(r/halo)^2) dr = π · halo²。

遮挡比 ``occlusion ∈ [0, 1]`` 对整个精灵亮度做线性淡出：

    brightness = radial · (1 - occlusion)

因此遮挡比提高时亮度单调不增，``occlusion == 1`` 时精确返回 ``0.0``。
"""

import math
from numbers import Real

__all__ = [
    "SunSprite",
    "SunSpriteError",
    "InvalidDiameterError",
    "InvalidHaloError",
    "InvalidOcclusionError",
    "InvalidAngleError",
]


class SunSpriteError(ValueError):
    """sunsprite 参数错误的基类。

    继承 :class:`ValueError`，所以只捕获 ``ValueError`` 的旧调用方
    （包括题面自带的 15 条验收用例）依然能正确捕获。
    """


class InvalidDiameterError(SunSpriteError):
    """非法角直径：``diameter`` 必须是有限的正实数。"""


class InvalidHaloError(SunSpriteError):
    """非法晕半径尺度：``halo`` 必须是有限的正实数。"""


class InvalidOcclusionError(SunSpriteError):
    """非法遮挡比：``occlusion`` 必须是区间 ``[0, 1]`` 内的有限实数。"""


class InvalidAngleError(SunSpriteError):
    """非法余弦角坐标：``cos_angle`` 必须是区间 ``[-1, 1]`` 内的有限实数。"""


def _finite_float(value, name, error_type):
    """把入参严格转换成有限 ``float``。

    非实数类型、无法转换、NaN、±Inf 都抛 ``error_type``（它是
    :class:`ValueError` 的子类），错误信息带上参数名与实际值，便于
    区分是哪一类非法输入。
    """
    # bool 是 int 的子类，而 int 属于 numbers.Real，所以 True/False
    # 会按 1.0/0.0 正常接受；字符串、None、列表等非实数在这里被拒绝。
    if not isinstance(value, Real):
        raise error_type(
            f"{name} 必须是实数，收到 {type(value).__name__}: {value!r}"
        )
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise error_type(f"{name} 无法转换为浮点数: {value!r}") from exc
    if not math.isfinite(result):
        raise error_type(f"{name} 必须是有限数，收到 {value!r}")
    return result


class SunSprite:
    """角直径太阳盘面 + 高斯光晕 + 遮挡淡出的太阳精灵。

    实例不可变：所有几何量在构造时预算，求值过程不修改实例状态，
    因此同输入永远得到同输出，也可以在热循环里安全复用。
    """

    def __init__(self, diameter, halo):
        self._diameter = _finite_float(
            diameter, "diameter（角直径，弧度）", InvalidDiameterError
        )
        if self._diameter <= 0.0:
            raise InvalidDiameterError(
                f"diameter（角直径）必须为正数，收到 {diameter!r}"
            )

        self._halo = _finite_float(
            halo, "halo（晕半径，弧度）", InvalidHaloError
        )
        if self._halo <= 0.0:
            raise InvalidHaloError(
                f"halo（晕半径）必须为正数，收到 {halo!r}"
            )

        # 盘面角半径与余弦边界（角直径的解析投影），构造时一次性算好。
        self._disc_radius = self._diameter * 0.5
        self._disc_edge_cos = math.cos(self._disc_radius)
        # 预计算倒数，热路径里用乘法代替除法。
        self._inv_halo = 1.0 / self._halo

    # ------------------------------------------------------------------
    # 只读几何量
    # ------------------------------------------------------------------
    @property
    def diameter(self) -> float:
        """角直径（弧度）。"""
        return self._diameter

    @property
    def halo(self) -> float:
        """光晕特征角半径 / 衰减尺度（弧度）。"""
        return self._halo

    def disc_radius(self) -> float:
        """盘面角半径（弧度），等于 ``diameter / 2``。"""
        return self._disc_radius

    def disc_edge(self) -> float:
        """盘面边界在余弦坐标下的解析值：``cos(diameter / 2)``。

        :meth:`brightness` 用 ``cos_angle >= disc_edge()`` 判定视线是否
        落在盘面内，所以这里返回的就是投影边界本身，而不是角度。
        """
        return self._disc_edge_cos

    def halo_profile(self, radius) -> float:
        """光晕径向衰减核 ``h(r) = exp(-(r / halo) ** 2)``。

        参数 ``radius`` 是到太阳中心的角距离（弧度）。返回值始终是
        ``float``，对 ``r >= 0`` 单调不增（严格递减），且二维能量有限
        （解析积分等于 ``π · halo²``）。
        """
        r = _finite_float(radius, "radius（角距离，弧度）", InvalidAngleError)
        x = r * self._inv_halo
        return math.exp(-(x * x))

    # ------------------------------------------------------------------
    # 亮度求值
    # ------------------------------------------------------------------
    def brightness(self, cos_angle, occlusion) -> float:
        """返回太阳精灵在给定视线方向与遮挡比下的亮度。

        参数
        ----
        cos_angle:
            视线与太阳中心方向夹角的余弦，合法范围 ``[-1, 1]``，必须有限。
        occlusion:
            遮挡比例，``0.0`` 表示无遮挡、``1.0`` 表示完全遮挡，
            合法范围 ``[0, 1]``，必须有限。

        返回
        ----
        float，取值 ``[0.0, 1.0]``：盘面中心无遮挡时为 ``1.0``，
        完全遮挡时精确为 ``0.0``。
        """
        c = _finite_float(cos_angle, "cos_angle", InvalidAngleError)
        if c < -1.0 or c > 1.0:
            raise InvalidAngleError(
                f"cos_angle 必须在 [-1, 1] 内，收到 {cos_angle!r}"
            )

        o = _finite_float(occlusion, "occlusion（遮挡比）", InvalidOcclusionError)
        if o < 0.0 or o > 1.0:
            raise InvalidOcclusionError(
                f"occlusion（遮挡比）必须在 [0, 1] 内，收到 {occlusion!r}"
            )

        # 完全遮挡：直接返回精确的 0.0，避免 (1-o) 的舍入，也保证
        # 题面要求的 `brightness(..., 1.0) == 0.0` 严格成立。
        if o == 1.0:
            return 0.0

        # 按角直径投影盘面：在余弦坐标里直接和解析边界比较，
        # 只有落在盘面外时才需要 acos 还原角距离去查光晕核。
        if c >= self._disc_edge_cos:
            radial = 1.0
        else:
            theta = math.acos(c)
            radial = self.halo_profile(theta)

        # 遮挡淡出：线性缩放整个径向亮度（盘面 + 光晕）。
        return radial * (1.0 - o)
