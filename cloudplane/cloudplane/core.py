"""cloudplane 核心实现（仅依赖 Python 标准库）。

模型（多层云平面 + 密度积分 + 光照步进）
--------------------------------------
``CloudPlane(heights, steps)`` 表示一叠互相平行、法线为 +Y 的云层平面。
每层平面位于高度 ``h_i``，并贡献单位密度，因此整个云层区域内单位长度上的
总密度等于**层数** ``n = len(heights)``；云层区域是最低层与最高层之间的高度
区间 ``[hmin, hmax]``，区间之外密度为 0。

* **求交**：视线 ``ray = (origin, direction)`` 与第 ``i`` 层平面的交点参数为
  ``t = (h_i - o_y) / d_y``，交点 ``p = o + t * d``。只保留前向交点
  （``t >= 0``），按 ``t`` 升序返回三维点列表。方向与平面平行（``d_y == 0``）
  时没有确定的交点，返回空列表。
* **密度**：``density(y)`` 接受高度（也接受三维点，取其 Y 分量）。位于
  ``[hmin, hmax]`` 内返回层数 ``n``，否则返回 0.0。
* **密度积分 / 透射率**：沿视线求 ``t >= 0`` 上位于云层区间内线段的弧长
  ``L``，光学厚度 ``τ = n * L``，透射率 ``T = exp(-τ)``。
  由于区间内密度恒定，``τ`` 是精确的解析积分：任何等间距、权重和为 ``L``
  的逐样本累加（矩形 / 中点 / 梯形）都与它一致，因此 ``T`` 与逐样本暴力
  累加在浮点误差内完全相同。
* **光照步进**：``steps`` 是密度积分 / 光照步进的采样步数，可由 ``steps()``
  查询；解析积分即步进数趋于无穷时的精确结果。

由模型直接可得：
* 层数增加时（区间内新增层，或区间向外扩展），总密度 ``n`` 增大、弧长 ``L``
  不减，故 ``τ`` 严格增大、``T`` 严格下降（单调性可测）。
* 视线不穿过云层区间（无交点 / 平行 / 单层零厚度）时没有介质厚度，
  ``T`` 精确等于 ``1.0``（密度为 0 时透射率为 1，误差为 0）。
* 10k 条射线只做 O(层数) 次求交与 O(1) 次积分，远低于 800 ms 预算。

错误约定
--------
非法层高、非法步数、非法射线分别抛出 ``InvalidHeightError``、
``InvalidStepsError``、``InvalidRayError``。三者都是 ``ValueError`` 的子类
（兼容只捕获 ``ValueError`` 的调用方），同时类型与消息彼此可区分。
"""

from __future__ import annotations

import math

__all__ = [
    "CloudPlane",
    "CloudPlaneError",
    "InvalidHeightError",
    "InvalidStepsError",
    "InvalidRayError",
    "InvalidDensityError",
]


class CloudPlaneError(ValueError):
    """cloudplane 的非法参数基类（仍然是 ``ValueError``）。"""


class InvalidHeightError(CloudPlaneError):
    """层高非法：为空、非数值、非有限、为负等。"""


class InvalidStepsError(CloudPlaneError):
    """步数非法：非整数、非正、布尔值等。"""


class InvalidRayError(CloudPlaneError):
    """射线非法：结构、长度、数值有限性或零方向等。"""


class InvalidDensityError(CloudPlaneError):
    """密度查询参数非法（例如 NaN / Inf）。"""


# --------------------------------------------------------------------------
# 参数校验
# --------------------------------------------------------------------------
def _as_float(value, exc, what):
    """把 ``value`` 转成有限浮点数，失败时抛出指定异常。"""
    if isinstance(value, bool):
        raise exc("%s 必须是实数，收到布尔值 %r" % (what, value))
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise exc("%s 必须是实数，收到 %r" % (what, value))
    if not math.isfinite(result):
        raise exc("%s 必须是有限实数，收到 %r" % (what, value))
    return result


def _validate_heights(heights):
    if isinstance(heights, (str, bytes, bytearray)):
        raise InvalidHeightError("heights 必须是非空的可迭代实数序列")
    try:
        items = list(heights)
    except TypeError:
        raise InvalidHeightError("heights 必须是非空的可迭代实数序列")
    if not items:
        raise InvalidHeightError("heights 不能为空")
    result = []
    for item in items:
        h = _as_float(item, InvalidHeightError, "层高")
        if h < 0.0:
            raise InvalidHeightError("层高必须非负，收到 %r" % (item,))
        result.append(h)
    return result


def _validate_steps(steps):
    if isinstance(steps, bool):
        raise InvalidStepsError("steps 必须是正整数，收到布尔值 %r" % (steps,))
    if isinstance(steps, int):
        value = steps
    elif isinstance(steps, float) and math.isfinite(steps) and steps.is_integer():
        # 接受整值浮点（如 16.0），保证对数值型调用方友好。
        value = int(steps)
    else:
        raise InvalidStepsError("steps 必须是正整数，收到 %r" % (steps,))
    if value <= 0:
        raise InvalidStepsError("steps 必须为正，收到 %r" % (steps,))
    return value


def _validate_vector(vec, name):
    if isinstance(vec, (str, bytes, bytearray)):
        raise InvalidRayError("%s 必须是长度为 3 的实数序列" % name)
    try:
        values = list(vec)
    except TypeError:
        raise InvalidRayError("%s 必须是长度为 3 的实数序列" % name)
    if len(values) != 3:
        raise InvalidRayError("%s 必须包含 3 个分量，收到 %d 个" % (name, len(values)))
    return tuple(_as_float(v, InvalidRayError, name) for v in values)


def _validate_ray(ray):
    if isinstance(ray, (str, bytes, bytearray)):
        raise InvalidRayError("ray 必须是 (origin, direction) 二元组")
    try:
        parts = list(ray)
    except TypeError:
        raise InvalidRayError("ray 必须是 (origin, direction) 二元组")
    if len(parts) != 2:
        raise InvalidRayError("ray 必须由 origin 与 direction 两个向量组成")
    origin = _validate_vector(parts[0], "origin")
    direction = _validate_vector(parts[1], "direction")
    if direction == (0.0, 0.0, 0.0):
        raise InvalidRayError("direction 不能是零向量")
    return origin, direction


def _density_argument_height(x):
    """密度查询既可接受高度标量，也可接受三维点（取 Y 分量）。"""
    if isinstance(x, (tuple, list)):
        if len(x) != 3:
            raise InvalidDensityError("密度查询点必须是长度为 3 的序列")
        return _as_float(x[1], InvalidDensityError, "密度查询点")
    return _as_float(x, InvalidDensityError, "密度查询高度")


# --------------------------------------------------------------------------
# 主类
# --------------------------------------------------------------------------
class CloudPlane:
    """多层云平面：求交 + 密度积分 + 光照步进。"""

    def __init__(self, heights, steps):
        """构造。

        参数
        ----
        heights:
            各云层平面的高度（Y 坐标），非空、有限、非负的实数序列。
            内部按高度升序保存，输入顺序不影响结果。
        steps:
            密度积分 / 光照步进的正整数采样步数。
        """
        values = _validate_heights(heights)
        self._steps = _validate_steps(steps)
        self._heights = tuple(sorted(values))
        self._hmin = self._heights[0]
        self._hmax = self._heights[-1]
        # 每层贡献单位密度；云层区域内总密度等于层数。
        self._density_value = float(len(self._heights))

    # -- 基本属性 ---------------------------------------------------------
    def steps(self):
        """返回构造时给定的积分步数（int）。"""
        return self._steps

    def heights(self):
        """返回按高度升序排列的层高元组。"""
        return self._heights

    def layers(self):
        """返回按高度升序排列的层高列表（``heights()`` 的列表形式）。"""
        return list(self._heights)

    def density(self, x):
        """返回高度 ``x`` 处（或三维点 ``x`` 的 Y 分量处）的云密度。

        位于最低层与最高层之间时返回层数，否则返回 0.0（float）。
        """
        h = _density_argument_height(x)
        if self._hmin <= h <= self._hmax:
            return self._density_value
        return 0.0

    # -- 求交 -------------------------------------------------------------
    def hits(self, ray):
        """返回视线与各层平面的前向交点（按沿视线距离升序的 3 元组列表）。

        ``ray = (origin, direction)``。若 ``direction`` 平行于平面（Y 分量为
        0），则没有确定的交点，返回空列表。位于原点处的交点（t == 0）也计入。
        """
        origin, direction = _validate_ray(ray)
        oy = origin[1]
        dy = direction[1]
        if dy == 0.0:
            return []

        ox, _, oz = origin
        dx, dz = direction[0], direction[2]
        found = []
        for h in self._heights:
            t = (h - oy) / dy
            if t >= 0.0:
                found.append((t, ox + t * dx, oy + t * dy, oz + t * dz))
        # 按 t 升序；对相同 t 使用坐标保证确定性。
        found.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [(item[1], item[2], item[3]) for item in found]

    # -- 密度积分 / 透射率 ------------------------------------------------
    def optical_depth(self, ray):
        """返回视线穿过云介质的光学厚度（密度对弧长的积分）。

        只积分射线在 ``t >= 0`` 半直线上处在云层区间内的部分；没有厚度时
        返回 0.0。区间内密度恒定，故结果为精确的解析积分。
        """
        origin, direction = _validate_ray(ray)
        return self._tau(origin, direction)

    def transmittance(self, ray):
        """返回视线透射率 ``T = exp(-optical_depth)``（float，范围 [0, 1]）。

        没有介质厚度（无交点 / 平行 / 单层零厚度 / 密度为 0）时精确返回
        ``1.0``。
        """
        origin, direction = _validate_ray(ray)
        tau = self._tau(origin, direction)
        if tau <= 0.0:
            return 1.0
        result = math.exp(-tau)
        # exp(-tau) 对 tau > 0 恒在 (0, 1)；此处仅防御性钳制。
        if result < 0.0:
            return 0.0
        if result > 1.0:
            return 1.0
        return float(result)

    # -- 内部：光学厚度 ----------------------------------------------------
    def _tau(self, origin, direction):
        """计算 ``t >= 0`` 半直线上位于云层区间内的那一段的光学厚度。

        云层区间为 ``[hmin, hmax]``。射线与两个边界平面的交点参数排序后得到
        线性参数区间，再与 ``[0, inf)`` 相交。区间内密度恒为 ``n``，故
        ``tau = n * 弧长``。无有效区间时返回 0.0。
        """
        dy = direction[1]
        if dy == 0.0:
            # 平行于层平面：无平面交点，按“无求交”处理。
            return 0.0
        oy = origin[1]
        t_a = (self._hmin - oy) / dy
        t_b = (self._hmax - oy) / dy
        if t_a > t_b:
            t_a, t_b = t_b, t_a
        start = t_a if t_a > 0.0 else 0.0
        end = t_b
        if end <= start:
            return 0.0
        speed = math.sqrt(
            direction[0] * direction[0]
            + direction[1] * direction[1]
            + direction[2] * direction[2]
        )
        length = (end - start) * speed
        if length <= 0.0:
            return 0.0
        return self._density_value * length
