"""weatherblend 核心：天气状态机 + 线性参数插值 + 互斥规则（仅使用 Python 标准库）。

设计要点
--------
- 每个天气状态对应一组目标参数（向量）。状态机任意时刻只持有 *一个* 目标状态，
  因此互斥天气在结构上不可能同时生效（``active()`` 永远只返回一个名字）。
- ``set()`` 切换时以 *当前混合结果* 作为新锚点（retarget-from-current），
  过渡从当前值出发，保证切换瞬间零跳变。
- 过渡期间按 ``elapsed / duration`` 做线性插值；过渡结束后精确吸附到目标参数，
  不残留浮点误差。
- 重复 ``set()`` 到同一个目标状态是幂等 no-op，不重置过渡、不改变任何参数。
- 非法天气名、非法过渡时长、非法推进步长分别抛出可区分的异常子类
  （均为 ``ValueError`` 子类，兼容 ``except ValueError``）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

__all__ = [
    "WeatherBlend",
    "WeatherBlendError",
    "InvalidWeatherNameError",
    "InvalidDurationError",
    "InvalidTickError",
    "InvalidWeatherConfigError",
]


class WeatherBlendError(ValueError):
    """weatherblend 所有参数错误的基类（本身仍是 ValueError）。"""


class InvalidWeatherNameError(WeatherBlendError):
    """非法天气状态名（未知名称或类型错误）。"""


class InvalidDurationError(WeatherBlendError):
    """非法过渡时长（非正数、非数值、非有限值）。"""


class InvalidTickError(WeatherBlendError):
    """非法推进步长（负数、非数值、非有限值）。"""


class InvalidWeatherConfigError(WeatherBlendError):
    """非法状态配置（states 结构或参数值不合法）。"""


def _is_real_number(value):
    """真·实数：int/float、排除 bool、必须有限。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class WeatherBlend:
    """天气混合状态机。

    Parameters
    ----------
    states:
        天气状态表，形如 ``{名称: 参数}``。参数支持两种写法（不可混用）：

        * 标量简写：``{"clear": 0.0, "rain": 1.0}``，内部归一到单参数 ``"value"``；
        * 多参数字典：``{"clear": {"wind": 0.2, "rain": 0.0}, ...}``，
          各状态的参数键取并集，缺失键按 ``0.0`` 处理。
    duration:
        过渡时长，必须为正的有限实数（``int`` 或 ``float``）。
    """

    def __init__(self, states, duration):
        if not isinstance(states, Mapping) or len(states) == 0:
            raise InvalidWeatherConfigError(
                "states 必须是非空映射: {天气名: 参数}"
            )

        scalar_mode = None
        vectors = {}
        param_keys = set()
        for name, spec in states.items():
            if not isinstance(name, str) or name == "":
                raise InvalidWeatherConfigError("天气名必须是非空字符串")
            if isinstance(spec, Mapping):
                is_scalar = False
            elif _is_real_number(spec):
                is_scalar = True
            else:
                raise InvalidWeatherConfigError(
                    "状态 %r 的参数必须是有限实数或参数字典" % name
                )
            if scalar_mode is None:
                scalar_mode = is_scalar
            elif is_scalar != scalar_mode:
                raise InvalidWeatherConfigError(
                    "标量参数与字典参数不能在同一台状态机中混用"
                )
            if is_scalar:
                vectors[name] = (float(spec),)
            else:
                vec = {}
                for key, val in spec.items():
                    if not isinstance(key, str) or key == "":
                        raise InvalidWeatherConfigError(
                            "状态 %r 存在非字符串参数键" % name
                        )
                    if not _is_real_number(val):
                        raise InvalidWeatherConfigError(
                            "状态 %r 的参数 %r 必须是有限实数" % (name, key)
                        )
                    vec[key] = float(val)
                vectors[name] = vec
                param_keys.update(vec)

        if not _is_real_number(duration) or duration <= 0:
            raise InvalidDurationError(
                "过渡时长 duration 必须是正的有限实数，收到 %r" % (duration,)
            )

        if scalar_mode:
            self._keys = ("value",)
            self._targets = {name: vec for name, vec in vectors.items()}
        else:
            if not param_keys:
                raise InvalidWeatherConfigError("参数字典至少需要一个参数键")
            self._keys = tuple(sorted(param_keys))
            self._targets = {
                name: tuple(vec.get(key, 0.0) for key in self._keys)
                for name, vec in vectors.items()
            }

        self._duration = float(duration)
        first_name = next(iter(states))
        self._target = first_name
        self._anchor = self._targets[first_name]
        # elapsed == duration 表示当前没有进行中的过渡（空闲态）。
        self._elapsed = self._duration
        self._cached = self._anchor

    # ------------------------------------------------------------------ #
    # 状态机操作
    # ------------------------------------------------------------------ #
    def set(self, name):
        """切换到目标天气。

        * 名称非法 -> ``InvalidWeatherNameError``；
        * 与当前目标相同 -> 幂等 no-op，返回 ``False``，不重置过渡；
        * 否则以当前混合结果为锚点开启新过渡，返回 ``True``。
        """
        if not isinstance(name, str) or name not in self._targets:
            raise InvalidWeatherNameError("未知天气状态: %r" % (name,))
        if name == self._target:
            return False
        # 从当前值起跳，切换瞬间参数完全不变（无跳变）。
        self._anchor = self._vector()
        self._target = name
        self._elapsed = 0.0
        self._cached = None
        return True

    def tick(self, dt):
        """推进状态机时间。``dt`` 必须是非负有限实数，否则 ``InvalidTickError``。"""
        if not _is_real_number(dt) or dt < 0:
            raise InvalidTickError("推进步长必须是非负有限实数，收到 %r" % (dt,))
        if self._elapsed < self._duration:
            self._elapsed = min(self._duration, self._elapsed + float(dt))
            self._cached = None

    # ------------------------------------------------------------------ #
    # 只读查询
    # ------------------------------------------------------------------ #
    def active(self):
        """当前生效（或正在过渡进入）的天气名，恒为单一合法状态。"""
        return self._target

    def progress(self):
        """当前过渡进度，范围 ``[0.0, 1.0]``；空闲态为 ``1.0``。"""
        if self._elapsed >= self._duration:
            return 1.0
        return self._elapsed / self._duration

    def params(self):
        """当前混合参数的快照字典（每次返回新字典，调用方可安全修改）。"""
        return dict(zip(self._keys, self._vector()))

    # ------------------------------------------------------------------ #
    # 内部：线性插值与缓存
    # ------------------------------------------------------------------ #
    def _vector(self):
        if self._cached is not None:
            return self._cached
        if self._elapsed >= self._duration:
            vec = self._targets[self._target]
        else:
            s = self._elapsed / self._duration
            anchor = self._anchor
            target = self._targets[self._target]
            vec = tuple(a + (b - a) * s for a, b in zip(anchor, target))
        self._cached = vec
        return vec
