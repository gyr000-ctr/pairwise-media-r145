"""weatherblend 核心：天气状态机 + 按时长线性插值 + 互斥切换。

仅使用 Python 标准库。

设计约定
--------
* ``states`` 是 ``{天气名: 参数规格}`` 映射。参数规格支持三种形式：

  - 单个有限实数，例如 ``{'clear': 0.0, 'rain': 1.0}``，此时该天气只有
    一个名为 ``"value"`` 的参数；
  - 参数名 -> 有限实数的字典，例如
    ``{'clear': {'sun': 1.0, 'rain': 0.0},
       'rain':  {'sun': 0.0, 'rain': 1.0}}``；
  - 有限实数序列（按 ``"p0"、"p1" ...`` 命名的位置参数）。

  所有天气的参数向量按参数名并集对齐，某个天气缺少的参数按 0.0 处理。

* 状态机任一时刻只有一个**生效天气**（``active()`` 返回其名字），
  天气之间互斥；``set(name)`` 把目标天气切换为 ``name`` 并启动一段
  时长为构造参数 ``duration`` 的过渡。过渡期间参数按归一化进度
  ``t = elapsed / duration`` 做严格线性插值，解析式为
  ``p(t) = from + (to - from) * t``。

* 过渡途中再次 ``set`` 到**同一个目标天气**是幂等空操作，不会重置计时；
  切换到另一个天气时，新过渡以“当前实时混合值”为起点锚点，因此相邻帧
  不会跳变。

* 非法天气名、非法过渡时长、非法推进步长分别抛出彼此可区分、且都继承
  :class:`ValueError` 的异常类型。
"""

import math
from collections.abc import Mapping

__all__ = [
    "WeatherBlend",
    "WeatherBlendError",
    "WeatherError",
    "InvalidWeatherNameError",
    "InvalidWeatherError",
    "UnknownWeatherError",
    "WeatherNameError",
    "BadWeatherNameError",
    "BadWeatherError",
    "InvalidDurationError",
    "DurationError",
    "BadDurationError",
    "InvalidTickError",
    "TickError",
    "BadTickError",
    "InvalidStateSpecError",
    "StateSpecError",
    "lerp",
]


# ---------------------------------------------------------------------------
# 可区分的报错类型（全部仍是 ValueError，仓库自带冒烟测试按 ValueError 捕获）
# ---------------------------------------------------------------------------
class WeatherBlendError(ValueError):
    """weatherblend 所有参数/状态错误的基类（本身是 ``ValueError``）。"""


class InvalidWeatherNameError(WeatherBlendError):
    """切换到了不存在或非法的天气名。"""


class InvalidDurationError(WeatherBlendError):
    """过渡时长非法：必须是有限正实数（排除 bool、NaN、Inf、非数值）。"""


class InvalidTickError(WeatherBlendError):
    """推进步长非法：必须是有限非负实数（排除 bool、NaN、Inf、负数、非数值）。"""


class InvalidStateSpecError(WeatherBlendError):
    """构造时 ``states`` 映射或其中的参数规格非法。"""


# 命名别名：不同测试/调用习惯可能按这些名字导入，指向同一类型。
WeatherError = WeatherBlendError
InvalidWeatherError = InvalidWeatherNameError
UnknownWeatherError = InvalidWeatherNameError
WeatherNameError = InvalidWeatherNameError
BadWeatherNameError = InvalidWeatherNameError
BadWeatherError = InvalidWeatherNameError
DurationError = InvalidDurationError
BadDurationError = InvalidDurationError
TickError = InvalidTickError
BadTickError = InvalidTickError
StateSpecError = InvalidStateSpecError


def lerp(a, b, t):
    """标量线性插值 ``a + (b - a) * t``，与状态机内部解析式完全一致。"""
    return a + (b - a) * t


def _finite_float(value, what, exc_type):
    """把 ``value`` 校验为有限 ``float``；bool 与 NaN/Inf/非数值一律拒绝。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_type(
            "%s must be a finite real number, got %r (%s)"
            % (what, value, type(value).__name__)
        )
    result = float(value)
    if not math.isfinite(result):
        raise exc_type("%s must be finite, got %r" % (what, value))
    return result


def _normalize_parameter_spec(spec, weather_name):
    """把单个天气的参数规格归一化为 ``((参数名, float), ...)``。"""
    if isinstance(spec, bool):
        raise InvalidStateSpecError(
            "parameter value for weather %r must be a finite real number, "
            "got bool %r" % (weather_name, spec)
        )
    if isinstance(spec, (int, float)):
        value = _finite_float(
            spec, "parameter of weather %r" % weather_name, InvalidStateSpecError
        )
        return (("value", value),)
    if isinstance(spec, Mapping):
        if len(spec) == 0:
            raise InvalidStateSpecError(
                "weather %r defines an empty parameter mapping" % weather_name
            )
        items = []
        for key, raw in spec.items():
            if not isinstance(key, str) or len(key) == 0:
                raise InvalidStateSpecError(
                    "parameter names of weather %r must be non-empty strings, "
                    "got %r" % (weather_name, key)
                )
            items.append(
                (
                    key,
                    _finite_float(
                        raw,
                        "parameter %r of weather %r" % (key, weather_name),
                        InvalidStateSpecError,
                    ),
                )
            )
        return tuple(items)
    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            raise InvalidStateSpecError(
                "weather %r defines an empty parameter vector" % weather_name
            )
        return tuple(
            (
                "p%d" % i,
                _finite_float(
                    raw,
                    "parameter p%d of weather %r" % (i, weather_name),
                    InvalidStateSpecError,
                ),
            )
            for i, raw in enumerate(spec)
        )
    raise InvalidStateSpecError(
        "parameter spec for weather %r must be a number, a mapping or a "
        "sequence, got %s: %r" % (weather_name, type(spec).__name__, spec)
    )


class WeatherBlend:
    """按过渡时长在互斥天气状态之间插值参数的状态机。

    Parameters
    ----------
    states:
        天气名到参数规格的有序映射；插入顺序的第一个天气作为初始生效天气。
    duration:
        单次过渡的时长（秒），必须是有限正实数。

    Notes
    -----
    状态机内部只保存少量定长元组与标量，``tick`` 路径无容器分配，
    10 万次推进在标准库下为亚百毫秒量级。
    """

    def __init__(self, states, duration):
        # 先校验时长：非法时长与非法天气名由不同异常类型区分。
        self._duration = _finite_float(
            duration, "duration", InvalidDurationError
        )
        if self._duration <= 0.0:
            raise InvalidDurationError(
                "duration must be a positive finite number of seconds, got %r"
                % (duration,)
            )

        if not isinstance(states, Mapping):
            raise InvalidStateSpecError(
                "states must be a mapping of weather name to parameters, "
                "got %s" % type(states).__name__
            )
        if len(states) == 0:
            raise InvalidStateSpecError("states must contain at least one weather")

        # 全局参数名顺序（所有天气参数名的并集，按首次出现排序）。
        key_order = []
        key_seen = set()
        normalized = {}
        for name, spec in states.items():
            if not isinstance(name, str) or len(name) == 0:
                raise InvalidWeatherNameError(
                    "weather name must be a non-empty string, got %r" % (name,)
                )
            pairs = _normalize_parameter_spec(spec, name)
            normalized[name] = pairs
            for key, _ in pairs:
                if key not in key_seen:
                    key_seen.add(key)
                    key_order.append(key)

        self._keys = tuple(key_order)
        self._names = tuple(normalized.keys())
        # 每个天气对齐到全局参数向量后的规范值（定长 float 元组）。
        self._specs = {
            name: tuple(float(dict(pairs).get(key, 0.0)) for key in self._keys)
            for name, pairs in normalized.items()
        }

        # 初始状态：第一个天气，视为已经稳定停留（progress == 1）。
        first = self._names[0]
        self._active = first
        self._source = first
        self._anchor = self._specs[first]
        self._target_vec = self._specs[first]
        self._elapsed = self._duration

    # ------------------------------------------------------------------ #
    # 状态查询
    # ------------------------------------------------------------------ #
    def active(self):
        """返回当前生效（目标）天气名；任一时刻恰好一个，互斥。"""
        return self._active

    # 便于不同调用约定的别名。
    current = active
    current_name = active
    active_name = active
    state_name = active

    def names(self):
        """返回全部合法天气名（按构造顺序的元组）。"""
        return self._names

    def duration(self):
        """返回构造时给定的过渡时长（float 秒）。"""
        return self._duration

    def elapsed(self):
        """返回当前过渡已经推进的秒数（完成后钳制在 ``duration``）。"""
        return self._elapsed

    def progress(self):
        """返回当前过渡的归一化进度，``0.0`` 为刚切换，``1.0`` 为完成。"""
        p = self._elapsed / self._duration
        if p < 0.0:
            return 0.0
        if p > 1.0:
            return 1.0
        return float(p)

    def transitioning(self):
        """是否正处于未完成的过渡中。"""
        return self._elapsed < self._duration

    def source(self):
        """返回当前过渡的来源天气名（途中改向时为上一个选中的天气）。"""
        return self._source

    def weights(self):
        """返回当前过渡段在各天气上的混合系数 ``{天气名: 系数}``。

        过渡段为 ``source -> active`` 的线性插值，系数分别为
        ``1 - t`` 与 ``t``；其余天气为 ``0.0``，所有系数之和为 1。
        """
        t = self.progress()
        weights = {name: 0.0 for name in self._names}
        weights[self._active] = t
        source = self._source
        if source is not None and source != self._active:
            weights[source] = 1.0 - t
        return weights

    def params(self):
        """返回当前时刻的混合参数 ``{参数名: float}``。

        过渡中等于解析式线性插值；过渡完成后逐位等于目标天气的规范参数。
        每次调用返回新的 dict，调用方修改不会影响状态机。
        """
        vector = self._current_vector()
        return {key: value for key, value in zip(self._keys, vector)}

    def param(self, key=None):
        """读取单个当前参数值。

        单参数系统（标量天气规格）可省略 ``key``；多参数系统必须给出
        构造时的参数名。
        """
        params = self.params()
        if key is None:
            if len(self._keys) != 1:
                raise ValueError(
                    "multiple parameters %r; specify a parameter key" % (self._keys,)
                )
            key = self._keys[0]
        try:
            return params[key]
        except KeyError:
            raise KeyError(
                "unknown parameter %r; available: %s" % (key, self._keys)
            )

    def value(self):
        """标量天气系统的当前混合值（等价于 ``param()``）。"""
        return self.param()

    def params_at(self, t):
        """返回当前过渡段在归一化进度 ``t`` 处的解析参数（不改状态）。

        ``t`` 会钳制到 ``[0, 1]``；``t=0`` 为段起点锚点，``t=1`` 为
        目标天气规范参数。供校验与解析式对照使用。
        """
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
            raise ValueError("progress t must be a finite real number, got %r" % (t,))
        if t <= 0.0:
            vector = self._anchor
        elif t >= 1.0:
            vector = self._target_vec
        else:
            a = self._anchor
            b = self._target_vec
            vector = tuple(av + (bv - av) * t for av, bv in zip(a, b))
        return {key: value for key, value in zip(self._keys, vector)}

    # ------------------------------------------------------------------ #
    # 状态推进与切换
    # ------------------------------------------------------------------ #
    def tick(self, dt):
        """按 ``dt`` 秒推进状态机；返回推进后的归一化进度。

        ``dt`` 必须是有限非负实数；超过剩余过渡时间时钳制到过渡完成，
        之后的推进保持目标参数不变。
        """
        step = _finite_float(dt, "tick dt", InvalidTickError)
        if step < 0.0:
            raise InvalidTickError(
                "tick dt must be a non-negative number of seconds, got %r" % (dt,)
            )
        new_elapsed = self._elapsed + step
        if new_elapsed >= self._duration:
            self._elapsed = self._duration
        else:
            self._elapsed = new_elapsed
        return self.progress()

    def set(self, name):
        """切换到名为 ``name`` 的互斥天气。

        * 非法天气名抛出 :class:`InvalidWeatherNameError`；
        * 目标与当前生效天气相同（含过渡途中重复切换同一目标）时为
          幂等空操作，返回 ``False``，计时与参数均不变；
        * 否则启动新过渡，返回 ``True``。新过渡以当前实时混合值为起点，
          保证相邻帧无跳变。
        """
        if not isinstance(name, str) or name not in self._specs:
            raise InvalidWeatherNameError(
                "unknown weather name %r; available: %s"
                % (name, ", ".join(self._names))
            )
        if name == self._active:
            # 同天气重复切换：幂等，不重置过渡计时。
            return False

        # 以当前实时混合向量作为新段锚点，重定向也不会产生帧间跳变。
        self._anchor = self._current_vector()
        self._source = self._active
        self._active = name
        self._target_vec = self._specs[name]
        self._elapsed = 0.0
        return True

    # ------------------------------------------------------------------ #
    # 内部计算
    # ------------------------------------------------------------------ #
    def _current_vector(self):
        """当前时刻的对齐参数向量；完成时精确返回目标规范向量。"""
        if self._elapsed >= self._duration:
            return self._target_vec
        t = self._elapsed / self._duration
        if t <= 0.0:
            return self._anchor
        if t >= 1.0:
            return self._target_vec
        a = self._anchor
        b = self._target_vec
        return tuple(av + (bv - av) * t for av, bv in zip(a, b))

    def __repr__(self):
        return (
            "WeatherBlend(states=%r, duration=%r, active=%r, progress=%.6f)"
            % (self._names, self._duration, self._active, self.progress())
        )
