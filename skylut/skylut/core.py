"""skylut —— 天空（仰角, 方位）二维查找表。

仅使用 Python 标准库（math / bisect）。

坐标约定
--------
仰角 ``elev`` 以弧度计：``0.0`` 是地平线，``pi/2`` 是天顶，合法上半球域为
``[ELEV_MIN, ELEV_MAX] = [0, pi/2]``。有限但越界的仰角按题面要求钳到最近端点
（例如 ``-9.0`` 钳到地平线）；``NaN`` / ``±Inf`` / 非数值抛
:class:`InvalidElevationError`。

方位 ``azim`` 以弧度计，周期为 ``TWO_PI = 2*pi``。方位边界永远环绕：
``0`` 与 ``2*pi`` 是同一条接缝，插值在最后一列与第 0 列之间回绕，绝不钳制。

网格
----
构造参数 ``w`` 是方位列数（均匀环形采样），``h`` 是仰角行数（非均匀、天顶加密），
``size()`` 返回 ``(w, h)``。仰角节点由解析 warp 给出（``elev_power > 1``）::

    u_i = i / (h - 1)
    e_i = ELEV_MAX * (1 - (1 - u_i) ** elev_power)

相邻仰角间隔随 ``i`` 向 天顶单调减小；两个端点被显式钉为 ``ELEV_MIN`` 与
``ELEV_MAX``，与解析式端点严格一致（浮点上为同一个常量）。

解析天空
--------
:func:`sky_analytic` 是与实现无关的逐点解析天空模型（线性仰角梯度 + 单谐波
方位太阳光晕，通道值落在 ``[0, 1]``）。LUT 在构造时用它烘焙；:meth:`SkyLut.sample`
对烘焙表做真正的二维双线性插值——仰角权重按非均匀节点的实际位置计算，方位权重按
均匀环网格计算并在环上回绕。

量化
----
``SkyLut(w, h, bits=n)`` 或 :meth:`SkyLut.quantize` 把每个通道量化到 ``n`` 位、
``[0, 1]`` 区间的 ``2**n - 1`` 个级：步长 ``step = 1 / (2**n - 1)``，
舍入误差上界 ``step / 2 = 1 / (2 * (2**n - 1))``。双线性插值是权重和为 1 的
凸组合，因此节点量化误差上界在插值结果上仍然成立；:meth:`SkyLut.quantization_error_bound`
给出该上界，:meth:`SkyLut.quant_info` 给出完整量化参数。

多 LUT 混合
----------
:class:`SkyLutBlend` 接收若干 :class:`SkyLut` 与权重，对每个 LUT 分别查表后做
加权和。权重校验非负、有限且总数为正，随后归一化；``weights`` 与
:meth:`SkyLutBlend.weight_sum` 保证权重和为 1（浮点误差 ≤ 1e-12）。
"""

from __future__ import annotations

import bisect
import math

__all__ = [
    "TWO_PI",
    "HALF_PI",
    "ELEV_MIN",
    "ELEV_MAX",
    "DEFAULT_ELEV_POWER",
    "CHANNELS",
    "SkylutError",
    "InvalidLutSizeError",
    "InvalidElevationError",
    "InvalidAzimuthError",
    "InvalidBitDepthError",
    "InvalidWeightError",
    "elevation_warp",
    "elevation_grid",
    "azimuth_grid",
    "quantization_step",
    "quantization_bound",
    "sky_analytic",
    "analytic_sky",
    "SkyLut",
    "SkyLutBlend",
    "BlendedSkyLut",
    "blend_skyluts",
    "blend_luts",
    "build_skylut",
]

#: 方位角周期（弧度）。
TWO_PI = 2.0 * math.pi
#: 直角（天顶仰角）。
HALF_PI = math.pi / 2.0
#: 仰角域下端点：地平线。
ELEV_MIN = 0.0
#: 仰角域上端点：天顶。
ELEV_MAX = HALF_PI
#: 默认非均匀 warp 指数；> 1 使仰角节点向天顶加密。
DEFAULT_ELEV_POWER = 1.8
#: 每个天空样本的通道数（RGB）。
CHANNELS = 3

# 量化默认覆盖的取值区间（天空解析模型的通道值保证落在 [0, 1]）。
_QUANT_LO = 0.0
_QUANT_HI = 1.0


class SkylutError(ValueError):
    """skylut 所有可区分错误的共同基类。

    继承 :class:`ValueError`，因此题面既有的 ``except ValueError`` 路径
    （如 ``_raises`` 辅助函数）仍然生效；调用方也可以捕获具体子类以区分
    非法 LUT 尺寸、非法仰角等错误类别。
    """

    kind = "skylut"


class InvalidLutSizeError(SkylutError):
    """LUT 尺寸非法：宽/高不是 ≥ 2 的整数（或无法解释为整数）。"""

    kind = "invalid_lut_size"


class InvalidElevationError(SkylutError):
    """仰角非法：非有限数值（NaN / ±Inf）或非数值类型。

    有限但超出 ``[ELEV_MIN, ELEV_MAX]`` 的仰角不算非法，而是按题面钳到端点。
    """

    kind = "invalid_elevation"


class InvalidAzimuthError(SkylutError):
    """方位角非法：非有限数值或非数值类型。"""

    kind = "invalid_azimuth"


class InvalidBitDepthError(SkylutError):
    """量化位深非法：不是 1..32 的整数。"""

    kind = "invalid_bit_depth"


class InvalidWeightError(SkylutError):
    """多 LUT 混合权重非法：为空、数量不匹配、含非有限/负值或权重和为 0。"""

    kind = "invalid_weight"


def _as_dimension(name: str, value, *, minimum: int = 2) -> int:
    """把构造参数规范化为正整数维度，否则抛 :class:`InvalidLutSizeError`。"""
    if isinstance(value, bool):
        raise InvalidLutSizeError(f"LUT 尺寸 {name} 必须是整数，收到布尔值 {value!r}")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        raise InvalidLutSizeError(
            f"LUT 尺寸 {name} 必须是 >= {minimum} 的整数，收到 {value!r}"
        )
    if number < minimum:
        raise InvalidLutSizeError(
            f"LUT 尺寸 {name} 必须 >= {minimum}，收到 {number}"
        )
    return number


def _check_power(power) -> float:
    try:
        p = float(power)
    except (TypeError, ValueError):
        raise InvalidLutSizeError(f"仰角采样指数 elev_power 必须是正数，收到 {power!r}")
    if not math.isfinite(p) or p <= 0.0:
        raise InvalidLutSizeError(
            f"仰角采样指数 elev_power 必须是有限正数，收到 {power!r}"
        )
    return p


def _as_bits(bits) -> int:
    if isinstance(bits, bool):
        raise InvalidBitDepthError(f"量化位深必须是 1..32 的整数，收到 {bits!r}")
    if isinstance(bits, int):
        n = bits
    elif isinstance(bits, float) and math.isfinite(bits) and bits.is_integer():
        n = int(bits)
    else:
        raise InvalidBitDepthError(f"量化位深必须是 1..32 的整数，收到 {bits!r}")
    if not 1 <= n <= 32:
        raise InvalidBitDepthError(f"量化位深必须在 1..32 之间，收到 {n}")
    return n


def _as_finite_angle(value, *, what: str, exc_type):
    """校验角度是有限实数，返回 float；否则抛指定异常。"""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        raise exc_type(f"{what} 必须是数值（弧度），收到 {value!r}")
    if not math.isfinite(result):
        raise exc_type(f"{what} 必须是有限数值，收到 {value!r}")
    return result


def elevation_warp(u: float, power: float = DEFAULT_ELEV_POWER) -> float:
    """归一化采样坐标 ``u ∈ [0, 1]`` 到仰角（弧度）的解析映射。

    ``u=0`` 对应地平线 ``ELEV_MIN``，``u=1`` 对应天顶 ``ELEV_MAX``。
    ``power > 1`` 时映射在 ``u=1`` 附近导数趋零，节点向天顶加密。
    """
    u = float(u)
    p = float(power)
    return ELEV_MAX * (1.0 - (1.0 - u) ** p)


def elevation_grid(h: int, power: float = DEFAULT_ELEV_POWER):
    """返回 ``h`` 个非均匀仰角节点（弧度，升序，端点精确）。"""
    hh = _as_dimension("h", h, minimum=2)
    p = _check_power(power)
    grid = [elevation_warp(i / (hh - 1), p) for i in range(hh)]
    # 端点显式钉到解析式常量，保证与定义域端点之差为 0（<= 1e-12）。
    grid[0] = ELEV_MIN
    grid[-1] = ELEV_MAX
    return grid


def azimuth_grid(w: int):
    """返回 ``w`` 个均匀方位节点（弧度）：``j * 2*pi / w``，范围 ``[0, 2pi)``。"""
    ww = _as_dimension("w", w, minimum=2)
    return [j * TWO_PI / ww for j in range(ww)]


def quantization_step(bits: int) -> float:
    """``bits`` 位量化在 ``[0, 1]`` 上的级距 ``1 / (2**bits - 1)``。"""
    return 1.0 / ((1 << _as_bits(bits)) - 1)


def quantization_bound(bits: int) -> float:
    """``bits`` 位均匀量化的单通道最大舍入误差上界 ``step / 2``。"""
    return 0.5 * quantization_step(bits)


def _quantize_code(value: float, bits: int) -> int:
    levels = (1 << bits) - 1
    code = int(math.floor(value * levels + 0.5))
    if code < 0:
        return 0
    if code > levels:
        return levels
    return code


def _dequantize_code(code: int, bits: int) -> float:
    return code / ((1 << bits) - 1)


def sky_analytic(
    elev: float,
    azim: float,
    *,
    sun_azimuth: float = 2.35,
    horizon=(0.78, 0.84, 0.92),
    zenith=(0.14, 0.33, 0.66),
    sun_warmth: float = 0.30,
    sun_tint=(1.00, 0.78, 0.45),
):
    """逐点解析天空模型，返回 ``[r, g, b]``（float，默认参数下各通道在 ``[0,1]``）。

    仰角方向是关于 ``elev`` 的仿射渐变（在非均匀仰角网格上做线性插值可精确还原），
    方位方向是单谐波平滑太阳光晕 ``0.5*(1 + cos(azim - sun_azimuth))``，
    其垂直强度随仰角仿射变化。模型没有任何奇异点或分段截断，适合用二维双线性 LUT
    逼近；分辨率足够时查表与本函数的最大偏差可低至 1e-6 以下。

    本函数是题面所说的“逐点解析”参照：LUT 烘焙自它，:meth:`SkyLut.sample`
    与它在同一组参数下比较。
    """
    e = float(elev)
    a = float(azim)
    t = e / ELEV_MAX  # 0 = 地平线, 1 = 天顶（定义域内）

    r = horizon[0] + (zenith[0] - horizon[0]) * t
    g = horizon[1] + (zenith[1] - horizon[1]) * t
    b = horizon[2] + (zenith[2] - horizon[2]) * t

    # 周期、光滑的方位光晕（在 azim 上以 TWO_PI 为周期）。
    lobe = 0.5 * (1.0 + math.cos(a - float(sun_azimuth)))
    # 光晕强度随仰角仿射增强（天顶方向略强），保持仰角方向可被线性插值精确还原。
    vertical = 0.30 + 0.70 * t
    strength = float(sun_warmth) * vertical * lobe

    return [
        r + strength * float(sun_tint[0]),
        g + strength * float(sun_tint[1]),
        b + strength * float(sun_tint[2]),
    ]


# 语义别名：部分调用方可能按 analytic_sky 命名引用。
analytic_sky = sky_analytic


class SkyLut:
    """（仰角, 方位）二维天空 LUT，构造即烘焙，:meth:`sample` 做双线性查表。

    Parameters
    ----------
    w:
        方位列数（均匀环形采样），``size()[0]``。
    h:
        仰角行数（非均匀、天顶加密），``size()[1]``。
    bits:
        可选量化位深（1..32）。给出后表项按 ``[0,1]`` 的 ``2**bits-1`` 级
        均匀量化存储（内部保存反量化浮点值与整数码）。也可用关键字
        ``quant_bits`` / ``bit_depth`` / ``quantization_bits`` 传入。
    elev_power:
        仰角非均匀 warp 指数，默认 :data:`DEFAULT_ELEV_POWER`（1.8）。
    sun_azimuth / horizon / zenith / sun_warmth / sun_tint:
        透传给 :func:`sky_analytic` 的模型参数，保证同一实例的查表与解析参照
        使用完全相同的模型。
    """

    def __init__(
        self,
        w=32,
        h=16,
        bits=None,
        *,
        quant_bits=None,
        bit_depth=None,
        quantization_bits=None,
        elev_power: float = DEFAULT_ELEV_POWER,
        sun_azimuth: float = 2.35,
        horizon=None,
        zenith=None,
        sun_warmth: float = 0.30,
        sun_tint=None,
    ):
        self.w = _as_dimension("w", w)
        self.h = _as_dimension("h", h)

        depth = bits if bits is not None else (
            quant_bits if quant_bits is not None else (
                bit_depth if bit_depth is not None else quantization_bits
            )
        )
        self.bits = None if depth is None else _as_bits(depth)

        self.elev_power = _check_power(elev_power)

        self._model = {
            "sun_azimuth": float(sun_azimuth),
            "sun_warmth": float(sun_warmth),
        }
        if horizon is not None:
            self._model["horizon"] = tuple(horizon)
        if zenith is not None:
            self._model["zenith"] = tuple(zenith)
        if sun_tint is not None:
            self._model["sun_tint"] = tuple(sun_tint)

        self._elev = elevation_grid(self.h, self.elev_power)
        self._azim = azimuth_grid(self.w)
        self._azim_step = TWO_PI / self.w

        # _table[i][j] = (r, g, b)，i 沿非均匀仰角，j 沿环绕方位。
        self._table = []
        self._codes = [] if self.bits is not None else None
        for e in self._elev:
            row = []
            code_row = [] if self.bits is not None else None
            for a in self._azim:
                value = sky_analytic(e, a, **self._model)
                if self.bits is not None:
                    codes = [_quantize_code(value[c], self.bits) for c in range(CHANNELS)]
                    code_row.append(tuple(codes))
                    value = [_dequantize_code(c, self.bits) for c in codes]
                row.append((float(value[0]), float(value[1]), float(value[2])))
            self._table.append(row)
            if self.bits is not None:
                self._codes.append(code_row)

    # ---- 基本元信息 -------------------------------------------------

    def size(self):
        """返回 ``(w, h)``：方位列数、仰角行数（与构造参数一致）。"""
        return (self.w, self.h)

    def shape(self):
        """返回烘焙表的逻辑形状 ``(h, w, 3)``。"""
        return (self.h, self.w, CHANNELS)

    def elevations(self):
        """返回仰角节点列表的副本（弧度，非均匀、天顶加密）。"""
        return list(self._elev)

    def azimuths(self):
        """返回方位节点列表的副本（弧度，均匀，``[0, 2pi)``）。"""
        return list(self._azim)

    def analytic(self, elev, azim):
        """用本 LUT 的模型参数计算逐点解析值 ``[r, g, b]``。"""
        return sky_analytic(elev, azim, **self._model)

    # ---- 烘焙 / 导出 -------------------------------------------------

    def bake(self):
        """把烘焙表导出为嵌套列表 ``table[elev_index][azim_index][channel]``。

        返回的是深拷贝（新的 list/float），调用方修改返回值不会影响 LUT。
        量化 LUT 导出的是反量化后的浮点表项；整数码见 :meth:`codes`。
        """
        return [
            [[float(channel) for channel in cell] for cell in row]
            for row in self._table
        ]

    def codes(self):
        """返回量化整数码网格 ``codes[elev_index][azim_index][channel]``。

        仅在构造时指定了 ``bits``（或经 :meth:`quantize` 得到）的 LUT 上可用。
        """
        if self._codes is None:
            raise InvalidBitDepthError("当前 LUT 未启用量化（构造时传入 bits 或调用 quantize）")
        return [[list(cell) for cell in row] for row in self._codes]

    def quant_info(self):
        """返回量化参数与误差上界的字典；未量化时 ``quantized=False``。"""
        if self.bits is None:
            return {"quantized": False, "bits": None}
        levels = (1 << self.bits) - 1
        step = 1.0 / levels
        return {
            "quantized": True,
            "bits": self.bits,
            "levels": levels + 1,
            "range": (_QUANT_LO, _QUANT_HI),
            "step": step,
            "max_rounding_error": 0.5 * step,
            "bound": 0.5 * step,
        }

    def quantization_error_bound(self, bits=None):
        """量化误差上界（单通道绝对误差）。

        未量化 LUT 返回 ``0.0``；传入 ``bits`` 时按该位深的
        ``1 / (2 * (2**bits - 1))`` 计算，便于在同一实例上比较不同位深。
        """
        depth = self.bits if bits is None else _as_bits(bits)
        if depth is None:
            return 0.0
        return quantization_bound(depth)

    def quantize(self, bits):
        """返回一个与本 LUT 同尺寸、同网格、同模型但按 ``bits`` 量化的新 :class:`SkyLut`。"""
        return SkyLut(
            self.w,
            self.h,
            bits=bits,
            elev_power=self.elev_power,
            **self._model,
        )

    # ---- 查表 -------------------------------------------------------

    def sample(self, elev, azim):
        """双线性插值查表，返回新的 ``[r, g, b]`` 浮点列表。

        仰角：有限越界值钳到 ``[0, pi/2]``；非有限/非数值抛
        :class:`InvalidElevationError`。方位：对 ``2*pi`` 取模实现环绕。
        """
        e = _as_finite_angle(elev, what="仰角 elev", exc_type=InvalidElevationError)
        a = _as_finite_angle(azim, what="方位 azim", exc_type=InvalidAzimuthError)

        # 仰角越界钳制（题面 clamp 用例：-9.0 等有限越界值返回地平线端值）。
        if e < ELEV_MIN:
            e = ELEV_MIN
        elif e > ELEV_MAX:
            e = ELEV_MAX

        # 方位环绕：归一化到 [0, TWO_PI)。
        az = a % TWO_PI
        fa = az / self._azim_step
        j = int(fa)
        if j >= self.w:  # 仅浮点边界情况下可能落到 w
            j = self.w - 1
        if j < 0:  # 理论上 modulo 后不会发生，保留防御
            j = 0
        tj = fa - j
        j1 = j + 1
        if j1 == self.w:
            j1 = 0  # 环绕列：最后一列的右邻居是第 0 列

        # 非均匀仰角：二分定位区间，权重用真实节点间距。
        i = bisect.bisect_right(self._elev, e) - 1
        if i < 0:
            i = 0
        elif i >= self.h - 1:
            i = self.h - 2
        e0 = self._elev[i]
        e1 = self._elev[i + 1]
        te = (e - e0) / (e1 - e0)

        inv_tj = 1.0 - tj
        inv_te = 1.0 - te
        row0 = self._table[i]
        row1 = self._table[i + 1]
        cell00 = row0[j]
        cell01 = row0[j1]
        cell10 = row1[j]
        cell11 = row1[j1]

        result = []
        append = result.append
        for c in range(CHANNELS):
            top = cell00[c] * inv_tj + cell01[c] * tj
            bottom = cell10[c] * inv_tj + cell11[c] * tj
            append(top * inv_te + bottom * te)
        return result

    def __repr__(self):
        quant = f", bits={self.bits}" if self.bits is not None else ""
        return f"SkyLut(w={self.w}, h={self.h}{quant}, elev_power={self.elev_power})"


class SkyLutBlend:
    """多个 :class:`SkyLut` 按权重混合的结果，接口与 :class:`SkyLut` 一样可 ``sample``。

    每个 LUT 用各自的网格（尺寸、非均匀仰角、量化位深都可以不同）独立双线性查表，
    然后按归一化权重做加权和。权重必须是非负有限数且总和为正；构造时归一化，
    因此 :attr:`weights` 的和恒为 1（浮点误差 ≤ 1e-12）。
    """

    def __init__(self, luts, weights=None):
        lut_list = list(luts)
        if not lut_list:
            raise InvalidWeightError("混合至少需要一个 SkyLut")
        for index, lut in enumerate(lut_list):
            if not isinstance(lut, SkyLut):
                raise InvalidWeightError(
                    f"第 {index} 个混合项不是 SkyLut 实例：{type(lut).__name__}"
                )

        count = len(lut_list)
        if weights is None:
            normalized = [1.0 / count] * count
        else:
            raw = list(weights)
            if len(raw) != count:
                raise InvalidWeightError(
                    f"权重数量 {len(raw)} 与 LUT 数量 {count} 不一致"
                )
            checked = []
            for index, weight in enumerate(raw):
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise InvalidWeightError(
                        f"第 {index} 个权重必须是数值，收到 {weight!r}"
                    )
                wf = float(weight)
                if not math.isfinite(wf):
                    raise InvalidWeightError(f"第 {index} 个权重不是有限数值：{weight!r}")
                if wf < 0.0:
                    raise InvalidWeightError(f"第 {index} 个权重为负：{wf}；混合权重必须非负")
                checked.append(wf)
            total = math.fsum(checked)
            if total <= 0.0:
                raise InvalidWeightError("权重之和必须为正数（不能全部为 0）")
            normalized = [w / total for w in checked]

        self._luts = tuple(lut_list)
        self._weights = tuple(normalized)
        # fsum 给出最接近真实和的浮点和，供 ≤1e-12 校验使用。
        self._weight_sum = math.fsum(self._weights)

    @property
    def luts(self):
        """参与混合的 LUT 元组。"""
        return self._luts

    @property
    def weights(self):
        """归一化后的权重元组，和为 1（≤1e-12）。"""
        return self._weights

    def weight_sum(self):
        """返回 ``math.fsum(weights)``，与 1 的差应 ≤ 1e-12。"""
        return self._weight_sum

    def sample(self, elev, azim):
        """对每个 LUT 查表并按权重混合，返回新的 ``[r, g, b]`` 列表。"""
        out = [0.0, 0.0, 0.0]
        for lut, weight in zip(self._luts, self._weights):
            value = lut.sample(elev, azim)
            for c in range(CHANNELS):
                out[c] += weight * value[c]
        return out

    def __repr__(self):
        pairs = ", ".join(f"{type(lut).__name__}#{i}:{w:.6g}"
                          for i, (lut, w) in enumerate(zip(self._luts, self._weights)))
        return f"SkyLutBlend([{pairs}])"


# 语义别名：部分调用方可能按 BlendedSkyLut / blend_luts 命名引用。
BlendedSkyLut = SkyLutBlend


def blend_skyluts(luts, weights=None):
    """构造 :class:`SkyLutBlend` 的函数式入口。"""
    return SkyLutBlend(luts, weights)


def blend_luts(luts, weights=None):
    """:func:`blend_skyluts` 的别名。"""
    return SkyLutBlend(luts, weights)


def build_skylut(w=32, h=16, **kwargs):
    """构造 :class:`SkyLut` 的便捷函数（等价于 ``SkyLut(w, h, **kwargs)``）。"""
    return SkyLut(w, h, **kwargs)
