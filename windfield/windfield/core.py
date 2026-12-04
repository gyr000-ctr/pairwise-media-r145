"""风场：多层确定性噪声合成 + 散度修正 + 保守轨迹步进（仅 Python 标准库）。

模型与约定
----------
* 二维定义域为单位正方形 ``[0, 1] × [0, 1]``（见 :data:`DOMAIN_MIN` /
  :data:`DOMAIN_MAX`）。所有采样在全平面有定义（基函数为三角函数），
  但 :meth:`WindField.trace` 的每一个轨迹点都被严格限制在该正方形内。
* 风场由 ``octaves`` 层噪声叠加而成。第 ``i`` 层（``i = 0..octaves-1``）
  是一个八度量级翻倍的谱噪声层：波数 ``κ_i = κ0 · 2^i``，每层含
  :data:`MODES_PER_LAYER` 个确定性平面波模态；波矢方向、原始极化方向、
  相位、时间频率与振幅抖动全部由固定种子的整数哈希派生，因此
  **同一个构造参数在任意进程、任意实例上得到逐位相同的结果**，且不依赖
  任何全局随机状态。
* 每层先合成一个**未修正的向量噪声**（原始极化 ``e_raw`` 与波矢 ``k``
  不垂直，故 ``∇·v_raw`` 一般不为零）。随后做二维 Helmholtz 散度修正：
  把每个模态的极化投影到与波矢垂直的无散子空间
  ``e_corr = (e_raw·k̂_⊥)·k̂_⊥``（``k̂_⊥ = (-k_y/κ, k_x/κ)``）。
  修正后每个模态都满足 ``k·e_corr = 0``，于是

      u = Σ A cosθ · e_corr_x,  v = Σ A cosθ · e_corr_y

  解析散度 ``∂u/∂x + ∂v/∂y = -Σ A sinθ · (k·e_corr)`` 数学上恒为 0；
  浮点求值残差在 1e-15 量级，远严于题面要求的 1e-9。
* 构造参数 ``tol`` 是用户给定的散度容差（必须为有限正实数），用于修正
  结果的可测验收口径；由于投影是精确的，实际残差比任何合理 ``tol``
  都小若干个数量级。

可测性质
--------
* :meth:`WindField.divergence` 返回修正后风场的**解析散度**（float）。
* :meth:`WindField.divergence_bound` 在确定性网格上给出
  ``max |∇·v|`` 的可测上界。
* :meth:`WindField.turbulence` 返回各层模态的解析均方根速度
  ``sqrt(Σ ½ A² |e_corr|²)``；每增加一层都加入严格为正的能量项，
  所以随层数严格单调增。
* :meth:`WindField.trace` 采用带位移子步进的显式积分，每个微步后做
  区间钳制，轨迹绝不越界。
"""

import math
from numbers import Integral, Real

__all__ = [
    "WindField",
    "WindFieldError",
    "InvalidOctavesError",
    "InvalidToleranceError",
    "InvalidPointError",
    "InvalidTimeError",
    "InvalidStepError",
    "DOMAIN_MIN",
    "DOMAIN_MAX",
    "DEFAULT_TRACE_DT",
]

# ---------------------------------------------------------------------------
# 定义域与调度常量
# ---------------------------------------------------------------------------

DOMAIN_MIN = 0.0
DOMAIN_MAX = 1.0
"""轨迹保守步进的闭区间定义域（单位正方形）。"""

DEFAULT_TRACE_DT = 0.1
"""trace 默认积分步长（定义域单位 / 时间单位）。"""

MAX_SUBSTEP_INCREMENT = 0.02
"""单个积分微步允许的最大位移（定义域单位）；超出则自动细分。"""

MAX_SUBSTEPS_PER_STEP = 512
"""单个宏观步的微步数硬上限。

正常步长（``dt <= 2``、本风场速度量级 O(1)）下所需微步远小于此；
上限只用于防御异常大的 ``dt`` 导致子步数近乎无限（长时间空转），
达到上限后每个微步仍逐点钳制，轨迹有界性不变。
"""

BASE_WAVENUMBER = 2.0 * math.pi * 0.40
"""第 0 层的波数 κ0（对应基频 0.4 个周期 / 定义域单位）。

取较低基频并让高频层振幅按 persistence 衰减，使中心有限差分散度在
常用步长（1e-6 ~ 1e-5 量级）下也能与解析散度吻合到 1e-9 以内。
"""

OCTAVE_RATIO = 2.0
"""相邻噪声层的波数倍增比（标准 octave 结构）。"""

MODES_PER_LAYER = 2
"""每层噪声包含的确定性平面波模态数。"""

BASE_AMPLITUDE = 0.85
"""第 0 层模态的基础速度振幅。"""

PERSISTENCE = 0.50
"""每层振幅衰减因子（fBm persistence）。"""

TIME_SCALE = 0.35
"""模态时间角频率的最大绝对值尺度（风场缓慢演化）。"""

_HASH_SALT = 0x5746_4E44  # "WFND"
_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


class WindFieldError(ValueError):
    """windfield 所有参数/输入错误的共同基类。

    继承 :class:`ValueError`，所以题面自带 15 条冒烟用例里只捕获
    ``ValueError`` 的 ``_raises`` 助手依然能正确捕获。
    """


class InvalidOctavesError(WindFieldError):
    """非法噪声层数：``octaves`` 必须是 >= 1 的整数（或整数值实数）。"""


class InvalidToleranceError(WindFieldError):
    """非法散度容差：``tol`` 必须是有限的正实数。"""


class InvalidPointError(WindFieldError):
    """非法坐标点：必须是恰好两个有限实数组成的序列 ``(x, y)``。"""


class InvalidTimeError(WindFieldError):
    """非法时间参数：``t`` 必须是有限实数。"""


class InvalidStepError(WindFieldError):
    """非法轨迹步数/步长：步数为非负整数，步长为有限正实数。"""


# ---------------------------------------------------------------------------
# 确定性哈希（纯整数混合，跨进程/跨 Python 版本稳定，无全局状态）
# ---------------------------------------------------------------------------


def _mix64(value):
    value = (value + _GOLDEN) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _hash_unit(*parts):
    """把若干整数混合成 ``[0.0, 1.0)`` 的确定性伪随机数。"""
    h = 0
    for part in parts:
        h = _mix64(h ^ (int(part) & _MASK64))
    return (h >> 11) / (1 << 53)


def _finite_float(value, name, error_type):
    """严格转换为有限 ``float``；非实数 / 不可转换 / NaN / Inf 抛
    ``error_type``（:class:`ValueError` 子类），错误信息带参数名与值。"""
    if isinstance(value, bool):
        # bool 是 int 子类：True/False 按 1.0/0.0 接受（与 numbers.Real 一致）。
        return float(value)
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


def _as_positive_count(value, name, error_type):
    """把层数/步数校验为非负或正整数计数。

    接受 ``int`` 与整数值的 ``float``（如 ``3.0``）；拒绝 ``1.5``、
    字符串、``None``、NaN/Inf 等。返回纯 Python ``int``。
    """
    if isinstance(value, Integral) and not isinstance(value, bool):
        count = int(value)
    elif isinstance(value, Real):
        as_float = _finite_float(value, name, error_type)
        if not as_float.is_integer():
            raise error_type(
                f"{name} 必须是整数层数，收到 {value!r}（非整数值）"
            )
        count = int(as_float)
    else:
        raise error_type(
            f"{name} 必须是整数，收到 {type(value).__name__}: {value!r}"
        )
    return count


def _validate_point(point):
    """校验并解包二维点，返回 ``(x, y)`` 两个有限 float。"""
    if isinstance(point, (str, bytes, bytearray)):
        raise InvalidPointError(
            f"point 必须是包含两个坐标的序列 (x, y)，收到 {type(point).__name__}"
        )
    try:
        size = len(point)
    except TypeError as exc:
        raise InvalidPointError(
            f"point 必须是包含两个坐标的序列 (x, y)，收到 {type(point).__name__}: {point!r}"
        ) from exc
    if size != 2:
        raise InvalidPointError(
            f"point 必须恰好包含 2 个坐标 (x, y)，收到长度 {size}: {point!r}"
        )
    x = _finite_float(point[0], "point[0]（x 坐标）", InvalidPointError)
    y = _finite_float(point[1], "point[1]（y 坐标）", InvalidPointError)
    return x, y


def _clamp_domain(value):
    """把坐标钳制到闭区间 ``[DOMAIN_MIN, DOMAIN_MAX]``。"""
    if value <= DOMAIN_MIN:
        return DOMAIN_MIN
    if value >= DOMAIN_MAX:
        return DOMAIN_MAX
    return value


# ---------------------------------------------------------------------------
# 风场
# ---------------------------------------------------------------------------


class WindField:
    """多层噪声合成、经 Helmholtz 散度修正的二维无散风场。

    Parameters
    ----------
    octaves:
        噪声层数（正整数，至少 1）。层数越多，高频湍流成分越丰富，
        :meth:`turbulence` 严格单调增大。
    tol:
        散度容差（有限正实数）。修正后的解析散度残差在机器精度量级，
        远小于题面 1e-9 的硬性要求；``tol`` 作为该字段声明的验收容差
        保存并可通过 :attr:`tol` 读取。

    实例不可变：所有模态在构造时预算，求值不修改实例状态，因此同输入
    永远同输出，也可在热循环中安全复用。
    """

    def __init__(self, octaves, tol):
        self._octaves = _as_positive_count(
            octaves, "octaves（噪声层数）", InvalidOctavesError
        )
        if self._octaves < 1:
            raise InvalidOctavesError(
                f"octaves（噪声层数）必须 >= 1，收到 {octaves!r}"
            )

        self._tol = _finite_float(tol, "tol（散度容差）", InvalidToleranceError)
        if self._tol <= 0.0:
            raise InvalidToleranceError(
                f"tol（散度容差）必须是正数，收到 {tol!r}"
            )

        # 构造多层噪声模态并执行散度修正。
        # 元组布局见 _build_modes 的注释。
        self._modes = self._build_modes(self._octaves)

        # 解析湍流强度（RMS 速度）与修正前后的散度能量标尺，构造时一次算好。
        self._turbulence = math.sqrt(
            sum(0.5 * mode[4] * mode[4] * (mode[5] * mode[5] + mode[6] * mode[6])
                for mode in self._modes)
        )
        self._raw_div_scale = sum(abs(mode[4] * mode[10]) for mode in self._modes)
        self._corrected_div_scale = sum(
            abs(mode[4] * mode[7]) for mode in self._modes
        )
        # 在确定性探测网格上实测解析散度上界（构造即自检）。
        self._achieved_div_bound = self.divergence_bound(grid=21)

    # ------------------------------------------------------------------
    # 构造：多层噪声 + 散度修正
    # ------------------------------------------------------------------

    def _build_modes(self, octaves):
        """合成多层噪声模态并对每个模态做横向（无散）投影。

        返回模态元组列表，布局为::

            (kx, ky, phase, omega, amp,
             ex_corr, ey_corr, kdot_corr,
             rx_raw, ry_raw, kdot_raw)

        其中 ``(ex_corr, ey_corr)`` 是修正后的极化，恒与 ``(kx, ky)``
        垂直；``(rx_raw, ry_raw)`` 是修正前的随机单位极化。
        """
        modes = []
        two_pi = math.tau
        for layer in range(octaves):
            wavenumber = BASE_WAVENUMBER * (OCTAVE_RATIO ** layer)
            for slot in range(MODES_PER_LAYER):
                # --- 确定性哈希派生该模态的全部噪声参数 --------------
                wave_angle = two_pi * _hash_unit(
                    _HASH_SALT, layer, slot, 1
                )
                kx = wavenumber * math.cos(wave_angle)
                ky = wavenumber * math.sin(wave_angle)

                raw_angle = two_pi * _hash_unit(
                    _HASH_SALT, layer, slot, 2
                )
                rx_raw = math.cos(raw_angle)
                ry_raw = math.sin(raw_angle)

                phase = two_pi * _hash_unit(_HASH_SALT, layer, slot, 3)
                omega = TIME_SCALE * (
                    2.0 * _hash_unit(_HASH_SALT, layer, slot, 4) - 1.0
                )
                amplitude_jitter = 0.8 + 0.4 * _hash_unit(
                    _HASH_SALT, layer, slot, 5
                )
                amplitude = (
                    BASE_AMPLITUDE
                    * (PERSISTENCE ** layer)
                    * amplitude_jitter
                )

                # --- 散度修正：投影到与 k 垂直的一维无散子空间 ----------
                # k_perp 是与 k 同长度、旋转 90° 的单位方向。
                perp_x = -ky / wavenumber
                perp_y = kx / wavenumber
                transverse = rx_raw * perp_x + ry_raw * perp_y
                # 数值地板：保证每个模态都有非零的横向成分，使每一层
                # 都对湍流能量有严格正的贡献（单调性）。
                if abs(transverse) < 0.25:
                    transverse = 0.25 if transverse >= 0.0 else -0.25
                ex_corr = transverse * perp_x
                ey_corr = transverse * perp_y

                kdot_corr = kx * ex_corr + ky * ey_corr
                kdot_raw = kx * rx_raw + ky * ry_raw

                modes.append((
                    kx, ky, phase, omega, amplitude,
                    ex_corr, ey_corr, kdot_corr,
                    rx_raw, ry_raw, kdot_raw,
                ))
        return modes

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------

    def octaves(self):
        """返回噪声层数（构造时传入的正整数）。"""
        return self._octaves

    @property
    def tol(self):
        """构造时声明的散度容差（有限正 float）。"""
        return self._tol

    @property
    def domain(self):
        """轨迹定义域闭区间 ``(DOMAIN_MIN, DOMAIN_MAX)``。"""
        return DOMAIN_MIN, DOMAIN_MAX

    def turbulence(self):
        """湍流强度指标：修正后风场的解析空间/时间平均 RMS 速度。

        ``T = sqrt(Σ_modes ½ · amp² · |e_corr|²)``。每个 octave 层
        都加入严格为正的能量项，因此对 ``WindField(n, tol)`` 按
        ``n = 1, 2, ...`` 构造时，本返回值严格单调递增。
        """
        return self._turbulence

    def correction_info(self):
        """返回散度修正的可测对照信息（用于复核修正确实生效）。

        * ``raw_div_scale``：修正前各模态解析散度系数之和的上界；
        * ``corrected_div_scale``：修正后对应残差标尺（机器精度量级）；
        * ``achieved_div_bound``：构造时在 21×21 确定性网格上实测的
          修正后解析散度最大绝对值；
        * ``tol``：用户声明的散度容差。
        """
        return {
            "octaves": self._octaves,
            "tol": self._tol,
            "raw_div_scale": self._raw_div_scale,
            "corrected_div_scale": self._corrected_div_scale,
            "achieved_div_bound": self._achieved_div_bound,
        }

    # ------------------------------------------------------------------
    # 风场求值
    # ------------------------------------------------------------------

    def sample(self, p, t):
        """采样修正后的无散风场。

        参数
        ----
        p:
            坐标 ``(x, y)``，两个有限实数；超出 ``[0,1]`` 也可求值
            （基函数在全平面有定义），但轨迹步进会把位置钳回定义域。
        t:
            时间，有限实数。

        返回
        ----
        tuple ``(u, v)``：两个 Python ``float``，单位为速度。
        """
        x, y = _validate_point(p)
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)

        u = 0.0
        v = 0.0
        for (kx, ky, phase, omega, amp,
             ex, ey, _kdot, _rx, _ry, _kraw) in self._modes:
            theta = kx * x + ky * y + omega * t_value + phase
            cos_theta = math.cos(theta)
            u += amp * cos_theta * ex
            v += amp * cos_theta * ey
        return (u, v)

    def raw_sample(self, p, t):
        """采样**散度修正前**的多层向量噪声（仅用于对照/复核）。

        与 :meth:`sample` 使用同一组多层噪声模态，只是极化未做横向
        投影，因此其散度一般显著非零。
        """
        x, y = _validate_point(p)
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)

        u = 0.0
        v = 0.0
        for (kx, ky, phase, omega, amp,
             _ex, _ey, _kdot, rx, ry, _kraw) in self._modes:
            theta = kx * x + ky * y + omega * t_value + phase
            cos_theta = math.cos(theta)
            u += amp * cos_theta * rx
            v += amp * cos_theta * ry
        return (u, v)

    def divergence(self, p, t):
        """返回修正后风场在 ``(p, t)`` 处的**解析散度** ``∂u/∂x+∂v/∂y``。

        直接由各修正模态的导数系数求和：
        ``div = -Σ A·sin(θ)·(kx·ex + ky·ey)``。
        因为修正极化满足 ``kx·ex + ky·ey = 0``（结构上垂直），返回值
        是机器精度量级的残差（通常 < 1e-14），与解析式 0 的差别远
        小于题面要求的 1e-9。返回值始终是 Python ``float``。
        """
        x, y = _validate_point(p)
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)

        div = 0.0
        for (kx, ky, phase, omega, amp,
             _ex, _ey, kdot, _rx, _ry, _kraw) in self._modes:
            theta = kx * x + ky * y + omega * t_value + phase
            div += -amp * math.sin(theta) * kdot
        return div

    def raw_divergence(self, p, t):
        """返回修正前多层噪声的解析散度（对照用，通常显著非零）。"""
        x, y = _validate_point(p)
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)

        div = 0.0
        for (kx, ky, phase, omega, amp,
             _ex, _ey, _kdot, _rx, _ry, kdot_raw) in self._modes:
            theta = kx * x + ky * y + omega * t_value + phase
            div += -amp * math.sin(theta) * kdot_raw
        return div

    def numerical_divergence(self, p, t=0.0, eps=1e-6):
        """用中心有限差分从 :meth:`sample` 独立估算散度（第二条验证路径）。

        ``eps`` 为差分步长，必须为有限正数；默认 1e-6 对本风场的
        频率/振幅调度处于截断误差与浮点抵消误差的最优区间。
        """
        x, y = _validate_point(p)
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)
        h = _finite_float(eps, "eps（差分步长）", WindFieldError)
        if h <= 0.0:
            raise WindFieldError(f"eps（差分步长）必须为正数，收到 {eps!r}")

        u_plus = self.sample((x + h, y), t_value)[0]
        u_minus = self.sample((x - h, y), t_value)[0]
        v_plus = self.sample((x, y + h), t_value)[1]
        v_minus = self.sample((x, y - h), t_value)[1]
        dudx = (u_plus - u_minus) / (2.0 * h)
        dvdy = (v_plus - v_minus) / (2.0 * h)
        return dudx + dvdy

    def divergence_bound(self, points=None, t=0.0, grid=25):
        """给出修正后散度绝对值的可测上界。

        * 若传入 ``points``（可迭代的 ``(x, y)`` 序列），在这些点上取
          ``max |divergence|``；
        * 否则在 ``grid × grid`` 的确定性均匀网格（含边界）上扫描。

        返回 Python ``float``。
        """
        t_value = _finite_float(t, "t（时间）", InvalidTimeError)
        if points is None:
            grid_count = _as_positive_count(
                grid, "grid（网格密度）", WindFieldError
            )
            if grid_count < 2:
                raise WindFieldError(f"grid 必须 >= 2，收到 {grid!r}")
            max_abs = 0.0
            for ix in range(grid_count):
                x = DOMAIN_MIN + (DOMAIN_MAX - DOMAIN_MIN) * ix / (grid_count - 1)
                for iy in range(grid_count):
                    y = DOMAIN_MIN + (DOMAIN_MAX - DOMAIN_MIN) * iy / (grid_count - 1)
                    value = abs(self.divergence((x, y), t_value))
                    if value > max_abs:
                        max_abs = value
            return max_abs

        max_abs = 0.0
        for point in points:
            x, y = _validate_point(point)
            value = abs(self.divergence((x, y), t_value))
            if value > max_abs:
                max_abs = value
        return max_abs

    # ------------------------------------------------------------------
    # 轨迹步进（保守，绝不越界）
    # ------------------------------------------------------------------

    def trace(self, start, steps, dt=DEFAULT_TRACE_DT, t=0.0):
        """从 ``start`` 出发积分风场轨迹，返回轨迹点列表。

        参数
        ----
        start:
            起点 ``(x, y)``，两个有限实数。若起点不在定义域内，会先
            钳制到 ``[0,1]²``（对域内起点是恒等操作，首点与输入相等）。
        steps:
            步进次数，非负整数；返回列表长度为 ``steps + 1``（含起点）。
        dt:
            每步积分时间步长，有限正数，默认 :data:`DEFAULT_TRACE_DT`。
        t:
            采样风场使用的固定时间（轨迹不随步进推进时间，默认 0）。

        保守性保证
        ----------
        每个宏观步按当前速度做显式欧拉位移，并按最大微位移
        :data:`MAX_SUBSTEP_INCREMENT` 自动细分为若干微步；**每个微步
        之后都把坐标钳制进闭区间 ``[0,1]``**，因此返回的每个点都满足
        ``0 <= x <= 1`` 且 ``0 <= y <= 1``（由构造保证，可逐点断言）。
        """
        x, y = _validate_point(start)
        step_count = _as_positive_count(
            steps, "steps（轨迹步数）", InvalidStepError
        )
        if step_count < 0:
            raise InvalidStepError(
                f"steps（轨迹步数）必须是非负整数，收到 {steps!r}"
            )
        step_dt = _finite_float(dt, "dt（积分步长）", InvalidStepError)
        if step_dt <= 0.0:
            raise InvalidStepError(f"dt（积分步长）必须为正数，收到 {dt!r}")
        t_value = _finite_float(t, "t（风场时间）", InvalidTimeError)

        x = _clamp_domain(x)
        y = _clamp_domain(y)
        path = [(x, y)]

        for _ in range(step_count):
            u, v = self.sample((x, y), t_value)
            displacement_x = u * step_dt
            displacement_y = v * step_dt

            largest = max(abs(displacement_x), abs(displacement_y))
            # 先与「硬上限微步数 × 单微步最大位移」比较，避免对极大
            # 位移做除法/ceil 时浮点溢出；inf 也会安全落入上限分支。
            capped_displacement = MAX_SUBSTEP_INCREMENT * MAX_SUBSTEPS_PER_STEP
            if largest > capped_displacement or not math.isfinite(largest):
                substeps = MAX_SUBSTEPS_PER_STEP
            else:
                substeps = int(math.ceil(largest / MAX_SUBSTEP_INCREMENT))
                if substeps < 1:
                    substeps = 1
            micro_x = displacement_x / substeps
            micro_y = displacement_y / substeps

            for _ in range(substeps):
                x = _clamp_domain(x + micro_x)
                y = _clamp_domain(y + micro_y)
            path.append((x, y))

        return path
