"""windfield 核心 API：多层噪声风场 + 散度修正 + 保守轨迹步进（仅标准库）。

实现要点
========

1. 多层噪声合成
   每个倍频层（octave）由若干个独立的解析正弦 Fourier 模态组成，波数随层数
   按 ``sqrt(2)`` 递增、振幅按 ``0.5**o`` 衰减；随机相位/方向由带固定种子的
   ``random.Random`` 生成，因此同参数构造的风场完全确定、可复现。

2. 散度修正（Helmholtz 分解）
   原始速度场 ``v_raw`` 一般有非零散度。对每个 Fourier 模态解析求解 Poisson
   方程 ``nabla**2 phi = div(v_raw)``（模态 ``C*cos(theta)`` 对应
   ``phi = -C/|k|**2 * cos(theta)``），再令 ``v = v_raw - grad(phi)``。
   修正后的场在解析意义下严格无散（``div(v) == 0``）。

3. 可测性
   - :meth:`WindField.divergence` 用四阶中心差分实测修正场散度，
     :meth:`WindField.analytic_divergence` 给出解析式（0.0），
     :meth:`WindField.correction_residual` 给出两者之差；
   - :meth:`WindField.raw_divergence` 给出未修正场的解析散度（显著非零），
     证明散度修正确实被执行；
   - :meth:`WindField.turbulence` 按 Parseval 能量定义湍流强度，每一层都
     贡献严格为正的能量，因此层数增加时单调递增；
   - :meth:`WindField.trace` 每步把位置夹紧（clamp）在定义域内，
     轨迹点永远不会越界。
"""

import math
import random

__all__ = [
    "WindField",
    "WindFieldError",
    "OctaveValueError",
    "ToleranceValueError",
    "PointValueError",
    "TimeValueError",
    "StepValueError",
]

_TWO_PI = 2.0 * math.pi
_MODES_PER_OCTAVE = 4
_BASE_AMPLITUDE = 0.5
_AMPLITUDE_DECAY = 0.5
# 波数阶梯：每层乘 sqrt(2)（每两层频率翻倍），兼顾多尺度特征与差分精度。
_WAVENUMBER_GROWTH = math.sqrt(2.0)
_EPS = math.ulp(1.0)


class WindFieldError(ValueError):
    """windfield 所有参数错误的基类（仍是 ``ValueError``）。"""


class OctaveValueError(WindFieldError):
    """非法层数（octaves）。"""


class ToleranceValueError(WindFieldError):
    """非法散度容差（tol）。"""


class PointValueError(WindFieldError):
    """非法采样点。"""


class TimeValueError(WindFieldError):
    """非法时间参数。"""


class StepValueError(WindFieldError):
    """非法轨迹步数。"""


def _is_real_number(value):
    """仅接受真正的 int/float（排除 bool 与 complex）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class WindField:
    """二维时变风场。

    参数
    ----
    octaves:
        噪声层数，必须为 ``>= 1`` 的整数。
    tol:
        散度容差，必须为正的有限实数；用于 :meth:`verify_divergence`
        判定实测散度与解析散度之差是否可接受。
    seed:
        噪声随机种子，固定默认值保证同参数风场可复现。
    bounds:
        轨迹步进的保守定义域 ``((xlo, ylo), (xhi, yhi))``。
    dt:
        轨迹步进的时间步长。
    """

    def __init__(self, octaves, tol, *, seed=20240607,
                 bounds=((0.0, 0.0), (1.0, 1.0)), dt=0.01):
        # ---- 非法层数与非法容差：不同异常类型，可区分 ----
        if isinstance(octaves, bool) or not isinstance(octaves, int) or octaves < 1:
            raise OctaveValueError(
                "octaves 必须为 >=1 的整数，收到 %r" % (octaves,))
        if (isinstance(tol, bool) or not _is_real_number(tol)
                or not math.isfinite(float(tol)) or float(tol) <= 0.0):
            raise ToleranceValueError(
                "tol 必须为正的有限实数，收到 %r" % (tol,))
        if not _is_real_number(dt) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise WindFieldError("dt 必须为正的有限实数，收到 %r" % (dt,))
        try:
            (xlo, ylo), (xhi, yhi) = bounds
        except (TypeError, ValueError) as exc:
            raise WindFieldError("bounds 必须为 ((lo_x, lo_y), (hi_x, hi_y))") from exc
        for name, value in (("xlo", xlo), ("ylo", ylo), ("xhi", xhi), ("yhi", yhi)):
            if not _is_real_number(value) or not math.isfinite(float(value)):
                raise WindFieldError("bounds.%s 必须为有限实数，收到 %r" % (name, value))
        if not (xlo < xhi and ylo < yhi):
            raise WindFieldError("bounds 必须严格满足 lo < hi")

        self._octaves = octaves
        self._tol = float(tol)
        self._dt = float(dt)
        self._bounds = ((float(xlo), float(ylo)), (float(xhi), float(yhi)))

        rng = random.Random(seed)
        # 每条模态存:
        #   原始场: kx, ky, w, pu, pv, au, av
        #   修正场系数（v = v_raw - grad(phi) 后）:
        #     u = cuu*sin(thu) + cuv*sin(thv)
        #     v = cvu*sin(thu) + cvv*sin(thv)
        self._modes = []
        energy = 0.0
        fifth_deriv_bound = 0.0
        speed_scale = 0.0
        for o in range(octaves):
            k_mag = _WAVENUMBER_GROWTH ** o
            amp = _BASE_AMPLITUDE * (_AMPLITUDE_DECAY ** o)
            for _ in range(_MODES_PER_OCTAVE):
                alpha = rng.uniform(0.0, _TWO_PI)
                kx = k_mag * math.cos(alpha)
                ky = k_mag * math.sin(alpha)
                omega = rng.uniform(0.5, 1.5)
                pu = rng.uniform(0.0, _TWO_PI)
                pv = rng.uniform(0.0, _TWO_PI)
                au = amp * rng.uniform(0.5, 1.0) * rng.choice((-1.0, 1.0))
                av = amp * rng.uniform(0.5, 1.0) * rng.choice((-1.0, 1.0))

                # ---- 解析 Poisson 求解后的无散投影系数 ----
                inv_k2 = 1.0 / (kx * kx + ky * ky)
                cuu = au * (1.0 - kx * kx * inv_k2)
                cuv = -av * ky * kx * inv_k2
                cvu = -au * kx * ky * inv_k2
                cvv = av * (1.0 - ky * ky * inv_k2)

                self._modes.append((kx, ky, omega, pu, pv, au, av,
                                    cuu, cuv, cvu, cvv))
                # Parseval 能量：sin^2 的时空均值为 1/2，交叉项均值为 0。
                energy += 0.5 * (cuu * cuu + cuv * cuv
                                 + cvu * cvu + cvv * cvv)
                # 速度尺度上界与五阶导数上界（用于四阶差分自适应步长）。
                # 投影不放大系数（|cuu|<=|au| 等），用原始振幅即可作上界。
                speed_scale += abs(au) + abs(av)
                fifth_deriv_bound += (abs(au) + abs(av)) * k_mag ** 5

        self._turbulence = math.sqrt(energy)
        # 四阶中心差分: f' ≈ [-f(x+2h)+8f(x+h)-8f(x-h)+f(x-2h)]/(12h)
        #   舍入误差上界 ~ 3*eps*V/h（两个偏导求和后的系数），
        #   截断误差上界 ~ h^4*B5/15，令两者相等求最优 h:
        #   h^5 = 45*eps*V / (4*B5)
        v_scale = max(speed_scale, _EPS)
        b5 = max(fifth_deriv_bound, _EPS)
        h5 = 11.25 * _EPS * v_scale / b5
        self._diff_h = min(1.0e-3, max(1.0e-8, h5 ** 0.2))

    # ------------------------------------------------------------------
    # 参数校验
    # ------------------------------------------------------------------
    @staticmethod
    def _check_point(p):
        if not isinstance(p, (tuple, list)) or len(p) != 2:
            raise PointValueError("采样点必须是长度为 2 的 (x, y)，收到 %r" % (p,))
        x, y = p
        if not _is_real_number(x) or not _is_real_number(y):
            raise PointValueError("采样点坐标必须为实数，收到 %r" % (p,))
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise PointValueError("采样点坐标必须有限（禁止 NaN/Inf），收到 %r" % (p,))
        return x, y

    @staticmethod
    def _check_time(t):
        if not _is_real_number(t) or not math.isfinite(float(t)):
            raise TimeValueError("时间 t 必须为有限实数，收到 %r" % (t,))
        return float(t)

    # ------------------------------------------------------------------
    # 风场采样
    # ------------------------------------------------------------------
    def sample_raw(self, p, t):
        """未做散度修正的原始多层噪声速度（用于对照修正效果）。"""
        x, y = self._check_point(p)
        t = self._check_time(t)
        u = 0.0
        v = 0.0
        for kx, ky, omega, pu, pv, au, av, *_ in self._modes:
            phase = kx * x + ky * y + omega * t
            u += au * math.sin(phase + pu)
            v += av * math.sin(phase + pv)
        return (u, v)

    def sample(self, p, t):
        """散度修正后的风场速度，返回 ``(vx, vy)`` 二元 float 元组。"""
        x, y = self._check_point(p)
        t = self._check_time(t)
        u = 0.0
        v = 0.0
        for kx, ky, omega, pu, pv, _au, _av, cuu, cuv, cvu, cvv in self._modes:
            base = kx * x + ky * y + omega * t
            su = math.sin(base + pu)
            sv = math.sin(base + pv)
            u += cuu * su + cuv * sv
            v += cvu * su + cvv * sv
        return (u, v)

    # ------------------------------------------------------------------
    # 散度
    # ------------------------------------------------------------------
    def raw_divergence(self, p, t):
        """原始场的解析散度（通常显著非零）。"""
        x, y = self._check_point(p)
        t = self._check_time(t)
        div = 0.0
        for kx, ky, omega, pu, pv, au, av, *_ in self._modes:
            base = kx * x + ky * y + omega * t
            div += au * kx * math.cos(base + pu)
            div += av * ky * math.cos(base + pv)
        return div

    def analytic_divergence(self, p, t):
        """修正场的解析散度：由 Helmholtz 投影构造，恒为 0.0。"""
        self._check_point(p)
        self._check_time(t)
        return 0.0

    def divergence(self, p, t):
        """四阶中心差分实测修正场散度 ``du/dx + dv/dy``。

        采用五点四阶格式
        ``f'(x) ≈ [-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)] / (12h)``，
        步长 ``h`` 由模态的五阶导数上界自适应确定，使截断误差与
        浮点舍入误差平衡，保证实测值与解析式（0）之差有可验证的小上界。
        """
        x, y = self._check_point(p)
        t = self._check_time(t)
        h = self._diff_h
        h2 = 2.0 * h
        u_xp, _ = self.sample((x + h, y), t)
        u_xm, _ = self.sample((x - h, y), t)
        u_x2p, _ = self.sample((x + h2, y), t)
        u_x2m, _ = self.sample((x - h2, y), t)
        _, v_yp = self.sample((x, y + h), t)
        _, v_ym = self.sample((x, y - h), t)
        _, v_y2p = self.sample((x, y + h2), t)
        _, v_y2m = self.sample((x, y - h2), t)
        inv = 1.0 / (12.0 * h)
        du_dx = (-u_x2p + 8.0 * u_xp - 8.0 * u_xm + u_x2m) * inv
        dv_dy = (-v_y2p + 8.0 * v_yp - 8.0 * v_ym + v_y2m) * inv
        return du_dx + dv_dy

    def correction_residual(self, p, t):
        """实测散度与解析散度之差的绝对值。"""
        return abs(self.divergence(p, t) - self.analytic_divergence(p, t))

    def verify_divergence(self, p, t):
        """残差是否满足构造时给定的散度容差 ``tol``。"""
        return self.correction_residual(p, t) <= self._tol

    # ------------------------------------------------------------------
    # 湍流强度
    # ------------------------------------------------------------------
    def turbulence(self):
        """湍流强度（修正场动能均方根，按 Parseval 由模态系数解析得到）。

        每个噪声层都贡献严格为正的能量，因此层数增加时该值严格单调递增。
        """
        return self._turbulence

    def octaves(self):
        """返回噪声层数。"""
        return self._octaves

    def tolerance(self):
        """返回散度容差。"""
        return self._tol

    # ------------------------------------------------------------------
    # 保守轨迹步进
    # ------------------------------------------------------------------
    def trace(self, p0, steps):
        """从 ``p0`` 出发积分 ``steps`` 步，返回轨迹点列表（含起点，长 steps+1）。

        采用半拉格朗日式保守步进：每个候选位置都被夹紧在定义域
        ``bounds`` 内，因此无论风速多大，轨迹都不会越界。
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise StepValueError("steps 必须为 >=0 的整数，收到 %r" % (steps,))
        x, y = self._check_point(p0)
        (xlo, ylo), (xhi, yhi) = self._bounds
        if not (xlo <= x <= xhi and ylo <= y <= yhi):
            raise PointValueError("轨迹起点 %r 不在定义域 %r 内" % (p0, self._bounds))

        path = [(x, y)]
        dt = self._dt
        for i in range(steps):
            vx, vy = self.sample((x, y), i * dt)
            x = min(xhi, max(xlo, x + dt * vx))
            y = min(yhi, max(ylo, y + dt * vy))
            path.append((x, y))
        return path
