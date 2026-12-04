"""题面硬约束的独立验收测试（在 tests/test_core.py 的 15 个冒烟用例之外补充）。

所有参照路径都在本文件内用标准库独立书写，不调用实现里的同名公式：

* :func:`_analytic_hits` 独立求解每条视线与各层平面的解析交点；
* :func:`_brute_force_transmittance` 用逐样本矩形累加密度做暴力积分；
* :func:`_slab_span` 独立求视线在 ``t >= 0`` 上与云层区间相交的弧长。

被测包本身只使用 Python 标准库。
"""

import math
import random
import time

import pytest

import cloudplane
from cloudplane import (
    CloudPlane,
    InvalidHeightError,
    InvalidRayError,
    InvalidStepsError,
)


# ---------------------------------------------------------------------------
# 独立参照（第二条代码路径，刻意不复用 core 的实现）
# ---------------------------------------------------------------------------
def _analytic_hits(heights, ray):
    """独立解析求交：返回按 t 升序的前向交点三维点列表。"""
    o, d = ray
    dy = d[1]
    if dy == 0.0:
        return []
    out = []
    for h in sorted(heights):
        t = (h - o[1]) / dy
        if t >= 0.0:
            out.append((t, (o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2])))
    out.sort(key=lambda item: item[0])
    return [p for _, p in out]


def _slab_span(heights, ray):
    """独立求 (线段起点 t, 线段终点 t, 单位方向长度)，无厚度时返回 None。"""
    o, d = ray
    dy = d[1]
    hs = sorted(heights)
    if dy == 0.0 or hs[0] == hs[-1]:
        return None
    ta = (hs[0] - o[1]) / dy
    tb = (hs[-1] - o[1]) / dy
    if ta > tb:
        ta, tb = tb, ta
    start = max(ta, 0.0)
    if tb <= start:
        return None
    return start, tb, math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)


def _brute_force_transmittance(heights, ray, samples):
    """逐样本矩形累加密度再做 exp(-τ) 的暴力参照。"""
    span = _slab_span(heights, ray)
    if span is None:
        return 1.0
    start, end, speed = span
    o, d = ray
    density = float(len(heights))
    dt = (end - start) / samples
    tau = 0.0
    for i in range(samples):
        t = start + (i + 0.5) * dt
        tau += density * dt * speed
    return math.exp(-tau)


def _lcg(seed):
    state = seed & 0xFFFFFFFF

    def rnd():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 0xFFFFFFFF

    return rnd


RAY = ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
OBLIQUE = ((0.3, -0.5, -0.2), (0.6, 0.8, 0.0))


# ------------------------------------------------------------ 交点 vs 解析
@pytest.mark.parametrize("heights", [[1.0], [1.0, 2.0], [1.0, 2.0, 3.0],
                                     [0.0, 2.5, 4.0], [3.0, 1.0, 2.0]])
def test_hits_match_analytic_intersection(heights):
    c = CloudPlane(heights, 16)
    for ray in (RAY, OBLIQUE, ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0))):
        got = c.hits(ray)
        want = _analytic_hits(heights, ray)
        assert len(got) == len(want)
        for p, q in zip(got, want):
            assert all(abs(p[k] - q[k]) <= 1e-9 for k in range(3))


def test_hits_match_analytic_random_rays():
    rnd = _lcg(99)
    for _ in range(300):
        heights = [rnd() * 4.0 for _ in range(int(rnd() * 4) + 1)]
        o = (rnd() * 6 - 3, rnd() * 6 - 3, rnd() * 6 - 3)
        d = (rnd() * 4 - 2, rnd() * 4 - 2, rnd() * 4 - 2)
        if abs(d[1]) < 1e-3 or d == (0.0, 0.0, 0.0):
            continue
        c = CloudPlane(heights, 16)
        got = c.hits((o, d))
        want = _analytic_hits(heights, (o, d))
        assert len(got) == len(want)
        for p, q in zip(got, want):
            assert all(abs(p[k] - q[k]) <= 1e-9 for k in range(3))


def test_hits_forward_only_and_origin_counted():
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    assert c.hits(((0.0, 0.0, 0.0), (0.0, -1.0, 0.0))) == []
    assert c.hits(((0.0, 1.0, 0.0), (0.0, 1.0, 0.0)))[0] == (0.0, 1.0, 0.0)
    assert c.hits(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))) == []  # 与平面平行


# ---------------------------------------------------- 密度积分 vs 暴力累加
@pytest.mark.parametrize("samples", [16, 64, 257, 1024, 4096])
@pytest.mark.parametrize("heights", [[1.0, 2.0, 3.0], [0.5, 1.5, 4.0]])
def test_transmittance_matches_brute_force(heights, samples):
    c = CloudPlane(heights, 16)
    for ray in (RAY, OBLIQUE,
                ((0.0, 1.5, 0.0), (0.0, 1.0, 0.0)),
                ((0.0, 4.0, 0.0), (0.0, -1.0, 0.0))):
        got = c.transmittance(ray)
        want = _brute_force_transmittance(heights, ray, samples)
        assert abs(got - want) <= 1e-9


def test_transmittance_matches_brute_force_random():
    rnd = _lcg(7)
    for _ in range(200):
        heights = [rnd() * 4.0 for _ in range(int(rnd() * 4) + 1)]
        o = (rnd() * 4 - 2, rnd() * 8 - 2, rnd() * 4 - 2)
        d = (rnd() * 2 - 1, rnd() * 2 + 0.2, rnd() * 2 - 1)
        c = CloudPlane(heights, 16)
        got = c.transmittance((o, d))
        want = _brute_force_transmittance(heights, (o, d), 1024)
        assert abs(got - want) <= 1e-9


def test_transmittance_analytic_formula():
    for heights in ([1.0], [1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 5.0]):
        c = CloudPlane(heights, 16)
        span = max(heights) - min(heights)
        assert abs(c.transmittance(RAY) - math.exp(-len(heights) * span)) <= 1e-12
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    length = (3.0 - 1.0) / 0.8
    assert abs(c.transmittance(OBLIQUE) - math.exp(-3.0 * length)) <= 1e-12


def test_steps_do_not_change_analytic_integral():
    for steps in (1, 16, 10 ** 6):
        assert CloudPlane([1.0, 2.0, 3.0], steps).transmittance(RAY) == \
            pytest.approx(math.exp(-3.0 * 2.0), abs=1e-12)


# ------------------------------------------------- 层数增加时透射率单调降
def test_transmittance_strictly_decreases_with_more_layers():
    series = [[1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0],
              [1.0, 2.0, 3.0, 4.0, 5.0]]
    vals = [CloudPlane(h, 16).transmittance(RAY) for h in series]
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))


def test_inserting_layer_inside_span_decreases_transmittance():
    assert CloudPlane([1.0, 2.0, 3.0], 16).transmittance(RAY) < \
        CloudPlane([1.0, 3.0], 16).transmittance(RAY)
    assert CloudPlane([1.0, 2.0, 2.0, 3.0], 16).transmittance(RAY) < \
        CloudPlane([1.0, 2.0, 3.0], 16).transmittance(RAY)


def test_transmittance_monotone_random_insertions():
    rnd = _lcg(31)
    for _ in range(200):
        hs = [rnd() * 3.0 + 0.5 for _ in range(3)]
        hs2 = hs + [rnd() * 3.0 + 0.5]
        o = (rnd() * 4 - 2, rnd() * 5 - 3, rnd() * 4 - 2)
        d = (rnd() * 2 - 1, rnd() * 2 + 0.3, rnd() * 2 - 1)
        t1 = CloudPlane(hs, 16).transmittance((o, d))
        t2 = CloudPlane(hs2, 16).transmittance((o, d))
        if max(hs2) - min(hs2) >= max(hs) - min(hs) - 1e-15:
            assert t2 < t1


# ----------------------------------------------------- 密度为 0 -> 透射率 1
def test_density_zero_gives_exact_unit_transmittance():
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    cases = [
        ((0.0, -5.0, 0.0), (0.0, -1.0, 0.0)),  # 远离云层且背向
        ((0.0, -5.0, 0.0), (1.0, 0.0, 0.0)),   # 平行且位于区间外
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),    # 平行且位于区间外（高度 0）
        ((0.0, 4.0, 0.0), (0.0, 1.0, 0.0)),    # 背向云层
    ]
    for ray in cases:
        assert c.transmittance(ray) == 1.0
    assert CloudPlane([2.0], 16).transmittance(RAY) == 1.0  # 单层零厚度
    assert CloudPlane([2.0, 2.0], 16).transmittance(RAY) == 1.0
    assert c.density(-1.0) == 0.0
    assert c.density(0.5) == 0.0
    assert c.density(4.0) == 0.0


def test_density_inside_and_type():
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    for h in (1.0, 2.0, 3.0):
        assert isinstance(c.density(h), float)
        assert c.density(h) > 0.0
    # 三维点按 Y 分量查询
    assert c.density((0.0, 2.0, 0.0)) == c.density(2.0)


# ------------------------------------------------------------- 性能预算
def test_10k_rays_under_800ms():
    rnd = _lcg(5)
    rays = []
    for _ in range(10000):
        o = (rnd() * 4 - 2, rnd() * 7 - 2, rnd() * 4 - 2)
        d = (rnd() * 2 - 1, rnd() * 4 - 2, rnd() * 2 - 1)
        rays.append((o, d))
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        sink = 0.0
        for ray in rays:
            sink += len(c.hits(ray))
            sink += c.transmittance(ray)
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    assert best < 800.0, best


# ------------------------------------------------------- 非法输入可区分报错
def test_invalid_heights_vs_steps_are_distinct():
    for bad in ([], [1.0, float("nan")], [1.0, -2.0], [1.0, float("inf")], None):
        with pytest.raises(InvalidHeightError):
            CloudPlane(bad, 16)
    for bad in (0, -3, 1.5, True, "16", None, float("nan")):
        with pytest.raises(InvalidStepsError):
            CloudPlane([1.0], bad)
    assert issubclass(InvalidHeightError, ValueError)
    assert issubclass(InvalidStepsError, ValueError)
    assert InvalidHeightError is not InvalidStepsError
    assert str(_error(lambda: CloudPlane([], 16))) != \
        str(_error(lambda: CloudPlane([1.0], 0)))


def test_invalid_ray_is_separate_error():
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    for bad in (((0.0, 0.0), (0.0, 1.0, 0.0)),
                ((0.0, 0.0, 0.0), (0.0, 1.0)),
                ((float("nan"), 0.0, 0.0), (0.0, 1.0, 0.0)),
                ((0.0, 0.0, 0.0), (0.0, float("inf"), 0.0)),
                ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                ((0.0, 0.0, 0.0),)):
        with pytest.raises(InvalidRayError):
            c.hits(bad)
        with pytest.raises(InvalidRayError):
            c.transmittance(bad)
    assert issubclass(InvalidRayError, ValueError)
    assert InvalidRayError is not InvalidHeightError
    assert InvalidRayError is not InvalidStepsError


def _error(fn):
    try:
        fn()
    except ValueError as exc:
        return exc
    raise AssertionError("expected ValueError")


# --------------------------------------------------------------- 确定性等
def test_deterministic_and_input_order_invariant():
    a = CloudPlane([1.0, 2.0, 3.0], 16).transmittance(RAY)
    b = CloudPlane([3.0, 1.0, 2.0], 16).transmittance(RAY)
    assert a == b
    assert CloudPlane([1.0, 2.0, 3.0], 16).hits(RAY) == \
        CloudPlane([1.0, 2.0, 3.0], 16).hits(RAY)


def test_does_not_mutate_inputs():
    heights = [1.0, 2.0, 3.0]
    origin = [0.0, 0.0, 0.0]
    direction = [0.0, 1.0, 0.0]
    c = CloudPlane(heights, 16)
    c.hits((origin, direction))
    c.transmittance((origin, direction))
    assert heights == [1.0, 2.0, 3.0]
    assert origin == [0.0, 0.0, 0.0]
    assert direction == [0.0, 1.0, 0.0]


def test_transmittance_range_and_type():
    c = CloudPlane([1.0, 2.0, 3.0], 16)
    for ray in (RAY, OBLIQUE, ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))):
        value = c.transmittance(ray)
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0
