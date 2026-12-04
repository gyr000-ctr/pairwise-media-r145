"""题面可测约束的独立复核测试（与题面自带 test_core.py 互补）。

test_core.py 是出题产线生成的 15 条冒烟用例，本文件不改动它；
这里把任务书里每条「可测」约束落成可复跑断言，数值对照一律在测试侧
用独立第二条路径计算（直接写解析公式、独立细网格数值积分、暴力网格
扫描、固定种子随机参数），不依赖实现内部的同名公式。

运行：cd sunsprite && python -m pytest tests -q
"""

import math
import random
import time

import pytest

import sunsprite
from sunsprite import (
    InvalidAngleError,
    InvalidDiameterError,
    InvalidHaloError,
    InvalidOcclusionError,
    SunSprite,
    SunSpriteError,
)

FIXTURE = SunSprite(0.01, 4.0)  # 与题面冒烟用例同一个构造参数


# ---------------------------------------------------------------------------
# 1. 角直径投影：disc_edge() 与解析边界 cos(diameter/2) 相差 <= 1e-9
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("diameter", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0])
def test_disc_edge_matches_analytic_cosine(diameter):
    sprite = SunSprite(diameter, 2.0)

    # 独立写出的解析投影式：角直径 D 的盘面半角为 D/2，
    # 而 brightness 的坐标是 cos(theta)，边界余弦即 cos(D/2)。
    analytic_edge = math.cos(diameter / 2.0)

    edge = sprite.disc_edge()
    assert isinstance(edge, float)
    assert abs(edge - analytic_edge) <= 1e-9

    # 第二条反算路径：把返回的余弦反解成角度，必须回到角半径 D/2。
    assert abs(math.acos(edge) - diameter / 2.0) <= 1e-9
    assert abs(sprite.disc_radius() - diameter / 2.0) <= 1e-12
    assert sprite.diameter == diameter


def test_disc_edge_is_the_actual_projection_threshold():
    diameter = 0.03
    halo = 0.7
    sprite = SunSprite(diameter, halo)
    edge = sprite.disc_edge()

    # 边界点按盘面处理，亮度为满盘 1.0。
    assert sprite.brightness(edge, 0.0) == 1.0

    # 余弦向下退一个浮点 ulp（角度向外），立即进入光晕分支且亮度 < 1。
    just_outside = math.nextafter(edge, -math.inf)
    assert just_outside < edge
    assert sprite.brightness(just_outside, 0.0) < 1.0


@pytest.mark.parametrize("diameter,halo", [(0.01, 4.0), (0.1, 0.5), (0.03, 1.0), (0.8, 2.0)])
def test_projection_classification_agrees_with_angular_diameter(diameter, halo):
    """暴力角度网格：theta <= D/2 必须是盘面（1.0），之外必须走光晕核。"""
    sprite = SunSprite(diameter, halo)
    disc_radius = diameter / 2.0
    for k in range(401):
        theta = math.pi * k / 400.0
        cos_angle = math.cos(theta)
        brightness = sprite.brightness(cos_angle, 0.0)
        if theta <= disc_radius:
            assert brightness == 1.0
        else:
            independent_halo = math.exp(-((theta / halo) ** 2))
            assert abs(brightness - independent_halo) <= 1e-12


# ---------------------------------------------------------------------------
# 2. 光晕衰减：单调（可测）且能量有限（独立数值积分对照解析值）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("halo", [0.05, 0.25, 1.0, 4.0, 10.0])
def test_halo_profile_monotone_and_bounded(halo):
    sprite = SunSprite(0.01, halo)
    # 0 .. 8H 的细网格；远端高斯下溢为 0，允许尾部相等。
    steps = 400
    radii = [8.0 * halo * i / steps for i in range(steps + 1)]
    values = [sprite.halo_profile(r) for r in radii]

    assert values[0] == 1.0
    assert all(isinstance(v, float) and math.isfinite(v) and 0.0 < v <= 1.0 for v in values)
    for left, right in zip(values, values[1:]):
        assert right <= left + 1e-15

    # 在核尚未下溢的区间（r <= 3H）必须严格递减。
    strict_cut = int(3.0 / 8.0 * steps)
    head = values[: strict_cut + 1]
    assert all(left > right for left, right in zip(head, head[1:]))


def test_halo_profile_fixture_grid_matches_smoke_calls():
    # 题面冒烟用例实际调用的两个点，以及一组整数半径。
    sprite = FIXTURE
    for r in (1.0, 2.0, 3.0, 5.0, 10.0):
        assert isinstance(sprite.halo_profile(float(r)), float)
    seq = [sprite.halo_profile(float(r)) for r in range(0, 21)]
    assert all(left >= right for left, right in zip(seq, seq[1:]))
    assert sprite.halo_profile(0.0) == 1.0
    # 衰减方向：半径越大，光晕值越小。
    assert sprite.halo_profile(1.0) > sprite.halo_profile(2.0)
    assert sprite.halo_profile(1.0) >= sprite.halo_profile(2.0)


@pytest.mark.parametrize("halo", [0.5, 2.0, 4.0])
def test_halo_energy_finite_and_matches_independent_quadrature(halo):
    sprite = SunSprite(0.01, halo)

    # 独立第二条路径：梯形法做二维角面积分
    #   E = ∫_0^R 2π r h(r) dr，R = 8H（8H 处高斯尾项 ~ e^-64）。
    n = 4000
    r_max = 8.0 * halo
    dr = r_max / n
    area_integral = 0.0
    l2_integral = 0.0
    for i in range(n + 1):
        r = i * dr
        h = sprite.halo_profile(r)
        weight = 0.5 if (i == 0 or i == n) else 1.0
        area_integral += weight * (2.0 * math.pi * r * h)
        l2_integral += weight * (2.0 * math.pi * r * h * h)
    energy = area_integral * dr
    l2_energy = l2_integral * dr

    analytic_energy = math.pi * halo * halo          # ∫ 2πr e^{-(r/H)^2} dr
    analytic_l2 = 0.5 * math.pi * halo * halo        # ∫ 2πr e^{-2(r/H)^2} dr

    assert math.isfinite(energy) and energy > 0.0
    assert math.isfinite(l2_energy) and l2_energy > 0.0
    assert abs(energy - analytic_energy) / analytic_energy < 1e-3
    assert abs(l2_energy - analytic_l2) / analytic_l2 < 1e-3

    # 朴素一维网格求和也必须是有限正数（最常见的“能量可测”口径）。
    grid_sum = sum(sprite.halo_profile(0.1 * i) for i in range(200))
    assert math.isfinite(grid_sum) and grid_sum > 0.0


def test_halo_energy_grows_with_halo_radius():
    energies = []
    for halo in (1.0, 2.0, 4.0):
        sprite = SunSprite(0.01, halo)
        n = 2000
        r_max = 8.0 * halo
        dr = r_max / n
        total = 0.0
        for i in range(n + 1):
            r = i * dr
            w = 0.5 if (i == 0 or i == n) else 1.0
            total += w * 2.0 * math.pi * r * sprite.halo_profile(r)
        energies.append(total * dr)
    assert energies[0] < energies[1] < energies[2]


def test_halo_monotone_across_random_configs():
    rng = random.Random(20261205)
    for _ in range(40):
        halo = rng.uniform(1e-3, 5.0)
        sprite = SunSprite(rng.uniform(1e-4, 1.0), halo)
        prev = None
        for k in range(101):
            r = 8.0 * halo * k / 100.0
            value = sprite.halo_profile(r)
            assert math.isfinite(value)
            if prev is not None:
                assert value <= prev + 1e-12
            prev = value


# ---------------------------------------------------------------------------
# 3. 遮挡淡出：比例提高亮度单调下降；完全遮挡精确为 0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cos_angle", [1.0, 0.99999, 0.9999, 0.95, 0.9, 0.0, -1.0])
def test_brightness_monotone_decreases_with_occlusion(cos_angle):
    sprite = FIXTURE
    occlusions = [i / 100.0 for i in range(101)]
    values = [sprite.brightness(cos_angle, o) for o in occlusions]

    assert all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)
    for left, right in zip(values, values[1:]):
        assert right <= left + 1e-15

    # 线性淡出关系：b(o) == b(0) * (1 - o)（独立重算右边）。
    base = sprite.brightness(cos_angle, 0.0)
    for o in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        assert abs(sprite.brightness(cos_angle, o) - base * (1.0 - o)) <= 1e-15

    # 完全遮挡必须严格等于 0.0，而不是接近 0。
    assert sprite.brightness(cos_angle, 1.0) == 0.0


def test_full_occlusion_is_exact_zero_everywhere():
    sprite = SunSprite(0.02, 1.5)
    for k in range(201):
        cos_angle = math.cos(math.pi * k / 200.0)
        assert sprite.brightness(cos_angle, 1.0) == 0.0


def test_occlusion_monotone_across_random_configs():
    rng = random.Random(424242)
    for _ in range(60):
        sprite = SunSprite(rng.uniform(1e-4, 1.0), rng.uniform(0.01, 10.0))
        cos_angle = rng.uniform(-1.0, 1.0)
        previous = None
        for k in range(21):
            occlusion = k / 20.0
            value = sprite.brightness(cos_angle, occlusion)
            assert 0.0 <= value <= 1.0
            if previous is not None:
                assert value <= previous + 1e-12
            previous = value
        assert sprite.brightness(cos_angle, 1.0) == 0.0


def test_determinism_and_no_mutation():
    sprite = SunSprite(0.01, 4.0)
    a = sprite.brightness(0.9, 0.5)
    b = sprite.brightness(0.9, 0.5)
    assert a == b
    assert sprite.brightness(1.0, 0.5) == sprite.brightness(1.0, 0.5)
    assert SunSprite(0.01, 4.0).brightness(0.9, 0.5) == a


# ---------------------------------------------------------------------------
# 4. 非法输入：角直径 / 晕半径 / 遮挡比 / 余弦坐标，报错可区分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0.0, -1.0, -0.01, float("nan"), float("inf"), -float("inf")])
def test_invalid_diameter_raises_distinct_error(bad):
    with pytest.raises(InvalidDiameterError):
        SunSprite(bad, 4.0)


@pytest.mark.parametrize("bad", [0.0, -2.0, float("nan"), float("inf")])
def test_invalid_halo_raises(bad):
    with pytest.raises(InvalidHaloError):
        SunSprite(0.01, bad)


@pytest.mark.parametrize("bad", [-0.01, -1.0, 1.0001, 1.5, float("nan"), float("inf")])
def test_invalid_occlusion_raises_distinct_error(bad):
    with pytest.raises(InvalidOcclusionError):
        FIXTURE.brightness(1.0, bad)


@pytest.mark.parametrize("bad_cos", [float("nan"), 1.5, -1.5, float("inf")])
def test_invalid_cos_angle_raises_value_error(bad_cos):
    with pytest.raises(InvalidAngleError):
        FIXTURE.brightness(bad_cos, 0.0)
    with pytest.raises(ValueError):  # 题面冒烟用例只要求 ValueError 口径
        FIXTURE.brightness(bad_cos, 0.0)


@pytest.mark.parametrize("value", ["0.01", None, [0.01], object()])
def test_non_numeric_diameter_rejected(value):
    with pytest.raises(InvalidDiameterError):
        SunSprite(value, 4.0)


def test_error_types_are_distinguishable_and_value_error_compatible():
    with pytest.raises(ValueError) as diameter_info:
        SunSprite(0.0, 4.0)
    with pytest.raises(ValueError) as occlusion_info:
        FIXTURE.brightness(1.0, 1.5)
    with pytest.raises(ValueError) as halo_info:
        SunSprite(0.01, 0.0)

    diameter_err = diameter_info.value
    occlusion_err = occlusion_info.value
    halo_err = halo_info.value

    # 三类非法参数是不同的异常类型，平台/复核可以分别捕获。
    assert type(diameter_err) is InvalidDiameterError
    assert type(occlusion_err) is InvalidOcclusionError
    assert type(halo_err) is InvalidHaloError
    assert type(diameter_err) is not type(occlusion_err)
    assert type(diameter_err) is not type(halo_err)
    assert type(occlusion_err) is not type(halo_err)

    # 共同基类与 ValueError 兼容（题面自带 _raises(..., ValueError) 依赖）。
    for err in (diameter_err, occlusion_err, halo_err):
        assert isinstance(err, SunSpriteError)
        assert isinstance(err, ValueError)

    # 错误信息自带参数名，不靠类型也能区分。
    assert "diameter" in str(diameter_err).lower()
    assert "occlusion" in str(occlusion_err).lower()
    assert "halo" in str(halo_err).lower()


def test_exception_classes_exported_from_package():
    assert sunsprite.SunSprite is SunSprite
    assert sunsprite.InvalidDiameterError is InvalidDiameterError
    assert sunsprite.InvalidOcclusionError is InvalidOcclusionError
    assert sunsprite.InvalidHaloError is InvalidHaloError
    assert sunsprite.InvalidAngleError is InvalidAngleError
    assert issubclass(InvalidDiameterError, ValueError)
    assert issubclass(InvalidOcclusionError, ValueError)


# ---------------------------------------------------------------------------
# 5. 性能：1 万次求值 <= 400 ms（确定性混合输入，覆盖盘面/光晕/遮挡）
# ---------------------------------------------------------------------------

def test_10000_evaluations_within_400ms():
    sprite = SunSprite(0.01, 4.0)
    cos_values = [math.cos(i * 1e-4) for i in range(10000)]
    occlusions = [(i % 10) / 9.0 for i in range(10000)]  # 含 0 与 1.0

    # 一次预热，排除首次调用的一次性开销。
    sprite.brightness(cos_values[0], occlusions[0])

    started = time.perf_counter()
    sink = 0.0
    for c, o in zip(cos_values, occlusions):
        sink += sprite.brightness(c, o)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert math.isfinite(sink)
    print(f"\n[perf] 10000 brightness evaluations: {elapsed_ms:.2f} ms (budget 400 ms)")
    assert elapsed_ms <= 400.0, f"10k evaluations took {elapsed_ms:.1f} ms > 400 ms"
