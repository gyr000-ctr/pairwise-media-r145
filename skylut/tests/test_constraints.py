"""skylut 深层约束回归测试（题面七条硬约束的可测核对）。

与题面自带的 test_core.py（15 个冒烟用例，保持原样）互补：
本文件用独立重算的参照路径核对数值性质，而不是调用实现内部方法自证。
运行：cd skylut && python -m pytest tests -q
"""

import ast
import math
import os
import random
import sys
import time

import pytest

import skylut
from skylut import (
    CHANNELS,
    ELEV_MAX,
    ELEV_MIN,
    TWO_PI,
    InvalidElevationError,
    InvalidBitDepthError,
    InvalidLutSizeError,
    InvalidWeightError,
    SkyLut,
    SkyLutBlend,
    azimuth_grid,
    elevation_grid,
    elevation_warp,
    quantization_bound,
    sky_analytic,
)

# 固定种子，保证数值核对可复现。
_RNG = random.Random(20261205)


def _query_points(n_random=700):
    """一组覆盖全域的确定性查询点：随机点 + 半错位结构化网格。"""
    points = [
        (_RNG.random() * ELEV_MAX, _RNG.random() * TWO_PI)
        for _ in range(n_random)
    ]
    for ie in range(48):
        e = ELEV_MAX * (ie + 0.5) / 48.0
        for ia in range(96):
            a = TWO_PI * (ia + 0.37) / 96.0
            points.append((e, a))
    return points


QUERIES = _query_points()


# ---------------------------------------------------------------------------
# 1. 基本结构：(仰角, 方位) 二维 LUT、size、bake 形状、返回类型与隔离性
# ---------------------------------------------------------------------------

def test_size_matches_constructor_and_tuple():
    lut = SkyLut(32, 16)
    assert lut.size() == (32, 16)
    assert isinstance(lut.size(), tuple)
    assert lut.w == 32 and lut.h == 16
    assert lut.shape() == (16, 32, CHANNELS)


def test_sample_returns_fresh_float_list():
    lut = SkyLut(32, 16)
    value = lut.sample(0.3, 0.3)
    assert isinstance(value, list)
    assert len(value) == CHANNELS
    assert all(isinstance(x, float) for x in value)
    # 每次返回新列表，调用方改写不影响 LUT。
    value[0] = -1.0
    assert lut.sample(0.3, 0.3)[0] != -1.0


def test_bake_is_nested_copy_of_shape_h_w_c():
    lut = SkyLut(12, 8)
    baked = lut.bake()
    assert isinstance(baked, list)
    assert len(baked) == 8                 # h = 仰角行
    assert all(len(row) == 12 for row in baked)   # w = 方位列
    assert all(len(cell) == 3 for row in baked for cell in row)
    assert all(isinstance(x, float) for row in baked for cell in row for x in cell)
    # bake 是深拷贝：篡改导出结果不影响后续查表。
    baked[0][0][0] = 12345.0
    assert lut.sample(ELEV_MIN, 0.0)[0] != 12345.0


def test_deterministic_across_instances_and_calls():
    a = SkyLut(32, 16)
    b = SkyLut(32, 16)
    for e, az in [(0.2, 0.2), (0.5, 1.0), (1.2, 5.1), (0.0, 6.5)]:
        assert a.sample(e, az) == b.sample(e, az)
        assert a.sample(e, az) == a.sample(e, az)


# ---------------------------------------------------------------------------
# 2. 仰角非均匀采样（天顶加密）+ 区间端点与解析式 ≤ 1e-12
# ---------------------------------------------------------------------------

def test_elevation_grid_nonuniform_and_zenith_densified():
    h = 24
    power = 1.8
    grid = SkyLut(8, h, elev_power=power).elevations()

    assert len(grid) == h
    assert all(grid[i] < grid[i + 1] for i in range(h - 1))  # 严格升序
    diffs = [grid[i + 1] - grid[i] for i in range(h - 1)]
    assert all(d > 0.0 for d in diffs)
    # 非均匀：间隔不全相等。
    assert len({round(d, 12) for d in diffs}) > 1
    # 天顶加密：最靠天顶的区间最窄，且间隔向 天顶 单调不增。
    assert diffs[-1] < diffs[0]
    assert all(diffs[i] > diffs[i + 1] for i in range(len(diffs) - 1))


def test_elevation_endpoints_match_analytic_domain_within_1e12():
    for h in (2, 3, 16, 24, 64):
        grid = elevation_grid(h, 1.8)
        assert abs(grid[0] - ELEV_MIN) <= 1e-12
        assert abs(grid[-1] - ELEV_MAX) <= 1e-12
        # 解析 warp 自身的端点。
        assert abs(elevation_warp(0.0, 1.8) - ELEV_MIN) <= 1e-12
        assert abs(elevation_warp(1.0, 1.8) - ELEV_MAX) <= 1e-12


def test_elevation_nodes_match_independent_formula():
    """用测试内独立重写的 warp 公式逐点核对（不走实现的 grid 函数）。"""
    h, p = 17, 2.1
    grid = SkyLut(4, h, elev_power=p).elevations()
    for i, e in enumerate(grid):
        u = i / (h - 1)
        expected = ELEV_MAX * (1.0 - (1.0 - u) ** p)
        if i == 0:
            expected = ELEV_MIN
        if i == h - 1:
            expected = ELEV_MAX
        assert abs(e - expected) <= 1e-12


def test_azimuth_grid_uniform_periodic():
    w = 32
    grid = azimuth_grid(w)
    assert len(grid) == w
    step = TWO_PI / w
    for j, a in enumerate(grid):
        assert abs(a - j * step) <= 1e-15
    assert grid[0] == 0.0
    assert grid[-1] < TWO_PI


# ---------------------------------------------------------------------------
# 3. 双线性插值 + 查表 vs 逐点解析 ≤ 1e-6
# ---------------------------------------------------------------------------

def _independent_bilinear(lut, e, a):
    """测试内独立实现的二维双线性参照（显式四角权重 + 环绕列）。"""
    es = lut.elevations()
    az = lut.azimuths()
    w, h = lut.w, lut.h
    # 方位环绕定位
    an = a % TWO_PI
    fa = an / (TWO_PI / w)
    j = int(math.floor(fa))
    if j >= w:
        j = w - 1
    if j < 0:
        j = 0
    ta = fa - j
    j1 = (j + 1) % w
    # 非均匀仰角区间
    i = 0
    while i < h - 2 and es[i + 1] < e:
        i += 1
    te = (e - es[i]) / (es[i + 1] - es[i])
    table = lut.bake()
    out = []
    for c in range(CHANNELS):
        top = table[i][j][c] * (1 - ta) + table[i][j1][c] * ta
        bot = table[i + 1][j][c] * (1 - ta) + table[i + 1][j1][c] * ta
        out.append(top * (1 - te) + bot * te)
    return out


def test_bilinear_matches_independent_reference():
    lut = SkyLut(32, 16)
    worst = 0.0
    for e, a in QUERIES[:1200]:
        mine = lut.sample(e, a)
        ref = _independent_bilinear(lut, e, a)
        worst = max(worst, max(abs(mine[c] - ref[c]) for c in range(CHANNELS)))
    # 两条独立插值路径只应有浮点级差异。
    assert worst <= 1e-12, f"双线性实现与独立参照最大差异 {worst}"


def test_lut_lookup_matches_pointwise_analytic_within_1e6():
    # 1e-6 是“LUT 逼近解析”的精度指标，需要足够密的网格；
    # 该平滑模型在 w=2048 方位分辨率下实测最大偏差约 2e-7（见运行输出）。
    lut = SkyLut(2048, 32)
    worst = 0.0
    worst_point = None
    for e, a in QUERIES:
        got = lut.sample(e, a)
        ref = sky_analytic(e, a)
        for c in range(CHANNELS):
            d = abs(got[c] - ref[c])
            if d > worst:
                worst = d
                worst_point = (e, a, c)
    print(f"\n[analytic] SkyLut(2048,32) max lookup-vs-analytic error = {worst:.3e} at {worst_point}")
    assert worst <= 1e-6, f"查表与逐点解析最大偏差 {worst} > 1e-6 at {worst_point}"


def test_grid_nodes_match_analytic_to_float_roundoff():
    lut = SkyLut(32, 16)
    worst = 0.0
    for e in lut.elevations():
        for a in lut.azimuths():
            got = lut.sample(e, a)
            ref = sky_analytic(e, a)
            worst = max(worst, max(abs(got[c] - ref[c]) for c in range(CHANNELS)))
    assert worst <= 1e-12


def test_error_monotonically_decreases_with_resolution():
    sizes = [(64, 16), (128, 16), (512, 16), (2048, 16)]
    errors = []
    for w, h in sizes:
        lut = SkyLut(w, h)
        worst = 0.0
        for e, a in QUERIES[:1500]:
            got = lut.sample(e, a)
            ref = sky_analytic(e, a)
            worst = max(worst, max(abs(got[c] - ref[c]) for c in range(CHANNELS)))
        errors.append(worst)
    print("\n[convergence] errors by size:",
          [f"{w}x{h}:{e:.2e}" for (w, h), e in zip(sizes, errors)])
    for prev, cur in zip(errors, errors[1:]):
        assert cur < prev, f"分辨率提高误差未单调下降: {errors}"


# ---------------------------------------------------------------------------
# 4. 方位边界环绕（可测：接缝连续 + 与钳制行为可区分）
# ---------------------------------------------------------------------------

def test_azimuth_zero_and_two_pi_exact_equal():
    lut = SkyLut(32, 16)
    for e in (0.0, 0.2, 0.5, 1.1, ELEV_MAX):
        assert lut.sample(e, 0.0) == lut.sample(e, TWO_PI)


def test_azimuth_periodicity_tight():
    lut = SkyLut(32, 16)
    phases = [0.1, 0.3, 1.0, 2.35, 5.0, 6.5, -0.3, -1.7]
    for e in (0.1, 0.8, 1.4):
        for a in phases:
            d = max(
                abs(lut.sample(e, a)[c] - lut.sample(e, a + TWO_PI)[c])
                for c in range(CHANNELS)
            )
            assert d <= 1e-12, (e, a, d)


def test_azimuth_wrap_differs_from_clamp_at_seam():
    """负方位应环绕到 2pi 附近，而不是钳到 0 列；两者结果必须可区分。"""
    lut = SkyLut(32, 16)
    e = 0.8
    wrapped = lut.sample(e, -0.05)
    seam = lut.sample(e, TWO_PI - 0.05)
    clamped_to_zero = lut.sample(e, 0.0)
    # 环绕两侧（-0.05 与 2pi-0.05）一致。
    assert max(abs(wrapped[c] - seam[c]) for c in range(CHANNELS)) <= 1e-12
    # 与“钳到方位下界 0”的结果有显著差异（模型在接缝附近有真实方位变化）。
    gap = max(abs(wrapped[c] - clamped_to_zero[c]) for c in range(CHANNELS))
    print(f"\n[wrap] wrap-vs-clamp seam gap = {gap:.3e}")
    assert gap > 1e-4


def test_finite_out_of_range_elevation_is_clamped_not_raised():
    lut = SkyLut(32, 16)
    assert isinstance(lut.sample(-9.0, 0.0), list)
    assert lut.sample(-9.0, 0.0) == lut.sample(ELEV_MIN, 0.0)
    assert lut.sample(99.0, 0.0) == lut.sample(ELEV_MAX, 0.0)
    # 越界仰角仍给出合法通道值。
    value = lut.sample(-1.0, 1.0)
    assert all(0.0 <= x <= 1.5 for x in value)


# ---------------------------------------------------------------------------
# 5. 量化位深 + 量化误差上界（可测）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [1, 2, 4, 8, 12, 16])
def test_quantization_step_and_bound_formula(bits):
    q = SkyLut(16, 8, bits=bits)
    info = q.quant_info()
    levels = (1 << bits) - 1
    assert info["quantized"] is True
    assert info["bits"] == bits
    assert abs(info["step"] - 1.0 / levels) <= 1e-12
    assert abs(info["bound"] - 0.5 / levels) <= 1e-12
    assert abs(q.quantization_error_bound() - quantization_bound(bits)) <= 1e-12
    # 位深越大上界越小。
    if bits > 1:
        assert quantization_bound(bits) < quantization_bound(bits - 1)


def test_quantized_codes_are_valid_integers():
    bits = 8
    q = SkyLut(16, 8, bits=bits)
    codes = q.codes()
    assert len(codes) == 8 and len(codes[0]) == 16
    top = (1 << bits) - 1
    for i in range(8):
        for j in range(16):
            for c in range(CHANNELS):
                code = codes[i][j][c]
                assert isinstance(code, int)
                assert 0 <= code <= top
    # 烘焙出的反量化表项恰好是量化级的整数倍。
    baked = q.bake()
    step = 1.0 / top
    for i in range(8):
        for j in range(16):
            for c in range(CHANNELS):
                k = round(baked[i][j][c] / step)
                assert abs(baked[i][j][c] - k * step) <= 1e-12


def test_quantization_error_never_exceeds_reported_bound():
    fine = SkyLut(512, 32)
    for bits in (4, 8, 12):
        q = SkyLut(512, 32, bits=bits)
        bound = q.quantization_error_bound()
        observed = 0.0
        for e, a in QUERIES[:1600]:
            qv = q.sample(e, a)
            fv = fine.sample(e, a)
            for c in range(CHANNELS):
                observed = max(observed, abs(qv[c] - fv[c]))
        print(f"\n[quant] bits={bits} bound={bound:.3e} observed_max={observed:.3e}")
        # 凸组合传播节点舍入上界；留 1e-12 浮点余量。
        assert observed <= bound + 1e-12


def test_quantization_error_shrinks_with_bit_depth():
    base = SkyLut(256, 16)
    observed = {}
    for bits in (4, 8, 12):
        q = SkyLut(256, 16, bits=bits)
        worst = 0.0
        for e, a in QUERIES[:800]:
            worst = max(
                worst,
                max(abs(q.sample(e, a)[c] - base.sample(e, a)[c]) for c in range(CHANNELS)),
            )
        observed[bits] = worst
    assert observed[8] < observed[4]
    assert observed[12] < observed[8]


def test_quantize_method_returns_independent_quantized_lut():
    lut = SkyLut(32, 16)
    q = lut.quantize(8)
    assert isinstance(q, SkyLut)
    assert q is not lut
    assert q.size() == (32, 16)
    assert q.bits == 8
    assert abs(q.quantization_error_bound() - 1.0 / 510.0) <= 1e-12
    # 未量化实例查询不受影响。
    assert lut.bits is None
    assert lut.quantization_error_bound() == 0.0
    with pytest.raises(InvalidBitDepthError):
        lut.codes()


# ---------------------------------------------------------------------------
# 6. 多 LUT 按权重混合，权重和为 1（≤1e-12）
# ---------------------------------------------------------------------------

def test_blend_weights_sum_to_one():
    l1 = SkyLut(64, 16, sun_azimuth=1.0)
    l2 = SkyLut(64, 16, sun_azimuth=4.0)
    blend = SkyLutBlend([l1, l2], [0.3, 0.7])
    assert abs(sum(blend.weights) - 1.0) <= 1e-12
    assert abs(blend.weight_sum() - 1.0) <= 1e-12
    assert list(blend.weights) == pytest.approx([0.3, 0.7])


def test_blend_matches_independent_weighted_sum():
    l1 = SkyLut(64, 16, sun_azimuth=1.0)
    l2 = SkyLut(128, 32, sun_azimuth=4.0)   # 不同分辨率/网格也能混合
    weights = [0.25, 0.75]
    blend = SkyLutBlend([l1, l2], weights)
    worst = 0.0
    for e, a in QUERIES[:600]:
        got = blend.sample(e, a)
        v1 = l1.sample(e, a)
        v2 = l2.sample(e, a)
        for c in range(CHANNELS):
            expected = weights[0] * v1[c] + weights[1] * v2[c]
            worst = max(worst, abs(got[c] - expected))
    assert worst <= 1e-12


def test_blend_equal_weights_default_and_three_luts():
    luts = [SkyLut(32, 16, sun_azimuth=az) for az in (0.5, 2.0, 4.0)]
    blend = SkyLutBlend(luts)  # 默认等权
    assert len(blend.weights) == 3
    assert all(abs(w - 1.0 / 3.0) <= 1e-16 for w in blend.weights)
    assert abs(blend.weight_sum() - 1.0) <= 1e-12
    e, a = 0.6, 1.2
    got = blend.sample(e, a)
    expected = [sum(lut.sample(e, a)[c] for lut in luts) / 3.0 for c in range(CHANNELS)]
    assert max(abs(got[c] - expected[c]) for c in range(CHANNELS)) <= 1e-12
    # 函数式入口与别名可用。
    assert skylut.blend_skyluts(luts).sample(e, a) == blend.sample(e, a)
    assert skylut.blend_luts(luts, [1 / 3, 1 / 3, 1 / 3]).weight_sum() == pytest.approx(1.0, abs=1e-12)


def test_blend_accepts_quantized_and_mixed_luts():
    plain = SkyLut(64, 16)
    quantized = SkyLut(64, 16, bits=8)
    blend = SkyLutBlend([plain, quantized], [0.5, 0.5])
    value = blend.sample(0.4, 2.0)
    assert isinstance(value, list) and all(isinstance(x, float) for x in value)


@pytest.mark.parametrize("luts,weights", [
    ([], None),
    ([SkyLut(4, 4)], [0.5, 0.5]),          # 权重数量不匹配
    ([SkyLut(4, 4), SkyLut(4, 4)], [-0.2, 1.2]),   # 负权重
    ([SkyLut(4, 4), SkyLut(4, 4)], [0.0, 0.0]),      # 和为 0
    ([SkyLut(4, 4), SkyLut(4, 4)], [float("nan"), 1.0]),
    ([SkyLut(4, 4), SkyLut(4, 4)], [1.0, float("inf")]),
])
def test_blend_invalid_weights_raise_distinguishable(luts, weights):
    with pytest.raises(InvalidWeightError):
        SkyLutBlend(luts, weights)
    assert issubclass(InvalidWeightError, ValueError)


def test_blend_rejects_non_lut_items():
    with pytest.raises(InvalidWeightError):
        SkyLutBlend([object()], [1.0])


# ---------------------------------------------------------------------------
# 7. 性能：1 万次查表 ≤ 500 ms（实测有约一个数量级以上余量）
# ---------------------------------------------------------------------------

def test_10000_lookups_under_500ms():
    lut = SkyLut(32, 16)
    points = [
        (_RNG.random() * ELEV_MAX, _RNG.random() * TWO_PI)
        for _ in range(10_000)
    ]
    # 预热一次，避免首次调用的惰性开销干扰计时（实现本身在构造时烘焙）。
    lut.sample(points[0][0], points[0][1])
    start = time.perf_counter()
    total = 0.0
    for e, a in points:
        total += lut.sample(e, a)[0]
    elapsed = time.perf_counter() - start
    print(f"\n[perf] 10000 lookups in {elapsed * 1000:.1f} ms (checksum={total:.1f})")
    assert elapsed <= 0.5, f"1 万次查表耗时 {elapsed:.3f}s 超过 500ms"


def test_10000_lookups_fine_lut_also_fast():
    lut = SkyLut(512, 64)
    points = [
        (_RNG.random() * ELEV_MAX, _RNG.random() * TWO_PI)
        for _ in range(10_000)
    ]
    start = time.perf_counter()
    for e, a in points:
        lut.sample(e, a)
    elapsed = time.perf_counter() - start
    print(f"\n[perf] 10000 lookups on 512x64 in {elapsed * 1000:.1f} ms")
    assert elapsed <= 0.5


# ---------------------------------------------------------------------------
# 8. 非法 LUT 尺寸与非法仰角可区分报错
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("w,h", [(0, 16), (32, 0), (-1, 16), (32, -2), (1, 16), (32, 1)])
def test_invalid_lut_size_raises_distinguishable(w, h):
    with pytest.raises(InvalidLutSizeError):
        SkyLut(w, h)
    # 同时仍是 ValueError，兼容题面 _raises(lambda: SkyLut(0, 16))。
    with pytest.raises(ValueError):
        SkyLut(w, h)


def test_invalid_elevation_raises_distinguishable():
    lut = SkyLut(8, 8)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InvalidElevationError):
            lut.sample(bad, 0.0)
    with pytest.raises(InvalidElevationError):
        lut.sample("not-an-angle", 0.0)
    with pytest.raises(InvalidElevationError):
        lut.sample(None, 0.0)


def test_invalid_azimuth_also_raises_value_error():
    lut = SkyLut(8, 8)
    with pytest.raises(ValueError):
        lut.sample(0.0, float("nan"))


def test_error_categories_are_distinct_types():
    assert not issubclass(InvalidLutSizeError, InvalidElevationError)
    assert not issubclass(InvalidElevationError, InvalidLutSizeError)
    assert issubclass(InvalidLutSizeError, ValueError)
    assert issubclass(InvalidElevationError, ValueError)
    # 用具体类型捕获时不会互相吞没。
    lut = SkyLut(8, 8)
    try:
        SkyLut(0, 8)
    except InvalidElevationError:
        pytest.fail("非法尺寸被误判为非法仰角")
    except InvalidLutSizeError:
        pass
    try:
        lut.sample(float("nan"), 0.0)
    except InvalidLutSizeError:
        pytest.fail("非法仰角被误判为非法尺寸")
    except InvalidElevationError:
        pass


def test_bad_bit_depth_distinct_from_size_and_elevation():
    with pytest.raises(InvalidBitDepthError):
        SkyLut(8, 8, bits=0)
    with pytest.raises(InvalidBitDepthError):
        SkyLut(8, 8, bits=33)
    with pytest.raises(ValueError):
        SkyLut(8, 8, bit_depth=1.5)


# ---------------------------------------------------------------------------
# 9. 工程约束：仅标准库；包公开 API 完整导出
# ---------------------------------------------------------------------------

def test_core_uses_only_standard_library():
    core_path = os.path.join(os.path.dirname(__file__), "..", "skylut", "core.py")
    tree = ast.parse(open(core_path, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    assert imported <= stdlib, f"core.py 使用了非标准库导入: {imported - stdlib}"
    assert {"math", "bisect"} <= imported


def test_package_exports_public_api():
    for name in [
        "SkyLut", "SkyLutBlend", "BlendedSkyLut", "blend_skyluts", "blend_luts",
        "sky_analytic", "analytic_sky", "elevation_grid", "azimuth_grid",
        "elevation_warp", "quantization_bound", "quantization_step",
        "InvalidLutSizeError", "InvalidElevationError", "InvalidAzimuthError",
        "InvalidBitDepthError", "InvalidWeightError", "SkylutError",
        "TWO_PI", "ELEV_MIN", "ELEV_MAX",
    ]:
        assert hasattr(skylut, name), f"skylut 未导出 {name}"
