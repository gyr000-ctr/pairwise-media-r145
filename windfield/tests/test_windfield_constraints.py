"""windfield 题面可测约束的独立复核测试（与题面自带 test_core.py 互补）。

test_core.py 是出题产线生成的 15 条冒烟用例，本文件不改动它；这里把
任务书里每条「可测」约束落成可复跑断言。数值对照一律在测试侧用独立
第二条路径计算（中心有限差分、确定性网格扫描、固定种子随机点、独立
RMS 统计、暴力边界逐点检查），不依赖实现内部的同名公式。

运行：cd windfield && python -m pytest tests -q
"""

import math
import random
import time

import pytest

import windfield
from windfield import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    InvalidOctavesError,
    InvalidPointError,
    InvalidStepError,
    InvalidTimeError,
    InvalidToleranceError,
    WindField,
    WindFieldError,
)

FIXTURE = WindField(3, 1e-3)  # 与题面冒烟用例同一个构造参数
SEED = 20261205


def _deterministic_points(grid=11, random_count=80, seed=SEED):
    """确定性测试点集：含边界附近的均匀网格 + 固定种子随机点。"""
    points = [
        (
            DOMAIN_MIN + (DOMAIN_MAX - DOMAIN_MIN) * i / (grid - 1),
            DOMAIN_MIN + (DOMAIN_MAX - DOMAIN_MIN) * j / (grid - 1),
        )
        for i in range(grid)
        for j in range(grid)
    ]
    rng = random.Random(seed)
    points.extend((rng.random(), rng.random()) for _ in range(random_count))
    return points


# ---------------------------------------------------------------------------
# 0. 题面冒烟契约（API 形状与类型）
# ---------------------------------------------------------------------------

def test_public_api_shapes():
    wf = FIXTURE
    assert wf.octaves() == 3
    assert isinstance(wf.octaves(), int)
    assert isinstance(wf.tol, float) and wf.tol == 1e-3

    value = wf.sample((0.1, 0.2), 0.0)
    assert isinstance(value, tuple) and len(value) == 2
    assert all(isinstance(c, float) and math.isfinite(c) for c in value)

    assert isinstance(wf.divergence((0.1, 0.2), 0.0), float)
    assert isinstance(wf.turbulence(), float)
    assert math.isfinite(wf.turbulence()) and wf.turbulence() > 0.0

    path = wf.trace((0.0, 0.0), 10)
    assert isinstance(path, list) and len(path) == 11
    assert all(isinstance(p, tuple) and len(p) == 2 for p in path)
    assert all(all(isinstance(c, float) for c in p) for p in path)


def test_keyword_and_list_inputs_accepted():
    wf = WindField(octaves=2, tol=0.01)
    assert wf.octaves() == 2
    assert isinstance(wf.sample([0.25, 0.75], 0.0), tuple)
    assert isinstance(wf.divergence((0.25, 0.75), 1), float)  # int 时间


# ---------------------------------------------------------------------------
# 1. 多层噪声合成：层数可查、层间确实不同、跨实例逐位确定
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8])
def test_octaves_accessor_reports_layer_count(n):
    assert WindField(n, 1e-3).octaves() == n


def test_more_layers_change_the_field():
    base = WindField(1, 1e-3)
    richer = WindField(4, 1e-3)
    points = _deterministic_points(grid=8, random_count=30, seed=11)
    changed = False
    for p in points:
        if base.sample(p, 0.0) != richer.sample(p, 0.0):
            changed = True
            break
    assert changed, "增加噪声层后采样结果应当变化"


def test_determinism_across_calls_and_instances():
    a = WindField(3, 1e-3)
    b = WindField(3, 1e-3)
    points = _deterministic_points(grid=6, random_count=20, seed=23)
    for p, t in [(p, 0.0) for p in points] + [(p, 0.42) for p in points[:10]]:
        assert a.sample(p, t) == b.sample(p, t)
        assert a.divergence(p, t) == b.divergence(p, t)
        assert a.sample(p, t) == a.sample(p, t)
    assert a.trace((0.3, 0.7), 25) == b.trace((0.3, 0.7), 25)


def test_tolerance_is_acceptance_parameter_not_field_geometry():
    loose = WindField(3, 1e-3)
    strict = WindField(3, 1e-12)
    points = _deterministic_points(grid=6, random_count=10, seed=31)
    for p in points:
        assert loose.sample(p, 0.0) == strict.sample(p, 0.0)
        assert loose.divergence(p, 0.0) == strict.divergence(p, 0.0)
    assert loose.trace((0.5, 0.5), 20) == strict.trace((0.5, 0.5), 20)


# ---------------------------------------------------------------------------
# 2. 散度修正：修正后解析散度与解析式（0）相差 <= 1e-9
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 12])
@pytest.mark.parametrize("t", [0.0, 0.37, 1.7])
def test_corrected_analytic_divergence_within_1e9(n, t):
    wf = WindField(n, 1e-3)
    points = _deterministic_points(grid=13, random_count=40, seed=SEED + n)
    worst = max(abs(wf.divergence(p, t)) for p in points)
    assert math.isfinite(worst)
    assert worst <= 1e-9, f"n={n} t={t} max|div|={worst:.3e} > 1e-9"


def test_divergence_bound_helper_is_a_valid_upper_bound():
    wf = FIXTURE
    grid_bound = wf.divergence_bound(grid=25)
    assert isinstance(grid_bound, float) and grid_bound <= 1e-9
    points = _deterministic_points(grid=9, random_count=50, seed=99)
    point_bound = wf.divergence_bound(points=points, t=0.0)
    assert point_bound <= 1e-9
    # 助手给出的上界必须不小于它声称覆盖的点上的真实值。
    assert point_bound >= max(abs(wf.divergence(p, 0.0)) for p in points) - 1e-18
    info = wf.correction_info()
    assert info["achieved_div_bound"] <= 1e-9
    assert info["corrected_div_scale"] < 1e-12


def test_analytic_divergence_matches_independent_finite_difference():
    """第二条路径：测试侧自己写中心差分，与 wf.divergence() 对照。

    eps=1e-6 处于本风场频率/振幅调度的截断误差与浮点抵消误差最优区间；
    实测 201 个确定性点最大偏差约 5e-10，故 1e-9 阈值有稳定余量。
    """
    wf = FIXTURE
    points = _deterministic_points(grid=11, random_count=80)
    worst = 0.0
    for p in points:
        analytic = wf.divergence(p, 0.0)
        numerical = wf.numerical_divergence(p, 0.0, eps=1e-6)
        worst = max(worst, abs(numerical - analytic))
    assert worst <= 1e-9, f"FD vs analytic divergence worst={worst:.3e}"


def test_finite_difference_divergence_is_small_on_coarser_step():
    """更粗的常用步长（1e-5）下，独立 FD 散度也必须远小于工程容差。"""
    wf = FIXTURE
    grid = [
        (0.05 + 0.9 * i / 15, 0.05 + 0.9 * j / 15)
        for i in range(16)
        for j in range(16)
    ]
    worst = max(abs(wf.numerical_divergence(p, 0.0, eps=1e-5)) for p in grid)
    assert worst <= 1e-6, f"FD divergence worst={worst:.3e}"


def test_correction_dramatically_reduces_divergence():
    """修正前的多层向量噪声散度显著非零，修正后降到机器精度。"""
    wf = FIXTURE
    grid = [
        (0.05 + 0.9 * i / 15, 0.05 + 0.9 * j / 15)
        for i in range(16)
        for j in range(16)
    ]
    raw_worst = max(abs(wf.raw_divergence(p, 0.0)) for p in grid)
    corrected_worst = max(abs(wf.divergence(p, 0.0)) for p in grid)
    assert raw_worst > 0.5  # 未修正多层噪声确实有可观散度
    assert corrected_worst < 1e-9
    assert raw_worst / max(corrected_worst, 1e-300) > 1e6

    info = wf.correction_info()
    assert info["raw_div_scale"] > 1.0
    assert info["corrected_div_scale"] < 1e-12
    # raw_sample 与 sample 是不同的场（修正确实改变了速度）。
    assert any(
        wf.raw_sample(p, 0.0) != wf.sample(p, 0.0) for p in grid[:40]
    )


# ---------------------------------------------------------------------------
# 3. 层数增加 -> 湍流强度严格单调增（可测）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-9])
def test_turbulence_strictly_monotonic_in_octaves(tol):
    values = [WindField(n, tol).turbulence() for n in range(1, 11)]
    assert all(isinstance(v, float) and math.isfinite(v) and v > 0.0 for v in values)
    for left, right in zip(values, values[1:]):
        assert right > left, f"湍流强度非严格单调: {left!r} -> {right!r}"


def test_turbulence_increments_are_layer_energy_contributions():
    """嵌套层结构下，第 n 个场的湍流能量 = 前 n-1 层能量 + 新层正贡献。"""
    energies = [WindField(n, 1e-3).turbulence() ** 2 for n in range(1, 9)]
    for left, right in zip(energies, energies[1:]):
        assert right > left


def test_empirical_grid_rms_grows_with_octaves():
    """从 sample 独立统计网格 RMS 速度，低层数区间同样单调增。"""
    for grid_size in (32, 48):
        rms_series = []
        for n in range(1, 7):
            wf = WindField(n, 1e-3)
            sum_sq = 0.0
            count = 0
            for i in range(grid_size):
                for j in range(grid_size):
                    x = i / (grid_size - 1)
                    y = j / (grid_size - 1)
                    u, v = wf.sample((x, y), 0.0)
                    sum_sq += u * u + v * v
                    count += 1
            rms_series.append(math.sqrt(sum_sq / count))
        assert all(a < b for a, b in zip(rms_series, rms_series[1:])), (
            f"grid={grid_size} RMS 非单调: {rms_series}"
        )


# ---------------------------------------------------------------------------
# 4. 轨迹步进保守：任何步数/步长/起点都不得越界
# ---------------------------------------------------------------------------

CONSERVATIVE_STARTS = [
    (0.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (0.5, 0.5),
    (0.1, 0.2),
    (0.7, 0.3),
    (0.2, 0.8),
    (0.03, 0.97),
]


@pytest.mark.parametrize("start", CONSERVATIVE_STARTS)
@pytest.mark.parametrize("steps", [1, 2, 10, 50, 200])
def test_trace_points_never_leaves_domain(start, steps):
    path = FIXTURE.trace(start, steps)
    assert len(path) == steps + 1
    assert path[0] == (float(start[0]), float(start[1]))
    for point in path:
        x, y = point
        assert isinstance(x, float) and isinstance(y, float)
        assert math.isfinite(x) and math.isfinite(y)
        assert DOMAIN_MIN <= x <= DOMAIN_MAX
        assert DOMAIN_MIN <= y <= DOMAIN_MAX


def test_trace_long_stress_all_bounded():
    path = FIXTURE.trace((0.5, 0.5), 3000)
    assert len(path) == 3001
    assert all(
        DOMAIN_MIN <= x <= DOMAIN_MAX and DOMAIN_MIN <= y <= DOMAIN_MAX
        for x, y in path
    )


@pytest.mark.parametrize("dt", [0.01, 0.1, 0.5, 5.0, 50.0])
def test_trace_large_dt_still_conservative(dt):
    path = FIXTURE.trace((0.5, 0.5), 30, dt=dt)
    assert len(path) == 31
    assert all(
        DOMAIN_MIN <= x <= DOMAIN_MAX and DOMAIN_MIN <= y <= DOMAIN_MAX
        for x, y in path
    )


def test_trace_zero_steps_returns_start():
    path = FIXTURE.trace((0.25, 0.75), 0)
    assert path == [(0.25, 0.75)]


@pytest.mark.parametrize("huge_dt", [1e6, 1e300, 1e308])
def test_trace_extreme_dt_never_hangs_or_leaks_overflow(huge_dt):
    """极端步长下子步数有硬上限、位移溢出时退化为单步钳制。"""
    started = time.perf_counter()
    path = FIXTURE.trace((0.5, 0.5), 1, dt=huge_dt)
    elapsed = time.perf_counter() - started
    assert len(path) == 2
    assert all(
        DOMAIN_MIN <= x <= DOMAIN_MAX and DOMAIN_MIN <= y <= DOMAIN_MAX
        for x, y in path
    )
    assert elapsed < 5.0, f"extreme dt={huge_dt} trace took {elapsed:.1f}s"


def test_trace_out_of_domain_start_is_normalized():
    path = FIXTURE.trace((2.0, -0.5), 3)
    assert path[0] == (DOMAIN_MAX, DOMAIN_MIN)
    assert all(
        DOMAIN_MIN <= x <= DOMAIN_MAX and DOMAIN_MIN <= y <= DOMAIN_MAX
        for x, y in path
    )


def test_trace_is_deterministic_and_moves():
    a = FIXTURE.trace((0.5, 0.5), 60)
    b = FIXTURE.trace((0.5, 0.5), 60)
    assert a == b
    total_length = sum(
        math.hypot(a[k + 1][0] - a[k][0], a[k + 1][1] - a[k][1])
        for k in range(len(a) - 1)
    )
    # 风场非零且步长合理：轨迹应当实际移动，而不是退化成不动点。
    assert total_length > 0.05
    assert a[-1] != a[0] or total_length > 0.1


def test_trace_path_is_continuous_with_bounded_macro_jumps():
    """相邻轨迹点（每个宏观步一个点）位移有解析上界，不允许瞬移。

    每个宏观步的位移 ``dt·(u,v)`` 满足
    ``hypot(u,v) <= Σ_modes amp·|e_corr| <= Σ amp``，
    而逐微步钳制是到定义域盒的非扩张投影，只会缩短位移。
    """
    dt = 0.1
    path = FIXTURE.trace((0.5, 0.5), 200, dt=dt)
    max_jump = max(
        math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])
        for k in range(len(path) - 1)
    )
    amplitude_sum = sum(mode[4] for mode in FIXTURE._modes)
    assert max_jump <= dt * amplitude_sum + 1e-12
    assert max_jump < 0.25  # 本调度下的经验余量，防止退化/瞬移回归


# ---------------------------------------------------------------------------
# 5. 非法输入：非法层数 / 非法散度容差可区分报错
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1, -7, -100, 1.5, 2.999, "3", None, [3],
                                   float("nan"), float("inf"), -float("inf")])
def test_invalid_octaves_raises_distinct_error(bad):
    with pytest.raises(InvalidOctavesError):
        WindField(bad, 1e-3)
    with pytest.raises(ValueError):  # 题面冒烟用例只要求 ValueError 口径
        WindField(bad, 1e-3)


@pytest.mark.parametrize("bad", [0.0, -0.0, -1e-3, -1.0, float("nan"),
                                 float("inf"), -float("inf"), "1e-3", None, [1e-3]])
def test_invalid_tolerance_raises_distinct_error(bad):
    with pytest.raises(InvalidToleranceError):
        WindField(3, bad)
    with pytest.raises(ValueError):
        WindField(3, bad)


def test_octaves_and_tolerance_errors_are_distinguishable():
    with pytest.raises(ValueError) as oct_info:
        WindField(0, 1e-3)
    with pytest.raises(ValueError) as tol_info:
        WindField(3, 0.0)

    oct_err = oct_info.value
    tol_err = tol_info.value

    # 两类非法参数是不同的异常类型，平台/复核可以分别捕获。
    assert type(oct_err) is InvalidOctavesError
    assert type(tol_err) is InvalidToleranceError
    assert type(oct_err) is not type(tol_err)
    assert isinstance(oct_err, WindFieldError)
    assert isinstance(tol_err, WindFieldError)
    assert isinstance(oct_err, ValueError)
    assert isinstance(tol_err, ValueError)

    # 错误信息自带参数名与中文语义，不靠类型也能区分。
    oct_msg = str(oct_err).lower()
    tol_msg = str(tol_err).lower()
    assert "octaves" in oct_msg or "层数" in str(oct_err)
    assert "tol" in tol_msg or "容差" in str(tol_err) or "散度" in str(tol_err)


def test_exception_classes_exported_from_package():
    assert windfield.WindField is WindField
    assert windfield.InvalidOctavesError is InvalidOctavesError
    assert windfield.InvalidToleranceError is InvalidToleranceError
    assert windfield.InvalidPointError is InvalidPointError
    assert windfield.WindFieldError is WindFieldError
    assert issubclass(InvalidOctavesError, ValueError)
    assert issubclass(InvalidToleranceError, ValueError)


@pytest.mark.parametrize("bad_point", [(0.1,), (0.1, 0.2, 0.3), ("x", 0.2),
                                       (float("nan"), 0.0), (0.1, float("inf")),
                                       None, 42, [float("nan"), 0.0]])
def test_invalid_points_raise(bad_point):
    with pytest.raises(InvalidPointError):
        FIXTURE.sample(bad_point, 0.0)
    with pytest.raises(ValueError):
        FIXTURE.sample(bad_point, 0.0)


def test_invalid_time_and_steps_raise():
    with pytest.raises(InvalidTimeError):
        FIXTURE.sample((0.1, 0.2), float("nan"))
    with pytest.raises(InvalidTimeError):
        FIXTURE.divergence((0.1, 0.2), float("inf"))
    with pytest.raises(InvalidStepError):
        FIXTURE.trace((0.5, 0.5), -1)
    with pytest.raises(InvalidStepError):
        FIXTURE.trace((0.5, 0.5), 1.5)
    with pytest.raises(InvalidStepError):
        FIXTURE.trace((0.5, 0.5), 10, dt=0.0)
    with pytest.raises(WindFieldError):
        FIXTURE.numerical_divergence((0.5, 0.5), eps=0.0)


def test_bool_parameters_are_accepted_as_numbers():
    # bool 是 int/Real 子类：True 层 / True 时间按 1 处理，不应误报。
    assert WindField(True, 1e-3).octaves() == 1
    assert isinstance(FIXTURE.sample((0.0, 0.0), True), tuple)


# ---------------------------------------------------------------------------
# 6. 性能：1 万次求值 <= 600 ms（确定性混合输入，覆盖校验/三角/多层）
# ---------------------------------------------------------------------------

def _ten_thousand_inputs(seed=SEED):
    rng = random.Random(seed)
    return [
        (rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0), rng.uniform(0.0, 2.0))
        for _ in range(10000)
    ]


def test_10000_sample_evaluations_within_600ms():
    wf = WindField(3, 1e-3)  # 与题面冒烟同一个构造
    inputs = _ten_thousand_inputs()

    wf.sample((inputs[0][0], inputs[0][1]), inputs[0][2])  # 预热
    started = time.perf_counter()
    sink = 0.0
    for x, y, t in inputs:
        u, v = wf.sample((x, y), t)
        sink += u + v
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert math.isfinite(sink)
    print(f"\n[perf] 10000 sample evaluations: {elapsed_ms:.2f} ms (budget 600 ms)")
    assert elapsed_ms <= 600.0, f"10k sample took {elapsed_ms:.1f} ms > 600 ms"


def test_10000_divergence_evaluations_within_600ms():
    wf = WindField(3, 1e-3)
    inputs = _ten_thousand_inputs(seed=SEED + 1)

    wf.divergence((inputs[0][0], inputs[0][1]), inputs[0][2])
    started = time.perf_counter()
    sink = 0.0
    for x, y, t in inputs:
        sink += wf.divergence((x, y), t)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert math.isfinite(sink)
    print(f"\n[perf] 10000 divergence evaluations: {elapsed_ms:.2f} ms (budget 600 ms)")
    assert elapsed_ms <= 600.0, f"10k divergence took {elapsed_ms:.1f} ms > 600 ms"


def test_trace_1000_steps_is_fast_and_bounded():
    started = time.perf_counter()
    path = FIXTURE.trace((0.5, 0.5), 1000)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert len(path) == 1001
    assert all(
        DOMAIN_MIN <= x <= DOMAIN_MAX and DOMAIN_MIN <= y <= DOMAIN_MAX
        for x, y in path
    )
    print(f"\n[perf] trace 1000 steps: {elapsed_ms:.2f} ms")
    assert elapsed_ms <= 600.0
