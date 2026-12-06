import math
import time

import pytest

import windfield
from windfield import (
    WindField,
    OctaveValueError,
    ToleranceValueError,
    PointValueError,
)


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _w():
    return windfield.WindField(3, 1e-3)


CASES = [
    ("sample", lambda: len(_w().sample((0.1, 0.2), 0.0)) == 2),
    ("divergence", lambda: isinstance(_w().divergence((0.1, 0.2), 0.0), float)),
    ("octaves", lambda: _w().octaves() == 3),
    ("turbulence", lambda: isinstance(_w().turbulence(), float)),
    ("trace", lambda: isinstance(_w().trace((0.0, 0.0), 10), list)),
    ("bad_octaves", lambda: _raises(lambda: windfield.WindField(0, 1e-3))),
    ("bad_tol", lambda: _raises(lambda: windfield.WindField(3, 0.0))),
    ("bad_point", lambda: _raises(lambda: _w().sample((0.1,), 0.0))),
    ("type", lambda: isinstance(_w().sample((0.0, 0.0), 0.0), tuple)),
    ("det", lambda: _w().sample((0.1, 0.1), 0.0) == _w().sample((0.1, 0.1), 0.0)),
    ("nan", lambda: _raises(lambda: _w().sample((float('nan'), 0.0), 0.0))),
    ("no_mut", lambda: _w().sample((0.0, 0.0), 0.0) is not None),
    ("dv_type", lambda: isinstance(_w().divergence((0.0, 0.0), 0.0), float)),
    ("tb_type", lambda: isinstance(_w().turbulence(), float)),
    ("float", lambda: isinstance(_w().sample((0.1, 0.1), 0.0)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True


# ---------------------------------------------------------------------------
# 题面量化约束：多层噪声 + 散度修正 + 无散 + 湍流单调 + 保守步进 + 性能 + 报错
# ---------------------------------------------------------------------------

GRID = [(i / 8.0, j / 8.0) for i in range(9) for j in range(9)]


def test_multi_layer_noise_is_synthesized():
    """风场必须真正由多层噪声合成：不同层数产生不同场，且层数被记录。"""
    w3 = WindField(3, 1e-9)
    w5 = WindField(5, 1e-9)
    assert w3.octaves() == 3 and w5.octaves() == 5
    # 额外的噪声层贡献能量，两个场在同一点的速度不同
    p = GRID[7]
    assert w3.sample(p, 0.1) != w5.sample(p, 0.1)
    # 单一场内部随空间/时间变化（是一个"场"而不是常向量）
    wf = WindField(2, 1e-9)
    samples = {wf.sample(p, 0.0) for p in GRID}
    assert len(samples) > 1
    assert wf.sample(GRID[0], 0.0) != wf.sample(GRID[0], 1.0)


def test_raw_field_has_measurable_divergence():
    """未修正的原始多层噪声场存在显著非零散度（证明修正是必要且真实执行的）。"""
    wf = WindField(4, 1e-9)
    worst = max(abs(wf.raw_divergence(p, 0.0)) for p in GRID)
    assert worst > 1e-3


def test_correction_residual_under_1e9():
    """修正后实测散度与解析式之差 <= 1e-9（多点、多时间、多层数）。"""
    for octaves in (1, 3, 6, 10):
        wf = WindField(octaves, 1e-9)
        for p in GRID:
            for t in (0.0, 0.5, 1.25):
                residual = wf.correction_residual(p, t)
                assert residual <= 1e-9, (octaves, p, t, residual)
            assert wf.verify_divergence(p, 0.5) is True


def test_analytic_divergence_is_zero():
    """修正场的解析散度恒为 0。"""
    wf = WindField(5, 1e-9)
    for p in GRID:
        assert wf.analytic_divergence(p, 0.3) == 0.0


def test_divergence_has_measurable_upper_bound():
    """无散场：实测散度绝对值存在有限、可复现的上界。"""
    wf = WindField(6, 1e-9)
    values = [wf.divergence(p, t) for p in GRID for t in (0.0, 0.7)]
    bound = max(abs(v) for v in values)
    assert math.isfinite(bound)
    assert bound <= 1e-9
    # 同参数场复现同一上界
    again = max(abs(WindField(6, 1e-9).divergence(p, t))
                for p in GRID for t in (0.0, 0.7))
    assert bound == again


def test_turbulence_monotonic_in_octaves():
    """层数增加时湍流强度严格单调递增（可测）。"""
    values = [WindField(o, 1e-3).turbulence() for o in range(1, 9)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))
    assert all(v > 0.0 and math.isfinite(v) for v in values)


def test_trace_is_conservative_inside_bounds():
    """保守步进：无论风速/步长多大，轨迹点永不越界。"""
    wf = WindField(3, 1e-3, dt=100.0)  # 极端大步长，单步位移远超定义域
    (xlo, ylo), (xhi, yhi) = ((0.0, 0.0), (1.0, 1.0))
    for start in ((0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.0, 1.0), (1.0, 0.0)):
        path = wf.trace(start, 200)
        assert len(path) == 201
        assert all(xlo <= x <= xhi and ylo <= y <= yhi for x, y in path)


def test_trace_includes_start_and_advances():
    """轨迹含起点，步数为 0 时仅含起点。"""
    wf = WindField(2, 1e-3)
    p0 = (0.5, 0.5)
    assert wf.trace(p0, 0) == [p0]
    path = wf.trace(p0, 5)
    assert path[0] == p0 and len(path) == 6
    assert any(pt != p0 for pt in path[1:])  # 风场非零，轨迹确实在推进


def test_trace_rejects_out_of_domain_start():
    wf = WindField(2, 1e-3)
    with pytest.raises(PointValueError):
        wf.trace((1.5, 0.5), 1)
    with pytest.raises(ValueError):
        wf.trace((0.5, 0.5), -1)


def test_performance_10k_evaluations_under_600ms():
    """1 万次求值不超过 600 ms。"""
    wf = WindField(3, 1e-3)
    start = time.perf_counter()
    for k in range(10000):
        wf.sample(((k * 0.013) % 1.0, (k * 0.029) % 1.0), k * 0.001)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 600.0


def test_invalid_octaves_and_tol_are_distinguishable():
    """非法层数与非法散度容差抛出可区分的异常类型。"""
    for bad_octaves in (0, -1, 1.5, "3", True, None):
        with pytest.raises(OctaveValueError):
            WindField(bad_octaves, 1e-3)
    for bad_tol in (0.0, -1e-9, float("nan"), float("inf"), "1e-3", True):
        with pytest.raises(ToleranceValueError):
            WindField(3, bad_tol)
    # 两类异常互不混淆，且都是 ValueError（兼容基础契约）
    assert not issubclass(ToleranceValueError, OctaveValueError)
    assert issubclass(OctaveValueError, ValueError)
    assert issubclass(ToleranceValueError, ValueError)


def test_deterministic_and_deterministic_across_instances():
    """固定种子的多层噪声：同参数场逐点一致，不同种子场不同。"""
    a = WindField(3, 1e-3)
    b = WindField(3, 1e-3)
    c = WindField(3, 1e-3, seed=99)
    for p in GRID[:10]:
        assert a.sample(p, 0.2) == b.sample(p, 0.2)
        assert a.sample(p, 0.2) != c.sample(p, 0.2)


def test_sample_validates_points_and_time():
    wf = WindField(2, 1e-3)
    with pytest.raises(PointValueError):
        wf.sample((1.0,), 0.0)
    with pytest.raises(PointValueError):
        wf.sample((float("nan"), 0.0), 0.0)
    with pytest.raises(PointValueError):
        wf.sample((0.0, float("inf")), 0.0)
    with pytest.raises(ValueError):
        wf.sample((0.0, 0.0), float("nan"))
