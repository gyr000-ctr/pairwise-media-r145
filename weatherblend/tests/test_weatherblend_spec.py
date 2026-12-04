"""weatherblend 题面全部硬性约束的回归测试。

仓库自带的 ``test_core.py`` 是 15 条冒烟规格；本文件覆盖题面列出的
每一条可测约束：

* 天气状态机按过渡时长做线性插值，参数值与独立解析式对照 ≤ 1e-9；
* 过渡期间相邻帧差有确定上界，切换边界本身不产生跳变；
* 互斥天气任一时刻只有一个生效名（``active()`` 单值且合法）；
* 同天气重复切换幂等（不重置计时、不改参数、返回值语义稳定）；
* 10 万次推进耗时 ≤ 500 ms；
* 非法天气名与非法过渡时长抛出**彼此可区分**、且均为 ``ValueError``
  子类的异常类型；非法推进步长同样可区分。

仅使用 Python 标准库 + pytest。
"""

import math
import random
import time

import pytest

import weatherblend
from weatherblend import (
    InvalidDurationError,
    InvalidTickError,
    InvalidWeatherNameError,
    WeatherBlend,
    WeatherBlendError,
    lerp,
)


# ---------------------------------------------------------------------------
# 基础契约 / 类型
# ---------------------------------------------------------------------------
def test_smoke_constructor_and_initial_active():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    # 未切换时初始天气为映射的第一个名字，且处于稳定完成态。
    assert wb.active() == "clear"
    assert isinstance(wb.active(), str)
    assert wb.progress() == 1.0
    assert wb.transitioning() is False
    assert wb.params() == {"value": 0.0}
    assert all(isinstance(v, float) for v in wb.params().values())


def test_set_returns_real_bool():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    assert type(wb.set("rain")) is bool
    assert wb.set("rain") is False  # 同一目标重复切换：幂等空操作
    assert type(wb.set("clear")) is bool
    assert wb.set("clear") is False  # 初始天气再次选中同样幂等


def test_tick_and_progress_types():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb.set("rain")
    ret = wb.tick(0.5)
    assert isinstance(ret, float)
    assert isinstance(wb.progress(), float)
    assert 0.0 < wb.progress() < 1.0
    assert abs(wb.progress() - 0.25) < 1e-15


def test_params_is_fresh_float_dict():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb.set("rain")
    wb.tick(0.5)
    p1 = wb.params()
    p2 = wb.params()
    assert isinstance(p1, dict)
    assert p1 == p2
    assert p1 is not p2  # 每次返回新字典，外部修改不污染状态机
    p1["value"] = 999.0
    assert wb.params()["value"] != 999.0
    assert all(isinstance(v, float) for v in wb.params().values())


def test_determinism_across_instances():
    def script():
        wb = WeatherBlend({"clear": 0.0, "rain": 1.0, "storm": 3.0}, 2.0)
        wb.set("rain")
        wb.tick(0.37)
        wb.tick(0.63)
        wb.set("storm")
        wb.tick(0.2)
        return wb.active(), wb.progress(), wb.params()

    assert script() == script()


# ---------------------------------------------------------------------------
# 插值精度：与独立解析式对照 ≤ 1e-9
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dt", [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 1.999, 2.0, 2.5])
def test_scalar_interpolation_matches_analytic(dt):
    states = {"clear": 0.0, "rain": 1.0}
    duration = 2.0
    wb = WeatherBlend(states, duration)
    assert wb.set("rain") is True
    wb.tick(dt)

    t_cmd = min(dt / duration, 1.0)
    expected = lerp(states["clear"], states["rain"], t_cmd)
    got = wb.params()["value"]
    assert abs(got - expected) <= 1e-9, (dt, got, expected, abs(got - expected))


def test_scalar_half_point_exact_quarter():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb.set("rain")
    wb.tick(0.5)  # t = 0.25
    assert abs(wb.params()["value"] - 0.25) <= 1e-9
    assert abs(wb.param() - 0.25) <= 1e-9


def test_dict_parameter_interpolation_matches_analytic():
    states = {
        "clear": {"sun": 1.0, "rain": 0.0, "wind": 0.2},
        "rain": {"sun": 0.0, "rain": 1.0, "wind": 0.9},
    }
    duration = 3.0
    ref = WeatherBlend(states, duration)
    ref.set("rain")
    for dt in (0.0, 0.3, 0.9, 1.5, 2.4, 3.0, 4.0):
        wb2 = WeatherBlend(states, duration)
        wb2.set("rain")
        wb2.tick(dt)
        t = min(dt / duration, 1.0)
        for key, a in states["clear"].items():
            b = states["rain"][key]
            expected = a + (b - a) * t
            got = wb2.params()[key]
            assert abs(got - expected) <= 1e-9, (key, dt, got, expected)
        # params_at 给出同一解析式的无副作用对照
        for tt in (0.0, 0.13, 0.5, 0.87, 1.0):
            snap = ref.params_at(tt)
            for key, a in states["clear"].items():
                assert abs(snap[key] - (a + (states["rain"][key] - a) * tt)) <= 1e-12


def test_interpolation_with_negative_and_offset_values():
    states = {"a": -2.5, "b": 4.0}
    wb = WeatherBlend(states, 4.0)
    wb.set("b")
    wb.tick(1.0)  # t = 0.25 -> -2.5 + 6.5*0.25 = -0.875
    assert abs(wb.params()["value"] - (-0.875)) <= 1e-9


def test_completion_snaps_to_target_exactly_and_stays():
    states = {"clear": {"v": 0.1}, "rain": {"v": 0.3}}
    wb = WeatherBlend(states, 2.0)
    wb.set("rain")
    wb.tick(2.0)
    assert wb.progress() == 1.0
    # 完成后逐位等于目标规范参数（避免 lerp 端点舍入残留）。
    assert wb.params() == {"v": 0.3}
    wb.tick(100.0)
    wb.tick(0.0)
    assert wb.params() == {"v": 0.3}
    assert wb.active() == "rain"


# ---------------------------------------------------------------------------
# 过渡期间不得跳变：相邻帧差有上界
# ---------------------------------------------------------------------------
def test_fixed_frame_deltas_bounded_by_analytic_slope():
    states = {"clear": {"x": 0.0}, "rain": {"x": 10.0}}
    duration, frame = 2.0, 0.05
    wb = WeatherBlend(states, duration)
    wb.set("rain")

    prev = wb.params()["x"]
    max_delta = 0.0
    for _ in range(60):  # 覆盖整个过渡并继续推进
        wb.tick(frame)
        cur = wb.params()["x"]
        max_delta = max(max_delta, abs(cur - prev))
        prev = cur

    # 线性插值每帧最大变化 = |b-a| * frame/duration。
    bound = 10.0 * frame / duration + 1e-12
    assert max_delta <= bound, (max_delta, bound)
    # 过渡末端确实到达目标。
    assert abs(wb.params()["x"] - 10.0) < 1e-12


def test_switch_boundary_does_not_jump():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    before = wb.params()["value"]
    assert wb.set("rain") is True
    # 刚切换、尚未推进时，参数必须等于切换前的当前值。
    assert wb.params()["value"] == before


def test_randomized_switch_sequence_never_jumps_and_stays_finite():
    rng = random.Random(20261205)
    names = ["clear", "rain", "storm", "fog"]
    states = {
        name: {
            "temperature": rng.uniform(-20.0, 35.0),
            "humidity": rng.uniform(0.0, 100.0),
            "wind": rng.uniform(0.0, 40.0),
        }
        for name in names
    }
    duration, frame = 2.0, 0.02
    # 全局相邻状态参数极差，作为任意重定向后单帧差的统一上界来源。
    keys = next(iter(states.values())).keys()
    global_range = {
        k: max(states[n][k] for n in names) - min(states[n][k] for n in names)
        for k in keys
    }
    bound = {k: r * frame / duration + 1e-9 for k, r in global_range.items()}

    wb = WeatherBlend(states, duration)
    prev = wb.params()
    for step in range(3000):
        if step % 7 == 0:
            wb.set(rng.choice(names))
        wb.tick(frame)
        cur = wb.params()
        for k in keys:
            assert math.isfinite(cur[k])
            assert abs(cur[k] - prev[k]) <= bound[k], (step, k, cur[k], prev[k])
        prev = cur


# ---------------------------------------------------------------------------
# 互斥规则：任一时刻只有一个生效天气
# ---------------------------------------------------------------------------
def test_mutex_single_active_name_under_random_ops():
    rng = random.Random(424242)
    names = ["clear", "rain", "storm", "snow"]
    wb = WeatherBlend({n: float(i) for i, n in enumerate(names)}, 1.5)
    for _ in range(1000):
        chosen = rng.choice(names)
        wb.set(chosen)
        wb.tick(rng.random() * 2.0)
        active = wb.active()
        # active 永远是单个合法字符串，且等于最近一次选择的目标。
        assert isinstance(active, str)
        assert active in names
        assert active == chosen
        weights = wb.weights()
        assert set(weights) == set(names)
        assert abs(sum(weights.values()) - 1.0) < 1e-12
        assert all(0.0 <= w <= 1.0 for w in weights.values())


def test_mutex_after_full_transition_only_target_effective():
    states = {"clear": {"rain_amount": 0.0, "sun_amount": 1.0},
              "rain": {"rain_amount": 1.0, "sun_amount": 0.0}}
    wb = WeatherBlend(states, 1.0)
    wb.set("rain")
    wb.tick(1.0)
    assert wb.active() == "rain"
    assert wb.params() == {"rain_amount": 1.0, "sun_amount": 0.0}
    assert wb.weights() == {"clear": 0.0, "rain": 1.0}


# ---------------------------------------------------------------------------
# 同天气重复切换幂等
# ---------------------------------------------------------------------------
def test_repeated_same_target_is_idempotent_mid_transition():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb.set("rain")
    wb.tick(0.37)
    params_before = wb.params()
    progress_before = wb.progress()
    elapsed_before = wb.elapsed()

    for _ in range(50):
        assert wb.set("rain") is False

    assert wb.params() == params_before
    assert wb.progress() == progress_before
    assert wb.elapsed() == elapsed_before
    assert wb.active() == "rain"


def test_double_switch_equals_single_switch_end_to_end():
    def run(repeat):
        wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
        first = wb.set("rain")
        second = wb.set("rain") if repeat else None
        wb.tick(1.0)
        wb.tick(0.5)
        return first, second, wb.active(), wb.progress(), wb.params()

    single = run(False)
    double = run(True)
    assert single[0] is True
    assert double[1] is False
    assert single[2:] == double[2:]


def test_repeated_set_at_start_does_not_restart_timeline():
    wb_a = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb_a.set("rain")
    wb_a.set("rain")
    wb_a.tick(0.25)

    wb_b = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    wb_b.set("rain")
    wb_b.tick(0.25)
    assert wb_a.params() == wb_b.params()
    assert wb_a.progress() == wb_b.progress()


# ---------------------------------------------------------------------------
# 性能：10 万次推进 ≤ 500 ms
# ---------------------------------------------------------------------------
def test_100k_ticks_within_500ms():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0, "storm": 2.0}, 1.0)
    wb.set("rain")
    # 预热，排除首次调用/缓存影响。
    for _ in range(1000):
        wb.tick(1e-3)

    wb = WeatherBlend({"clear": 0.0, "rain": 1.0, "storm": 2.0}, 1.0)
    wb.set("rain")
    start = time.perf_counter()
    for _ in range(100_000):
        wb.tick(1e-3)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 500.0, "100k ticks took %.1f ms" % elapsed_ms
    # 结果仍可观测、状态机健康。
    assert wb.active() == "rain"
    assert wb.progress() == 1.0


def test_100k_ticks_with_params_within_500ms():
    states = {
        "clear": {"a": 0.0, "b": 1.0, "c": 2.0},
        "rain": {"a": 1.0, "b": 0.0, "c": 1.0},
        "storm": {"a": 2.0, "b": 2.0, "c": 0.0},
    }
    wb = WeatherBlend(states, 2.0)
    wb.set("rain")
    start = time.perf_counter()
    for _ in range(100_000):
        wb.tick(0.01)
        _ = wb.params()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 500.0, "100k tick+params took %.1f ms" % elapsed_ms


# ---------------------------------------------------------------------------
# 可区分报错：非法天气名 vs 非法过渡时长 vs 非法步长
# ---------------------------------------------------------------------------
def _exc_type(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - 测试需要分类任意异常
        return type(exc)
    return None


def test_bad_weather_name_is_distinct_error_type():
    wb = WeatherBlend({"clear": 0.0, "rain": 1.0}, 2.0)
    assert _exc_type(lambda: wb.set("bogus")) is InvalidWeatherNameError
    for bad in ("", "CLEAR", "rain ", None, 42, ["rain"], object()):
        assert _exc_type(lambda b=bad: wb.set(b)) is InvalidWeatherNameError, bad
    # 仍然是 ValueError，仓库冒烟的 _raises(ValueError) 能捕获。
    assert issubclass(InvalidWeatherNameError, ValueError)
    assert issubclass(InvalidWeatherNameError, WeatherBlendError)


@pytest.mark.parametrize("bad_duration", [0.0, -1.0, -0.01, float("nan"),
                                          float("inf"), -float("inf"), "2", None, True])
def test_bad_duration_is_distinct_error_type(bad_duration):
    assert _exc_type(lambda: WeatherBlend({"a": 0.0}, bad_duration)) is \
        InvalidDurationError, repr(bad_duration)
    assert issubclass(InvalidDurationError, ValueError)


@pytest.mark.parametrize("bad_dt", [-1.0, -0.5, float("nan"), float("inf"),
                                    "0.1", None, True])
def test_bad_tick_is_distinct_error_type(bad_dt):
    wb = WeatherBlend({"a": 0.0}, 1.0)
    assert _exc_type(lambda: wb.tick(bad_dt)) is InvalidTickError, repr(bad_dt)
    assert issubclass(InvalidTickError, ValueError)


def test_error_categories_are_mutually_distinct():
    t_name = _exc_type(lambda: WeatherBlend({"a": 0.0}, 2.0).set("nope"))
    t_duration = _exc_type(lambda: WeatherBlend({"a": 0.0}, 0.0))
    t_tick = _exc_type(lambda: WeatherBlend({"a": 0.0}, 1.0).tick(-1.0))
    assert t_name is InvalidWeatherNameError
    assert t_duration is InvalidDurationError
    assert t_tick is InvalidTickError
    assert len({t_name, t_duration, t_tick}) == 3
    # 三类异常共享同一 ValueError 基类谱系。
    assert all(issubclass(t, ValueError) for t in (t_name, t_duration, t_tick))


def test_pytest_raises_distinct_types_and_aliases_exported():
    wb = WeatherBlend({"clear": 0.0}, 1.0)
    with pytest.raises(InvalidWeatherNameError):
        wb.set("missing")
    with pytest.raises(InvalidDurationError):
        WeatherBlend({"clear": 0.0}, -3.0)
    with pytest.raises(InvalidTickError):
        wb.tick(-0.001)

    # 包内别名指向同一类型，便于不同命名习惯的调用方捕获。
    assert weatherblend.InvalidWeatherError is InvalidWeatherNameError
    assert weatherblend.UnknownWeatherError is InvalidWeatherNameError
    assert weatherblend.WeatherNameError is InvalidWeatherNameError
    assert weatherblend.BadWeatherError is InvalidWeatherNameError
    assert weatherblend.DurationError is InvalidDurationError
    assert weatherblend.BadDurationError is InvalidDurationError
    assert weatherblend.TickError is InvalidTickError
    assert weatherblend.BadTickError is InvalidTickError
    assert weatherblend.WeatherBlendError is WeatherBlendError
    assert weatherblend.lerp is lerp


def test_bad_states_mapping_raises_value_error():
    assert _exc_type(lambda: WeatherBlend({}, 1.0)) is weatherblend.InvalidStateSpecError
    assert _exc_type(lambda: WeatherBlend([("a", 0.0)], 1.0)) is \
        weatherblend.InvalidStateSpecError
    assert _exc_type(lambda: WeatherBlend({"a": "not-a-number"}, 1.0)) is \
        weatherblend.InvalidStateSpecError
    assert issubclass(weatherblend.InvalidStateSpecError, ValueError)
