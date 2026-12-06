"""题面约束级测试：状态机 / 插值精度 / 无跳变 / 互斥 / 幂等 / 性能 / 可区分报错。

与 tests/test_core.py 的 15 条冒烟用例互补；每条题面约束都可在此被独立观测。
仅使用标准库。
"""

import math
import random
import time

import pytest

import weatherblend
from weatherblend import (
    InvalidDurationError,
    InvalidTickError,
    InvalidWeatherConfigError,
    InvalidWeatherNameError,
    WeatherBlend,
)


# ---------------------------------------------------------------------- #
# 测试夹具与工具
# ---------------------------------------------------------------------- #
def make_scalar(duration=2.0):
    return WeatherBlend({"clear": 0.0, "rain": 1.0}, duration)


def make_multi(duration=4.0):
    return WeatherBlend(
        {
            "clear": {"wind": 0.1, "rain": 0.0, "fog": 0.0},
            "rain": {"wind": 0.8, "rain": 1.0, "fog": 0.2},
            "fog": {"wind": 0.3, "rain": 0.1, "fog": 0.9},
        },
        duration,
    )


def value(w):
    """标量模式下的唯一参数值。"""
    p = w.params()
    assert set(p) == {"value"}
    return p["value"]


def assert_between(x, lo, hi):
    assert lo - 1e-12 <= x <= hi + 1e-12


# ---------------------------------------------------------------------- #
# 1. 基本状态机语义
# ---------------------------------------------------------------------- #
class TestStateMachine:
    def test_initial_state_is_first_declared(self):
        w = make_scalar()
        assert w.active() == "clear"
        assert w.progress() == 1.0
        assert value(w) == 0.0

    def test_set_returns_true_and_changes_target(self):
        w = make_scalar()
        assert w.set("rain") is True
        assert w.active() == "rain"
        assert w.progress() == 0.0
        # 切换瞬间参数保持原值（锚点起跳）。
        assert value(w) == 0.0

    def test_progress_moves_with_ticks(self):
        w = make_scalar()
        w.set("rain")
        w.tick(0.5)
        assert w.progress() == pytest.approx(0.25)
        w.tick(1.0)
        assert w.progress() == pytest.approx(0.75)

    def test_tick_capped_at_duration(self):
        w = make_scalar()
        w.set("rain")
        w.tick(999.0)
        assert w.progress() == 1.0
        # 越过终点后再推进仍是空闲态，不报错。
        w.tick(1.0)
        assert w.progress() == 1.0

    def test_zero_tick_is_allowed(self):
        w = make_scalar()
        w.set("rain")
        w.tick(0.0)
        assert w.progress() == 0.0

    def test_endpoint_snaps_exactly_to_target(self):
        w = make_scalar()
        w.set("rain")
        w.tick(2.0)
        assert value(w) == 1.0
        assert w.params() == {"value": 1.0}

    def test_multi_param_keys_and_initial_vector(self):
        w = make_multi()
        assert set(w.params()) == {"wind", "rain", "fog"}
        assert w.params() == {"wind": 0.1, "rain": 0.0, "fog": 0.0}

    def test_missing_key_defaults_to_zero(self):
        w = WeatherBlend(
            {"a": {"x": 1.0}, "b": {"y": 2.0}}, 1.0
        )
        assert w.params() == {"x": 1.0, "y": 0.0}
        w.set("b")
        w.tick(1.0)
        assert w.params() == {"x": 0.0, "y": 2.0}


# ---------------------------------------------------------------------- #
# 2. 参数插值与解析式一致（<= 1e-9）
# ---------------------------------------------------------------------- #
class TestInterpolationAccuracy:
    @pytest.mark.parametrize("dt", [0.01, 0.1, 0.3, 0.37, 0.5, 1.25, 2.0])
    def test_scalar_matches_analytic_formula(self, dt):
        duration = 2.0
        w = make_scalar(duration)
        w.set("rain")
        w.tick(dt)
        # 独立解析式（不直接复用实现里的 a+(b-a)*s 写法）。
        s = min(dt, duration) / duration
        expected = 0.0 * (1.0 - s) + 1.0 * s
        assert abs(value(w) - expected) <= 1e-9

    def test_multi_param_each_component_matches_analytic(self):
        duration = 4.0
        w = make_multi(duration)
        start = {"wind": 0.1, "rain": 0.0, "fog": 0.0}
        end = {"wind": 0.8, "rain": 1.0, "fog": 0.2}
        w.set("rain")
        w.tick(1.5)
        s = 1.5 / duration
        got = w.params()
        for key in ("wind", "rain", "fog"):
            expected = start[key] + (end[key] - start[key]) * s
            assert abs(got[key] - expected) <= 1e-9

    def test_full_path_against_analytic_schedule(self):
        duration = 3.0
        w = WeatherBlend({"a": 2.0, "b": 7.0}, duration)
        w.set("b")
        elapsed = 0.0
        for _ in range(37):
            elapsed = min(duration, elapsed + 0.083)
            w.tick(0.083)
            s = min(elapsed, duration) / duration
            expected = 2.0 + 5.0 * s
            assert abs(value(w) - expected) <= 1e-9
        assert value(w) == 7.0

    def test_lerp_is_exact_at_endpoints(self):
        w = make_scalar()
        w.set("rain")
        assert value(w) == 0.0
        w.tick(2.0)
        assert value(w) == 1.0


# ---------------------------------------------------------------------- #
# 3. 过渡期间不得跳变（相邻帧差有上界，可测）
# ---------------------------------------------------------------------- #
class TestNoJumps:
    def test_set_does_not_jump_at_switch_instant(self):
        w = make_multi()
        w.set("rain")
        w.tick(1.0)
        before = w.params()
        # 过渡中途再次切换，瞬间参数必须与切换前逐分量相等。
        assert w.set("fog") is True
        after = w.params()
        assert after == before

    def test_frame_delta_bounded_under_constant_step(self):
        duration = 5.0
        w = WeatherBlend({"a": 0.0, "b": 10.0}, duration)
        w.set("b")
        dt = 0.1
        prev = value(w)
        for _ in range(60):
            w.tick(dt)
            cur = value(w)
            s_step = dt / duration
            # 理论上界 = 每帧进度 × 参数跨度，留浮点余量。
            assert cur - prev <= 10.0 * s_step + 1e-12
            prev = cur

    def test_frame_delta_bounded_under_random_retargets(self):
        duration = 2.0
        states = {
            "a": {"x": 0.0, "y": 0.0},
            "b": {"x": 5.0, "y": -3.0},
            "c": {"x": -4.0, "y": 8.0},
        }
        # Lipschitz 上界必须按各分量自身的状态跨度分别计算。
        spans = {
            key: max(spec[key] for spec in states.values())
            - min(spec[key] for spec in states.values())
            for key in ("x", "y")
        }
        w = WeatherBlend(states, duration)
        rng = random.Random(20261206)
        dt = 0.05
        prev = w.params()
        names = list(states)
        for _ in range(200):
            if rng.random() < 0.3:
                w.set(rng.choice(names))
            w.tick(dt)
            cur = w.params()
            # set 同帧参数完全相等；之后每帧 |Δ| ≤ 该分量跨度 × 每帧进度。
            for key in cur:
                assert abs(cur[key] - prev[key]) <= spans[key] * (dt / duration) + 1e-12
            prev = cur

    def test_monotonic_interpolation_without_retarget(self):
        w = make_scalar()
        w.set("rain")
        seq = []
        for _ in range(20):
            w.tick(0.1)
            seq.append(value(w))
        assert seq == sorted(seq)
        # 严格递增（尚未到终点）。
        assert all(b > a for a, b in zip(seq, seq[1:]))


# ---------------------------------------------------------------------- #
# 4. 互斥天气不得同时生效（可测）
# ---------------------------------------------------------------------- #
class TestMutualExclusion:
    def test_active_is_always_a_single_known_name(self):
        w = make_multi()
        rng = random.Random(42)
        names = ["clear", "rain", "fog"]
        for _ in range(100):
            w.set(rng.choice(names))
            w.tick(0.13)
            assert isinstance(w.active(), str)
            assert w.active() in names

    def test_only_one_full_weight_state_at_any_time(self):
        w = make_multi()
        w.set("rain")
        for _ in range(40):
            w.tick(0.1)
            p = w.params()
            # 混合值始终落在各状态参数构成的凸包内，不可能有两个状态同时满权。
            for key, val in p.items():
                lo = min(spec[key] for spec in [
                    {"wind": 0.1, "rain": 0.0, "fog": 0.0},
                    {"wind": 0.8, "rain": 1.0, "fog": 0.2},
                    {"wind": 0.3, "rain": 0.1, "fog": 0.9},
                ])
                hi = max(spec[key] for spec in [
                    {"wind": 0.1, "rain": 0.0, "fog": 0.0},
                    {"wind": 0.8, "rain": 1.0, "fog": 0.2},
                    {"wind": 0.3, "rain": 0.1, "fog": 0.9},
                ])
                assert_between(val, lo, hi)

    def test_idle_params_equal_exactly_one_state(self):
        w = make_multi()
        for name, spec in [
            ("clear", {"wind": 0.1, "rain": 0.0, "fog": 0.0}),
            ("rain", {"wind": 0.8, "rain": 1.0, "fog": 0.2}),
            ("fog", {"wind": 0.3, "rain": 0.1, "fog": 0.9}),
        ]:
            w.set(name)
            w.tick(4.0)
            assert w.active() == name
            assert w.params() == spec

    def test_no_two_targets_ever_reported(self):
        # active() 结构上只返回单个字符串，不存在返回集合/元组的路径。
        w = make_scalar()
        w.set("rain")
        w.set("clear")
        assert w.active() == "clear"
        assert not isinstance(w.active(), (list, tuple, set, dict))


# ---------------------------------------------------------------------- #
# 5. 同天气重复切换必须幂等（可测）
# ---------------------------------------------------------------------- #
class TestIdempotence:
    def test_repeated_set_returns_false_and_keeps_progress(self):
        w = make_scalar()
        assert w.set("rain") is True
        w.tick(0.5)
        assert w.set("rain") is False
        assert w.set("rain") is False
        assert w.progress() == pytest.approx(0.25)

    def test_repeated_set_does_not_change_params(self):
        w = make_multi()
        w.set("rain")
        w.tick(1.0)
        before = w.params()
        w.set("rain")
        w.set("rain")
        assert w.params() == before

    def test_repeated_set_when_idle_is_noop(self):
        w = make_scalar()
        assert w.set("clear") is False
        assert value(w) == 0.0
        assert w.progress() == 1.0

    def test_idempotent_runs_identical(self):
        def run():
            w = make_scalar()
            w.set("rain")
            w.tick(0.4)
            w.set("rain")
            w.tick(0.6)
            w.set("rain")
            return (w.active(), w.progress(), w.params())

        assert run() == run() == run()

    def test_set_back_then_forward_again_still_works(self):
        w = make_scalar()
        w.set("rain")
        w.tick(1.0)
        w.set("clear")
        w.tick(1.0)
        assert w.active() == "clear"
        # 再次正向切换应从当前值平滑起跳。
        snapshot = value(w)
        w.set("rain")
        assert value(w) == snapshot


# ---------------------------------------------------------------------- #
# 6. 10 万次推进不超过 500 ms
# ---------------------------------------------------------------------- #
class TestPerformance:
    def test_100k_ticks_under_500ms(self):
        w = make_scalar(1.0)
        w.set("rain")
        start = time.perf_counter()
        for _ in range(100_000):
            w.tick(0.01)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 500.0, "10 万次推进耗时 %.1f ms" % elapsed_ms

    def test_100k_ticks_with_param_reads_under_500ms(self):
        w = make_multi(1.0)
        w.set("fog")
        start = time.perf_counter()
        for _ in range(100_000):
            w.tick(0.01)
            w.params()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 500.0, "10 万次推进+取参耗时 %.1f ms" % elapsed_ms


# ---------------------------------------------------------------------- #
# 7. 非法天气名与非法过渡时长可区分报错
# ---------------------------------------------------------------------- #
class TestDistinguishableErrors:
    def test_bad_weather_name_raises_named_error(self):
        w = make_scalar()
        with pytest.raises(InvalidWeatherNameError):
            w.set("snow")
        with pytest.raises(InvalidWeatherNameError):
            w.set(123)
        with pytest.raises(InvalidWeatherNameError):
            w.set(None)

    def test_bad_duration_raises_named_error(self):
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, 0.0)
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, -1.0)
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, float("nan"))
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, float("inf"))
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, "2.0")

    def test_bad_tick_raises_named_error(self):
        w = make_scalar()
        with pytest.raises(InvalidTickError):
            w.tick(-0.01)
        with pytest.raises(InvalidTickError):
            w.tick(float("nan"))
        with pytest.raises(InvalidTickError):
            w.tick("0.1")

    def test_error_classes_are_distinguishable(self):
        # 三类错误彼此独立，且都是 ValueError。
        assert issubclass(InvalidWeatherNameError, ValueError)
        assert issubclass(InvalidDurationError, ValueError)
        assert issubclass(InvalidTickError, ValueError)
        assert InvalidWeatherNameError is not InvalidDurationError
        assert InvalidDurationError is not InvalidTickError
        assert InvalidWeatherNameError is not InvalidTickError

        w = make_scalar()
        with pytest.raises(ValueError) as name_info:
            w.set("nope")
        with pytest.raises(ValueError) as dur_info:
            WeatherBlend({"a": 0.0}, 0)
        with pytest.raises(ValueError) as tick_info:
            w.tick(-1)
        assert type(name_info.value) is InvalidWeatherNameError
        assert type(dur_info.value) is InvalidDurationError
        assert type(tick_info.value) is InvalidTickError

    def test_bad_config_raises_config_error(self):
        with pytest.raises(InvalidWeatherConfigError):
            WeatherBlend({}, 1.0)
        with pytest.raises(InvalidWeatherConfigError):
            WeatherBlend({"a": "not-a-number"}, 1.0)
        with pytest.raises(InvalidWeatherConfigError):
            WeatherBlend({"a": 1.0, "b": {"x": 1.0}}, 1.0)
        with pytest.raises(InvalidWeatherConfigError):
            WeatherBlend({"a": {"x": float("nan")}}, 1.0)

    def test_boolean_rejected_as_number(self):
        with pytest.raises(InvalidDurationError):
            WeatherBlend({"a": 0.0}, True)
        w = make_scalar()
        with pytest.raises(InvalidTickError):
            w.tick(True)


# ---------------------------------------------------------------------- #
# 8. 确定性与不可变性
# ---------------------------------------------------------------------- #
class TestDeterminism:
    def test_deterministic_across_instances(self):
        def build():
            w = make_multi()
            w.set("rain")
            w.tick(0.7)
            w.set("fog")
            w.tick(1.1)
            return w.params()

        assert build() == build()

    def test_params_returns_fresh_snapshot(self):
        w = make_multi()
        w.set("rain")
        p1 = w.params()
        p2 = w.params()
        assert p1 == p2
        assert p1 is not p2
        p1["wind"] = 999.0
        assert w.params()["wind"] != 999.0

    def test_integer_durations_accepted_as_floats(self):
        w = WeatherBlend({"a": 0, "b": 4}, 2)
        w.set("b")
        w.tick(1)
        assert value(w) == pytest.approx(2.0)
        assert isinstance(value(w), float)
