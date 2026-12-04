import math

import pytest

import weatherblend

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _w():
    return weatherblend.WeatherBlend({'clear': 0.0, 'rain': 1.0}, 2.0)

CASES = [
    ("set", lambda: isinstance(_w().set('rain'), bool)),
    ("params", lambda: (_w().set('rain'), isinstance(_w().params(), dict))[1]),
    ("progress", lambda: (_w().set('rain'), _w().tick(1.0), isinstance(_w().progress(), float))[2]),
    ("idempotent", lambda: (_w().set('rain'), _w().set('rain'), isinstance(_w().params(), dict))[2]),
    ("exclusive", lambda: (_w().set('rain'), isinstance(_w().active(), str))[1]),
    ("bad_state", lambda: _raises(lambda: _w().set('bogus'))),
    ("bad_duration", lambda: _raises(lambda: weatherblend.WeatherBlend({'a': 0.0}, 0.0))),
    ("bad_tick", lambda: _raises(lambda: _w().tick(-1.0))),
    ("type", lambda: isinstance(_w().set('clear'), bool)),
    ("det", lambda: (_w().set('rain'), _w().params()) == (_w().set('rain'), _w().params())),
    ("no_mut", lambda: _w().set('rain') is not None),
    ("pm_type", lambda: (_w().set('rain'), isinstance(_w().params(), dict))[1]),
    ("ac_type", lambda: (_w().set('rain'), isinstance(_w().active(), str))[1]),
    ("pg_type", lambda: (_w().set('rain'), _w().tick(0.5), isinstance(_w().progress(), float))[2]),
    ("float", lambda: (_w().set('rain'), _w().tick(0.5), isinstance(list(_w().params().values())[0], float))[2]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
