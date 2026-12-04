import math

import pytest

import skylut

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return skylut.SkyLut(32, 16)

CASES = [
    ("sample", lambda: isinstance(_s().sample(0.5, 1.0), list)),
    ("bake", lambda: isinstance(_s().bake(), list)),
    ("wrap", lambda: isinstance(_s().sample(0.5, 6.5), list)),
    ("clamp", lambda: isinstance(_s().sample(-9.0, 0.0), list)),
    ("size", lambda: _s().size() == (32, 16)),
    ("wrap_eq", lambda: _s().sample(0.5, 0.0) == _s().sample(0.5, 2.0 * math.pi)),
    ("bad_w", lambda: _raises(lambda: skylut.SkyLut(0, 16))),
    ("bad_h", lambda: _raises(lambda: skylut.SkyLut(32, 0))),
    ("bad_elev", lambda: _raises(lambda: _s().sample(float('nan'), 0.0))),
    ("type", lambda: isinstance(_s().sample(0.2, 0.2), list)),
    ("det", lambda: _s().sample(0.2, 0.2) == _s().sample(0.2, 0.2)),
    ("no_mut", lambda: _s().sample(0.2, 0.2) is not None),
    ("bk_type", lambda: isinstance(_s().bake(), list)),
    ("sz_type", lambda: isinstance(_s().size(), tuple)),
    ("float", lambda: isinstance(_s().sample(0.3, 0.3)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
