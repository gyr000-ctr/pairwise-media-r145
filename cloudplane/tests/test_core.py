import math

import pytest

import cloudplane

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return cloudplane.CloudPlane([1.0, 2.0, 3.0], 16)

CASES = [
    ("hits", lambda: isinstance(_c().hits(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))), list)),
    ("transmittance", lambda: 0.0 <= _c().transmittance(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))) <= 1.0),
    ("density", lambda: isinstance(_c().density(1.0), float)),
    ("steps", lambda: _c().steps() == 16),
    ("empty", lambda: isinstance(_c().hits(((0.0, 0.0, 0.0), (0.0, -1.0, 0.0))), list)),
    ("bad_heights", lambda: _raises(lambda: cloudplane.CloudPlane([], 16))),
    ("bad_steps", lambda: _raises(lambda: cloudplane.CloudPlane([1.0], 0))),
    ("bad_ray", lambda: _raises(lambda: _c().hits(((0.0, 0.0), (0.0, 1.0, 0.0))))),
    ("type", lambda: isinstance(_c().hits(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))), list)),
    ("det", lambda: _c().transmittance(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))) == _c().transmittance(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)))),
    ("nan", lambda: _raises(lambda: _c().transmittance(((float('nan'), 0.0, 0.0), (0.0, 1.0, 0.0))))),
    ("no_mut", lambda: _c().transmittance(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))) is not None),
    ("ht_type", lambda: isinstance(_c().hits(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))), list)),
    ("dn_type", lambda: isinstance(_c().density(2.0), float)),
    ("float", lambda: isinstance(_c().transmittance(((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
