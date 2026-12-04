import math

import pytest

import windfield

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
