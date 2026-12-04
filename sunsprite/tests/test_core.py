import math

import pytest

import sunsprite

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return sunsprite.SunSprite(0.01, 4.0)

CASES = [
    ("brightness", lambda: isinstance(_s().brightness(1.0, 0.0), float)),
    ("edge", lambda: isinstance(_s().disc_edge(), float)),
    ("occluded", lambda: _s().brightness(1.0, 1.0) == 0.0),
    ("monotone", lambda: _s().brightness(1.0, 0.2) >= _s().brightness(1.0, 0.8)),
    ("halo", lambda: isinstance(_s().halo_profile(2.0), float)),
    ("bad_diameter", lambda: _raises(lambda: sunsprite.SunSprite(0.0, 4.0))),
    ("bad_halo", lambda: _raises(lambda: sunsprite.SunSprite(0.01, 0.0))),
    ("bad_occ", lambda: _raises(lambda: _s().brightness(1.0, 1.5))),
    ("type", lambda: isinstance(_s().brightness(1.0, 0.0), float)),
    ("det", lambda: _s().brightness(1.0, 0.5) == _s().brightness(1.0, 0.5)),
    ("nan", lambda: _raises(lambda: _s().brightness(float('nan'), 0.0))),
    ("no_mut", lambda: _s().brightness(0.9, 0.1) is not None),
    ("edge_type", lambda: isinstance(_s().disc_edge(), float)),
    ("halo_type", lambda: isinstance(_s().halo_profile(1.0), float)),
    ("float", lambda: isinstance(_s().brightness(0.95, 0.1), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
