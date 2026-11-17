"""Offline requirements G1 to G4 for gust spec parsing and timing (claude/REQUIREMENTS.md)."""
import numpy as np
import pytest

from gusts import force_at, parse


def test_G1_parse():
    spec = parse("0.02,-0.01,0.005,1.5,0.25")
    assert np.array_equal(spec["force"], [0.02, -0.01, 0.005])
    assert spec["start"] == 1.5 and spec["duration"] == 0.25


@pytest.mark.parametrize("empty", [None, "", "  "])
def test_G2_empty_spec_means_no_gust(empty):
    assert parse(empty) is None
    assert np.array_equal(force_at(None, 1.0), np.zeros(3))


@pytest.mark.parametrize("seed", range(10))
def test_G3_force_only_inside_window(seed):
    rng = np.random.default_rng(seed)
    f, start, dur = rng.uniform(-0.05, 0.05, 3), rng.uniform(0, 10), rng.uniform(0.01, 2)
    spec = parse(",".join(str(v) for v in [*f, start, dur]))
    for t in rng.uniform(0, 13, 300):
        expected = f if start <= t < start + dur else np.zeros(3)
        assert np.allclose(force_at(spec, t), expected, rtol=0, atol=1e-15)
    assert np.allclose(force_at(spec, start), f)
    assert np.array_equal(force_at(spec, start + dur), np.zeros(3))


@pytest.mark.parametrize("bad", ["0.02,0,0,1", "a,b,c,d,e", "0,0,0,1,-0.5", "0,0,0,-1,0.5"])
def test_G4_malformed_spec_raises(bad):
    with pytest.raises(ValueError):
        parse(bad)
