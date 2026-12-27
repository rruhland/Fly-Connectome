"""CL1883. The side exposure, host stamp and confirmation read are distinct."""
import gzip
import json
import numpy as np
import pytest

from scripts.continual import desk_deadline_clock as clock


def test_clock_uses_logged_exposure_once_keeps_original_confirmation():
    start = .125
    gates = [dict(stamp=t, read=t+.03125, verified=True) for t in (.09375, .25, .50)]
    film = dict(seed=1, detections=[dict(gate=g) for g in gates], local_ms=40., delay_ms=70.)
    # Neither estimated delay nor cadence gets subtracted again.
    receipts = [[g["stamp"], .004, g["stamp"]-.060, g["stamp"]-.040] for g in gates]
    m = dict(lows=[[125., 165.], [375., 445.]])
    row = dict(seed=1, activated=True, actual=[75., 325.], entered=True, kept=m, raw=m)
    seen = clock.simulation(row, film, receipts)
    assert seen["origin"] == start
    assert seen["kept"][0]["mid"] == pytest.approx(75.)
    assert seen["kept"][0]["read"] == 165.
    assert clock.summary([seen], "kept")["lead"][2] == pytest.approx(160.)
    assert clock.summary([seen], "kept", "host")["lead"][2] == 210.
    with pytest.raises(ValueError):
        clock.simulation(row, film, receipts[:-1])


def test_invalid_samples_are_refused():
    for invalid in ([[1., 0., .5, 1.1]], [[1., 0., .9, .8]],
                    [[1., np.nan, .5, .9]], [[1., .01, .5, .9]]*2):
        with pytest.raises(ValueError):
            clock.index(invalid)


def test_inactive_film_has_no_fabricated_low():
    record = dict(seed=1, actual=[], entered=False, activated=False, kept=dict(lows=[]),
                  raw=dict(lows=[]))
    film = dict(seed=1, detections=[], local_ms=40., delay_ms=40.)
    row = clock.simulation(record, film, [])
    d = clock.summary([row], "kept")
    assert d["pairs"] == d["available"] == 0
    assert d["lead"] == [0, None, None, None]


def test_desk_constant_age_moves_lead_but_not_period():
    a = dict(lows=[[100., 180.], [370., 440.]])
    row = dict(seed=1, kept=a, raw=a)
    m = [clock.summary(clock.desktop([row], age), "kept") for age in (10, 40, 70)]
    assert [r["lead"][2] for r in m] == [180., 150., 120.]
    assert all(r["period"][2] == 270. and r["long"] == 1 for r in m)


def test_saved_pairs_retain_host_times_and_explicit_misses():
    old = json.loads(gzip.decompress(clock.HOST.read_bytes()))
    d = json.loads(gzip.decompress((clock.ROOT/"exposure.json.gz").read_bytes()))
    for g, n, absent in (("earlier", 108, 2), ("fresh", 24, 0)):
        for a, b in zip(old["groups"][g], d["groups"][g], strict=True):
            assert a["seed"] == b["seed"]
            for mode in ("kept", "raw"):
                assert a[mode]["lows"] == [[p["host"], p["read"]] for p in b[mode]]
                for p in b[mode]:
                    assert p["first"] <= p["mid"] <= p["last"] <= p["host"] <= p["read"]
        s = d["stats"][g]["kept"]
        assert s["mid"]["pairs"] == n and s["mid"]["missing"] == absent
        assert s["mid"]["wrong"] == 0
        assert s["host"]["wrong"] == old["stats"][g]["kept"]["wrong"]
        assert d["stats"]["desk10"]["kept"]["mid"]["lead"][2] < s["first"]["lead"][1]
