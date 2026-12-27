"""CL1937. Exact command rejoin and timing-credit regression checks."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import rate_exchange as exchange, rate_exchange_report as report


def read(name):
    return json.loads(gzip.decompress((report.ROOT/name).read_bytes()))


def test_complete_unit_neighborhood_and_return():
    tape = np.zeros((8, 5))
    limits = np.array([[4, 0.]]*5)
    batch, t, shifts = exchange.neighborhood(tape, 2, np.zeros(3), limits)
    assert len(t) == 1+26*3 and t[0] == -1
    for u, j, change in zip(batch[1:], t[1:], shifts[1:], strict=True):
        np.testing.assert_array_equal(u[j, 1:4], change)
        np.testing.assert_array_equal(u[:j], tape[:j])
        np.testing.assert_array_equal(u[j+1:], tape[j+1:])
        np.testing.assert_array_equal(np.diff(u[j-1:j+3, 1:4], axis=0),
                                      [change, -change, np.zeros(3)])


def test_cap_and_braking():
    tape = np.zeros((1, 4, 5))
    tape[0, 2:, 2] = 6
    assert exchange.admissible(tape, 2, np.zeros(3), np.array([[7, 0.]])).all()
    assert not exchange.admissible(tape, 2, np.zeros(3), np.array([[7, .1]])).any()
    tape[0, :2, 2] = 28
    tape[0, 2:, 2] = 34
    # Position is still legal but a six-count move into the limit cannot brake.
    assert not exchange.admissible(tape, 2, np.array([0, 28, 0]), np.array([[7, 0.]])).any()
    with pytest.raises(ValueError):
        exchange.neighborhood(tape[0], 2, np.array([0, 28, 0]), np.array([[7, 0.]]))


def test_held_response_uses_last_common_body():
    x = np.ones((6, 35))
    cmd = np.zeros((1, 8, 5))
    cmd[0, 3, 1:4] = [1, 0, -1]
    body = np.full((8, 3), .45)
    body[3] = .77
    held, = exchange.intervene(x, cmd, 2, np.array([3]), body)
    np.testing.assert_array_equal(held[:1], x[:1])
    np.testing.assert_allclose(held[1:4, 2::11], [[1, 0, -1], [-1, 0, 1], [0, 0, 0]])
    np.testing.assert_allclose(held[4:, 2::11], 2)
    np.testing.assert_allclose(held[1:, 3::11], 0)
    body[4:] = -1
    np.testing.assert_array_equal(held, exchange.intervene(x, cmd, 2, np.array([3]), body)[0])
    with pytest.raises(ValueError):
        exchange.intervene(x, cmd, 2, np.array([6]))


def test_robustness_and_cost_are_separate():
    low = np.array([[1, 1, 1, 1, 1, 1, 2]]+[[3]*7]*4)
    high = low.copy()
    high[2, 0] = 0
    motion = np.ones((5, 7))
    motion[3, -1] = 2
    motion[4, 5] = 2
    robust, strict = exchange.protected(low, high, motion)
    assert robust.tolist() == [False, True, False, True, True]
    assert strict.tolist() == [False, True, False, False, False]


def test_aggregate_and_controls():
    primary, trigger = read("results.json.gz"), read("trigger.json.gz")
    summary = report.summary(primary, trigger)
    assert json.loads(json.dumps(summary, default=lambda x: x.tolist())) == json.loads(
        (report.ROOT/"summary.json").read_bytes())
    assert sum(len(c) for c in primary["inactive"].values()) == 4
    for key in ("CL1916", "CL1925"):
        g = summary[key]
        assert g["exchange"]["base"]["total"] == g["mixed"]["original"]["live"]["total"]
        assert g["exchange"]["anytime"]["protected"] == 0
        assert g["mixed"]["confirm"]["live"]["total"] == g["mixed"]["confirm"]["tape"]["total"]


def test_crossed_timing_attribution():
    data = read("trigger.json.gz")
    cases = [a for a in data["crossed"] if a["robust"]]
    assert {(a["seed"], a["law"]) for a in cases} == {(192515, "speed"), (192517, "speed")}
    for a in cases:
        base, clock, command, both = a["low"]
        assert base == command and clock == both and min(clock) > min(base)
        assert a["shift"] == [-1, 0, 0]


def test_input_pins():
    from hashlib import sha256
    for filename in ("results.json.gz", "trigger.json.gz"):
        pins = read(filename)["pins"]
        assert all(sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in pins.items())
