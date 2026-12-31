"""CL2015. Public controls and read-only checks on archived local comparisons."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import rival_window as actor
from scripts.continual import rival_window_player as player
from scripts.continual import rival_window_score as score


def test_missing_and_inbound_packets_cannot_teach_depth():
    f = [.14, .96, .37, .27, -3.5, .3]
    memory = actor.Memory()
    for packet in (None, [], [0., -.3, 1., 0., -4., 1.], [0., -.4, .77, 0., 2., 1.],
                   [0., -.2, 1., 0., 3., np.nan], [0., .1, 1., 0., 3., 1.]):
        value = actor.depth(packet)
        assert value is None
        memory.record(f, value)
    assert memory.predict(f) == .44 and memory.count == 0
    value = actor.depth([0., -.3, 1., 0., 3., 1.])
    assert .44 < value < 1.55
    memory.record(f, value)
    assert .44 < memory.predict(f) < value and memory.count == 1


def test_change_after_one_visible_result_and_reset():
    f = np.array([.14, .96, .37, .27, -3.5, .3])
    carry = actor.Memory()
    reset = actor.Memory()
    before = actor.strengths(f, carry, reset)
    assert before["carry"] == before["frozen"] == before["reset"]
    carry.record(f, .24)
    later = actor.strengths(f, carry, reset)
    assert later["stock"] == 0.
    assert later["reset"] == later["frozen"] < later["carry"] <= 1.
    assert later["brief"] == later["carry"] == -later["reverse"]
    assert carry.weight(f * [-1, 1, 1, -1, 1, 1]) == later["carry"]


@pytest.mark.parametrize("brief", [True, False])
def test_balanced_pulse_meets_the_old_reference_before_clipping(brief):
    w = actor.window(21.5, brief)
    assert w.shape == (46,) and w.min() < 0.
    assert abs(w[:20].sum()) < 1.e-12
    np.testing.assert_allclose(w[20:22], 1.)
    np.testing.assert_allclose(w[26:], 0.)
    for t in (9., 41., np.nan):
        with pytest.raises(ValueError):
            actor.window(t, brief)


def test_pulse_mirrors_only_pan_and_roll_and_preserves_zero():
    tape = np.zeros((46, 5))
    code = np.r_[np.zeros(10), 22.]
    args = tape, code, np.ones(5), np.ones(5)
    assert actor.command(*args, 0., 1) is tape
    right = actor.command(*args, 1., 1)
    left = actor.command(*args, 1., -1)
    np.testing.assert_allclose(right * [-1, 1, 1, 1, -1], left)
    assert abs(right).max() == .8 and not tape.any()
    for strength, side in ((1.01, 1), (np.nan, 1), (1., 0)):
        with pytest.raises(ValueError):
            actor.command(*args, strength, side)


def test_pending_or_nonwide_commands_remain_untouched():
    for branch, trigger, x in (("wide", 0, .14), ("low", None, .14),
                               ("wide", None, .18), ("wide", None, -.18)):
        stub = SimpleNamespace(branch=branch, move=SimpleNamespace(trigger=trigger))
        assert not player.change(stub, [x], None)


def test_extension_applies_offset_only_below_clock_boundary_and_keeps_old_drive_on_expiry():
    limits = np.array([[.05]*5, [-2.]*5, [2.]*5])
    code = np.r_[np.zeros(10), 22.]
    offset = np.r_[1., np.zeros(9), 1.]
    strike = player.live.Strike(np.full(5, .001), offset)

    class Base:
        def __init__(self, ordinary, models):
            assert models == "acquired"
            wide = SimpleNamespace(read=lambda *args: code.copy())
            self.models = SimpleNamespace(wide=wide, normal=None)
            self.practice = SimpleNamespace(direction=np.zeros(11))
            self.mode = "stock"
            self.limits = limits

        def cue(self, t, ref, f):
            self.current = {}
            self.branch = "wide"
            self.move = SimpleNamespace(trigger=None, original="wide", ref=ref,
                                        bridge=False, drive=np.zeros((46, 5)))

    who = player.extend(Base)(None, ("acquired", strike))
    ref = np.zeros(5)
    outputs = []
    for t, kind in ((.4, "brief"), (.3999, "offset")):
        f = np.array([.17, .95, t, 0., -3., .2])
        who.cue(0, ref, f)
        assert who.current == {"medial": kind}
        outputs.append(who.move.drive)
    assert np.any(outputs[0]) and not np.array_equal(*outputs)
    code[10] = 40.9  # Offset would push this valid base meeting beyond 41.
    who.cue(0, ref, f)
    assert not who.current and not who.move.drive.any()


def test_saved_reports_have_matching_hashes_and_recompute_from_public_records():
    expected = json.loads(score.OUT.read_text())
    actual = score.analyze()
    for key in ("panels", "blend", "checks", "pins"):
        assert expected[key] == actual[key]
    assert expected["checks"] == 3246
    reissue = json.loads((score.ROOT / "reissue.json").read_text())
    assert score.pins(reissue["pins"]) == reissue["pins"]
    for panel, checked in (("earlier", 186), ("next", 247)):
        games = reissue["panels"][panel]
        assert len(games) == 24 and sum(r["checked"] for r in games) == checked
        assert max(r["peak"] for r in games) == 0.


def test_blend_saves_are_paired_and_include_reused_forecasts():
    data = score.read(score.ROOT / "blend.json.gz")["panels"]
    cues, saves = [], []
    for panel, expected in (("earlier", (3, 4, 4)), ("next", (3, 6, 5)),
                            ("settle", (2, 3, 2)), ("prior", (3, 3, 3))):
        rows = data[panel]
        stock = np.stack([score.awards(row, "stock") for row in rows])
        frozen = np.stack([score.awards(row, "frozen") for row in rows])
        assert (stock[:, 0].sum(), frozen[:, 0].sum(), frozen.all(axis=1).sum()) == expected
        assert np.all(frozen[:, 0] >= stock[:, 0])
        assert np.all(frozen.all(axis=1) >= stock.all(axis=1))
        for row, a, b in zip(rows, stock, frozen, strict=True):
            cues.append(tuple(row["f"]))
            if b[0] > a[0]:
                saves.append(cues[-1])
    assert (len(cues), len(set(cues))) == (28, 21)
    assert (len(saves), len(set(saves))) == (5, 4)
