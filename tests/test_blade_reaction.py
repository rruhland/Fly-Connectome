import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import blade_reaction as model, blade_reaction_score as score


def test_velocity_jump_conserves_momentum_and_dissipates_energy():
    modes = [(SimpleNamespace(speed=.3, offset=.002), .45), (SimpleNamespace(speed=-.1, offset=0.), .22)]
    blade = sum(m.speed*w for m, w in modes)
    e = .62
    v = -1.71
    delta = (1.+e)*(blade-v)
    jump = model.react(modes, delta, e)
    new = sum(m.speed*w for m,w in modes)
    assert new-blade == pytest.approx(jump)
    assert model.RATIO*(v+delta)+new == pytest.approx(model.RATIO*v+blade)
    assert model.RATIO*(v+delta)**2+new**2 < model.RATIO*v*v+blade**2
    assert [m.offset for m,_ in modes] == [.002, 0.]


@pytest.mark.parametrize(("gain", "normal", "e"), [(0.,1.,.6), (.1,-1.,.6), (.2,1.,.98)])
def test_reject_nonpassive_or_missing_modes(gain, normal, e):
    with pytest.raises(ValueError):
        model.react([(SimpleNamespace(speed=0.), gain)], normal, e)


def test_no_use_of_samples_after_confirmation():
    t = np.arange(8)*.032
    z = [100.]*7+[102.]
    gap = [170.,160.,150.,140.,130.,95.,35.,62.]
    views = [dict(face=[50., y, 76.], ball=[50.,y-h,20.],
                  gate=dict(stamp=r-.01, read=r, verified=r>=t[5]))
             for r,y,h in zip(t,z,gap,strict=True)]
    q = [(a,[0.,0.,0.]) for a in t]
    assert score.observe(views[:-1],q) is None
    cue = score.observe(views,q)
    assert cue["time"] == t[-1]
    assert all(x == pytest.approx(2.) for x in cue["estimate"].values())
    assert cue == score.observe(views+[{}], q+[(1.,[88.,77.,66.])])


def test_history_omission_not_single_offer():
    rows = [dict(panel="test", i=i, n=n) for i,n in enumerate((2,2,1,0,0,0,0,0))]
    d = score.contrast(rows,lambda r:r,lambda _:{"n":1})
    assert (d["gains"],d["losses"],d["omit_best"]) == (2,5,-4)


def test_disjoint_and_complete_histories():
    slots = list(model.roster())
    assert len(set(slots)) == len(slots) == 26
    assert {i for _,i in slots if i<24} == set(range(24))
    assert all((k,24) in slots for k in model.GROUPS)


def test_fixed_tapes_equal_reverse_crossing():
    with gzip.open(score.DATA) as f:
        data = json.load(f)
    assert len(data["rows"]) == 24 and len(data["holds"]) == 2
    checked = 0
    for row in data["rows"]:
        a, b = row["original_online"], row["reaction_online"]
        if row["first"]["physics"]["issued"] is None and a["motion"] == b["motion"]:
            assert a["phases"] == b["other"]["phases"]
            assert b["phases"] == a["other"]["phases"]
            checked += 1
    assert checked > 0


def test_delay_stats_zero_and_bounded():
    from scripts.continual import blade_reaction_age as age
    assert age.seconds([0,0]) == .040
    assert age.seconds([1.e7,1.e5]) == .070
    assert age.seconds([-1.e7,1.e5]) == .010
    np.testing.assert_array_equal(age.lesson([], []), [0., 0.])


def test_replay_has_no_feedback_from_clocks():
    from scripts.continual import blade_reaction_age as age
    d = json.loads(age.FILE.read_text())
    reference = json.loads(score.SUMMARY.read_text())["cues"]
    lookup = {r["seed"]:r for r in reference}
    for r in d["rows"]:
        if r["slot"] == 0:
            memory, recent = np.zeros(2), np.zeros(2)
        assert r["lag"]["carry"] == age.seconds(memory)
        assert r["lag"]["latest"] == age.seconds(recent)
        key = "reaction_online" if r["reaction"] else "original_online"
        original = lookup[r["seed"]][key]
        if original is None:
            assert r["cue"] is None
        else:
            assert original["estimate"]["40"] == r["cue"]["estimate"]["40"]
        recent = np.asarray(r["lesson"])
        memory += recent
