"""Public command, acquisition and evidence checks without replaying physical games."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import high_drive113_controller as actor
from scripts.continual.high_drive113_controller import skill

ROOT = skill.MODEL.parent


def data(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def test_support_only_at_covered_camera_cues():
    f = [.2,1.31,.63,-.08,-2.2,-.3]
    q = [.8,-.60,-1.4,.9,-.2]
    p = [.2,.1,1.1,.1,-3.,-1.3]
    assert skill.cue(f,q,p).shape==(9,)
    for missing in (None, [], [float("nan")]*6, p[:5], p[:5]+[-.4]):
        assert skill.cue(f,q,missing) is None
    for k,v in ((0,.09),(0,-.27),(1,1.26),(1,1.4),(2,.57),(2,.71)):
        edited = f.copy()
        edited[k] = v
        assert skill.cue(edited,q,p) is None


def test_reflection_and_round_trip():
    from scripts.continual.high_drive113_fit import encode
    f = np.array([.2,1.31,.63,-.08,-2.2,-.3])
    q = np.array([.8,-.60,-1.4,.9,-.2])
    other = q.copy()
    other[0] *= -1.
    other[4] = -other[4]-2*skill.ROLL
    p = [.2,.1,1.1,.1,-3.,-1.3]
    mirrored = f*[-1,1,1,-1,1,1]
    right = skill.cue(f,q,p)
    np.testing.assert_allclose(right,skill.cue(mirrored,other,p))
    z = right@actor.load(set())
    np.testing.assert_allclose(encode(f,skill.decode(f,z)),z)
    np.testing.assert_allclose(encode(mirrored,skill.decode(mirrored,z)),z)


def test_controller_preserves_original_forecast_and_other_drives():
    class Parent:
        def __init__(self,response):
            self.response = response
        def early(self,t):
            return t+4
        def cue(self,t,ref,f):
            self.branch = f
    family = actor.extend(Parent)
    weights = actor.load(set())
    with pytest.raises(ValueError):
        family("both",early_drive=weights)
    a = family("hold",early_drive=weights)
    r = data("approaches")["rows"][0]
    a.packet = r["packet"][0]
    a.move = SimpleNamespace(tall=SimpleNamespace(f=r["f"],arm=SimpleNamespace(
        ref=r["ref"],limits=r["limits"])))
    held = np.array(r["tape"])
    a.high_drive = SimpleNamespace(tape=held)
    for name in ("high_rear","wide","rejoin","wait"):
        a.cue(23,None,name)
        assert a.high_drive.tape is held and not a.early_used
        assert a.early(24)==28
    a.cue(28,None,"high_front")
    assert a.early_used and a.early(31)==35
    assert not np.array_equal(a.high_drive.tape,held)
    assert np.max(abs(a.high_drive.tape))<=.8


def test_selected_movement_preserves_training_wins():
    source = data("motor")
    score = np.asarray(source["score"])
    held = np.asarray(source["held"])
    lost = (held&~score[:,:,0]).sum(1)
    stable = score.all(2).sum(1)
    nominal = score[:,:,0].sum(1)
    margin = [np.mean(np.array(u["contacts"])[:,0]) for u in source["evidence"]]
    i = np.lexsort((np.arange(len(score)),margin,-nominal,-score.sum((1,2)),-stable,lost))[0]
    assert i==source["selected"]==10
    assert (lost[i],held.sum(),nominal[i],stable[i])==(0,23,33,23)
    np.testing.assert_array_equal(source["evidence"][i]["weights"],actor.load(set()))


def test_stroke_only_needs_first_public_packet_and_held_rate():
    weights = actor.load(set())
    participants = set()
    for source,grades in (("approaches","checks"),("validation","transfer")):
        for r,trial in zip(data(source)["rows"],data(grades)["rows"],strict=True):
            assert trial["index"]==r["index"] and trial["flight"]==r["flight"]
            assert r["flight"] not in participants
            participants.add(r["flight"])
            applied = skill.respond(weights,r["f"],r["ref"],r["packet"][0],r["tape"][0],r["limits"])
            cut = trial["results"]
            assert cut["held"]["grades"][0]==r["base"]
            if applied is None:
                assert set(cut)=={"held"}
            else:
                n = min(46,len(cut["drive"]["q"]))
                assert applied.shape==(46,5) and np.max(abs(applied))<=.8
                np.testing.assert_array_equal(applied[:n],cut["drive"]["tape"][:n])
                np.testing.assert_array_equal(cut["held"]["q"][0],cut["drive"]["q"][0])


def test_smoothing_preserves_integral_and_elbow_clearance():
    from scripts.continual import high_drive113_smooth as smooth
    rng = np.random.default_rng(2113)
    tape = rng.uniform(-.4,.4,size=(46,5))
    sent = smooth.smooth_rates(tape,tape[0])
    np.testing.assert_allclose(sent.sum(0),tape.sum(0),atol=1.e-12)
    z = np.zeros(11)
    z[2],z[7],z[10] = -1.55,.036,30.5
    q = smooth.elbow(z,-1.36,.011,-1.67)
    assert q[0]==-1.36 and q.min()>=-1.67
    assert np.min(np.diff(q))<0.<np.max(np.diff(q))
    assert np.allclose(q[-6:],q[-1])


def test_smooth_acquisition_published_movement_matches_checks():
    from scripts.continual import high_drive113_smooth as smooth
    source = data("smooth-fit")
    matrix = smooth.load(set())
    np.testing.assert_array_equal(matrix,source["evidence"][source["selected"]]["weights"])
    expected = iter(source["score"][source["selected"]])
    for name,graded in (("approaches","smooth-checks"),("validation","smooth-transfer")):
        for r,cut in zip(data(name)["rows"],data(graded)["rows"],strict=True):
            seq = smooth.respond(matrix,r["f"],r["ref"],r["packet"][0],r["tape"][0],r["limits"])
            if seq is None:
                assert set(cut["results"])=={"held"}
                continue
            result = cut["results"]["drive"]
            n = min(46,len(result["q"]))
            np.testing.assert_array_equal(seq[:n],result["tape"][:n])
            assert np.max(abs(seq))<=.8
            assert min(r["ref"][2]+np.cumsum(seq[:,2])*r["limits"][0][2])>=-1.67001
            if name=="approaches":
                assert [b for _,b in result["checks"]]==next(expected)
    assert next(expected,None) is None


def test_hidden_height_controls_and_nominal_replay():
    raw = [r for r in data("smooth-checks")["rows"] if r["change"] is not None]
    families = data("family")["rows"]
    assert len(families)==len(raw)==35
    for row,base in zip(families,raw,strict=True):
        assert row["index"]==base["index"]
        np.testing.assert_allclose([r["height_mm"] for r in row["family"]],np.arange(-4.,4.5,.5))
        for i,k in ((8,0),(6,1),(10,2)):
            replay = row["family"][i]["legal"]
            assert replay[:2]==[base["results"][arm]["checks"][k][1] for arm in ("held","drive")]


def test_locked_transfer_preserves_losses_in_report():
    from scripts.continual import high_drive113_stats as stats
    raw = data("smooth-transfer")["rows"]
    result = stats.summary(raw)
    assert result["all"]["count"]==35
    assert result["all"]["nominal"]==[0,4]
    assert result["affected"]["count"]==16
    assert result["affected"]["held"]["legal"]==15
    assert result["affected"]["drive"]["legal"]==11
