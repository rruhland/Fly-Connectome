"""Checks on the CL2124 optical decision, acquired movement and matched cuts."""
import gzip
import json
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import ascent_look124 as motor, ascent_look124_live as live


def alert(t=12):
    return motor.Alert(t,26.75,1.,.071,.085,.16,1.10)


def archive(name):
    return json.loads(gzip.decompress((motor.ROOT/f"{name}.json.gz").read_bytes()))


def test_motion_prefix_clip_and_followthrough():
    tape = np.zeros((46,5))
    coeff = np.arange(10)*.10
    m = alert()
    changed = motor.pulse(tape,m,coeff)
    assert not np.any(changed[:m.at])
    assert not np.any(changed[33:])
    assert np.max(changed)==.8 and not np.any(tape)
    other = motor.Alert(m.at,m.end,-1.,m.height,m.radius,-.16,m.net)
    np.testing.assert_allclose(motor.pulse(tape,other,coeff),changed*[-1.,1.,1.,1.,-1.])
    np.testing.assert_array_equal(motor.pulse(tape,m,np.array([coeff,-coeff])),[changed,-changed])
    assert motor.pulse(tape,None,coeff) is tape
    assert motor.pulse(tape,alert(20),coeff) is tape


def test_first_ascent_plus_four_only(monkeypatch):
    ticks = []
    def observe(drive,k,p):
        ticks.append(k)
        return alert(k)
    monkeypatch.setattr(motor,"read",observe)
    reader = live.Reading(np.ones(10)*.1)
    source = SimpleNamespace(tape=np.zeros((46,5)))
    for k in range(30):
        p = [0.,-.4,.89,.1,-2.1,2. if k>=8 else -1.]
        reader.observe(source,k,None if k==2 else p)
    assert ticks==[12] and reader.change==12
    assert not np.any(source.tape[:12])


def test_inherited_controller_unchanged_other_branches():
    class Base:
        def __init__(self,response):
            self.response = response
        def point(self):
            pass
        def cue(self,t,ref,f):
            self.branch = f
        def command(self,t,u):
            return u
    wrapper = live.extend(Base)
    weights = live.load(set())
    with pytest.raises(ValueError):
        wrapper("both",ascent=weights)
    trial = wrapper("hold",ascent=weights)
    trial.point()
    for name in ("low","wide","high_rear","rejoin"):
        trial.cue(2,None,name)
        old = np.zeros(5)
        assert trial.ascent_reading is None and trial.command(3,old) is old
    trial.cue(10,None,"high_front")
    assert trial.ascent_reading is not None


def test_selected_nominal_wins():
    from scripts.continual import ascent_look124_check as check
    measurements = archive("pilot")
    index,rates = check.select(measurements)
    assert index==45
    np.testing.assert_array_equal(check.pilot.vectors(),measurements["vectors"])
    np.testing.assert_array_equal(rates,live.load(set()))
    y = np.array([r["legal"] for r in measurements["samples"]])
    assert y[:,index].sum()==16 and y[:,0].sum()==11
    assert not np.any(y[:,0]&~y[:,index])


def test_disjoint_held_preservation_and_causal_decision():
    from scripts.continual import ascent_look124_check as check
    from scripts.continual import ascent_look124_score as scores
    models = check.sample.high.load(set())
    rates = live.load(set())
    seen = set()
    for stage,source in (("practice",check.pilot.practice(set())),("transfer",archive("arrivals")["rows"])):
        actual = archive(stage)["rows"]
        for raw,r in zip(source,actual,strict=True):
            assert r["index"]==raw["index"] and r["flight"]==raw["flight"]
            assert r["flight"] not in seen
            seen.add(r["flight"])
            assert raw["base"]==r["results"]["held"]["grades"][0]
            t = r["at"]
            public = {k:raw[k] for k in ("tape","limits","ref")}
            public["packet"] = raw["packet"][:t+1] if t is not None else raw["packet"]
            detection,commands = check.respond(public,rates,models)
            assert detection.change==r["change"]
            if r["change"] is not None:
                assert detection.change==detection.reader.at
                held = r["results"]["held"]
                drive = r["results"]["drive"]
                np.testing.assert_array_equal(commands[:t],held["tape"][:t])
                np.testing.assert_array_equal(commands,drive["tape"])
                np.testing.assert_array_equal(held["q"][:t+1],drive["q"][:t+1])
                assert not drive["clearance"]["negative"]
            else:
                np.testing.assert_array_equal(commands,raw["tape"])
        s = scores.study(actual)
        assert s["all"]["nominal"]==([5,0] if stage=="practice" else [0,0])
        assert s["affected"]["count"]==(25 if stage=="practice" else 3)
    assert len(seen)==168


def test_responsive_evidence_initial_packets_and_outcomes():
    seen = 0
    for panel in ("random_ref","recent","new"):
        stream = archive("reply-"+panel)
        assert len(stream["inherited_absent"])==(1 if panel=="random_ref" else 0)
        for row in stream["rows"]:
            seen += 1
            results = row["results"]
            for i,pair in enumerate((("stock","learned"),("low","low_learned"),("high","high_learned"))):
                left,right = (results[k] for k in pair)
                assert left["obs"][0]==right["obs"][0]==results["stock"]["obs"][0]
                change = row["changes"][pair[0]]
                if change is None:
                    assert left==right
                else:
                    assert left["action"][:change]==right["action"][:change]
                    assert left["obs"][:change+1]==right["obs"][:change+1]
                    assert left["action"][change]!=right["action"][change]
                if i==0:
                    assert row["static"][0][1]==right["first"]["near_landed"]
                for r in (left,right):
                    assert r["paid"]==int(r["first"]["near_landed"])+int(bool(
                        r["second"] and r["second"]["near_landed"]))
                    assert 8*(r["ticks"]-1)<r["cad_steps"]<=8*r["ticks"] and not r["overlaps"]
    assert seen==4
