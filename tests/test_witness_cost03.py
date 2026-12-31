from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import witness_cost03 as bench, witness_cost03_batch as batch


def test_meter_uses_exclusive_nested_time(monkeypatch):
    ledger = bench.Meter()
    now = iter((0,10,60,80))
    monkeypatch.setattr(bench,"process_time_ns",lambda:next(now))
    with ledger.section("total"):
        with ledger.section("overhead"):
            with pytest.raises(RuntimeError):
                ledger.report()
    assert ledger.report()["total"]["cpu"]==pytest.approx(30e-9)
    assert ledger.report()["overhead"]["cpu"]==pytest.approx(50e-9)


def test_bounded_iteration_no_terminal_lookup():
    class Watch:
        def __init__(self,n):
            self.n = n
            self.used = []

        def __len__(self):
            return self.n

        def __getitem__(self,j):
            if j>=self.n:
                raise RuntimeError("out of bounds")
            self.used.append(j)
            return j

    for n in (0,1,12):
        seq = Watch(n)
        assert list(batch.contacts(seq))==seq.used==list(range(n))


def test_native_distances_on_rotations_boundary_and_overlap():
    import mujoco as m
    model = m.MjModel.from_xml_string("""
    <mujoco>
      <asset><mesh name="irregular" vertex="0 0 0 0 .03 0 .09 .04 0 0 0 .11 -.014 .002 -.028"/></asset>
      <worldbody>
        <geom name="box" type="box" pos="0 0 -.01" size=".3 .3 .01"/>
        <body><freejoint/>
          <geom name="paddle" type="cylinder" size=".075 .004"/>
          <geom name="link" type="mesh" mesh="irregular" pos=".01 .02 .03"/>
          <geom name="ball" type="sphere" size=".02"/>
        </body>
      </worldbody>
    </mujoco>""")
    d = m.MjData(model)
    labels = [model.geom(i).name for i in range(model.ngeom)]
    arm = SimpleNamespace(labels=labels,first=np.array([1,2]),second=np.array([0,0]))
    cad = SimpleNamespace(model=model,arm=arm,moving=[3],surfaces=[0])
    candidate = batch.Batch(cad)
    rng = np.random.default_rng(210303)
    overlap = near = distant = 0
    for i in range(600):
        if i<5:
            d.qpos[:3] = [0.,0.,[.025,.045,.044999,.045001,-.012][i]]
        else:
            d.qpos[:3] = rng.uniform([-.5,-.5,-.08],[.5,.5,.20])
            q = rng.normal(size=4)
            d.qpos[3:] = q/np.linalg.norm(q)
        values = candidate.calculate(d,.025)
        m.mj_kinematics(model,d)
        expected = []
        for a,b in candidate.pairs:
            v = m.mj_geomDistance(model,d,a,b,.025,None)
            if v<.025:
                expected.append((labels[a],labels[b],v))
                overlap += int(v<0)
                near += int(v>0)
            else:
                distant += 1
        assert values==expected
    assert min(overlap,near,distant)>20
    with pytest.raises(ValueError):
        candidate.calculate(d,.026)
    different = m.MjModel.from_xml_string("<mujoco/>")
    with pytest.raises(RuntimeError):
        candidate.calculate(m.MjData(different),.025)


def test_timed_archive_identity_and_complete_counts():
    for mode in ("play","witness"):
        result = json.loads((bench.ROOT/f"{mode}.json").read_bytes())
        for p,h in result["pins"].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h
        assert [r["offers"] for r in result["rows"]]==[4,8]
        for r in result["rows"]:
            # base.cpu includes compiler children. Meter counts the worker only.
            remainder = r["cpu"]-sum(s["cpu"] for s in r["sections"].values())
            assert 0 <= remainder
            if r["i"]:
                assert remainder < .01
            if mode=="witness":
                assert r["sections"]["clearance"]["calls"]==r["sections"]["active_contacts"]["calls"]+1
                assert "stereo" not in r["sections"]
            else:
                assert r["sections"]["stereo"]["calls"]==r["steps"]//2


def test_all_candidate_rows_exact_and_uncached():
    data = json.loads((bench.ROOT/"compare.json").read_bytes())
    for p,h in data["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h
    controls,check,*timing = data["records"]
    assert [r["fast"] for r in timing]==[False,True,True,False]
    assert [x["signed"] for x in controls["rows"]]==[x["signed"] for x in check["rows"]]
    assert check["counters"]["compared"]==9695
    for r in data["records"]:
        assert [x["proof"] for x in r["rows"]]==[x["proof"] for x in controls["rows"]]
        if r["fast"]:
            assert r["counters"]["samples"]==9695
            assert r["counters"].get("fallback",0)==0


def test_context_guard_fallback_and_teardown():
    import mujoco as m
    from scripts.experimental import tt37_opponent_audit as audit
    cls = m._structs._MjContactList
    assert not hasattr(cls,"__iter__")
    old = audit.CourtClearance.distances
    model = m.MjModel.from_xml_string("<mujoco/>")
    d = m.MjData(model)
    cad = audit.CourtClearance(model,articulated=False)
    with batch.enabled() as counts:
        assert not list(d.contact)
        with pytest.raises(RuntimeError):
            with batch.enabled():
                pass
        assert list(cad.distances(d,horizon=.02))==[]
        assert counts["fallback"]==1
    assert audit.CourtClearance.distances is old and not hasattr(cls,"__iter__")
