import numpy as np

import sys

# The historical simulation modules import a long chain of pinned studies.
_old = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(_old,6000))
    from scripts.continual import steady_sessions_score as s
finally:
    sys.setrecursionlimit(_old)


def test_stable_and_interventions():
    a = s.study
    for g in range(4):
        i = 6*g
        assert s.phase(i)=="normal" and s.phase(i+5)==("restore" if g<3 else "normal")
        for j in range(i,i+6):
            u = a.profile(j,"soft")
            assert u[:-1]==a.profile(j,"ordinary")[:-1]
            camera,body = a.intervention(j)
            assert camera==(u[2:4]!=a.profile(i,"ordinary")[2:4])
            assert body==(a.curves(i)!=a.curves(j))
            assert body==(not np.array_equal(a.tool(i),a.tool(j)))
            assert u[4]==.54
    assert a.profile(24,"soft")[-1] is None and a.profile(25,"ordinary")[-1] is None


def test_one_choice_at_a_time():
    def turn(q,r):
        def val(c):
            return dict(cue=c,n=0,floor=0)
        return dict(rehearsal=val(q),mixed=val(r))
    rows = [turn(.45,.63),turn(None,.44),turn(.51,.65),turn(.68,.48)]*2
    assert [t["j"] for t in s.rules.run(rows,"latest")]==[1,0,0,1,1,0,1,0]
    assert [t["j"] for t in s.rules.run(rows,"first")]==[1,0,0,0,0,0,1,0]


def test_phase_report_and_margin():
    raw = s.pair.read(s.study.RESULT)
    assert len(raw["proofs"])==100 and all(not p["removed"] for p in raw["proofs"])
    data = s.pair.read(s.OUT)
    for law in s.study.MATERIALS:
        rows = [s.extract(r,[]) for r in raw["rows"] if r["panel"]==law]
        for name,path in data["paths"][law].items():
            assert path==s.rules.run(rows,name)
            for r,t in zip(rows,path,strict=True):
                a = r[s.rules.report.ROLES[t["j"]]]
                assert t["n"]==a["shifts"][6] and t["floor"]==min(a["shifts"])
                assert a["high"]==a["upper"][6] and a["strong"]==min(a["upper"])
            v = data["report"][law][name]
            assert v["n"]==sum(v[k]["n"] for k in ("normal","changed","restore"))
            assert v["tail"][0]==24 and v["inactive"]==0
