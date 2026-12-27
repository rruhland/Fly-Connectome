"""CL1877. Causal feedback, unchanged movement limits and frozen comparisons."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import pitch_harmonic as harmonic, pitch_harmonic_overdue as late


ROOT = Path("artifacts/cl1877_pitch_harmonic")


def read(stem):
    return json.loads(gzip.decompress((ROOT/(stem+".json.gz")).read_bytes()))


def test_preserves_discrete_fundamental():
    for period in (8,9.5,12):
        p,v,d = (2*np.cos(np.arange(3)+2*np.pi*j/period) for j in range(3))
        got = harmonic.correct(d,v,p,1.2,period,("common",.25,1.))
        np.testing.assert_allclose(got,d,atol=1.e-12)


def test_before_first_completion_is_identity():
    x = np.array([9.,0.,-9.])
    assert harmonic.correct(x,x,x,1.1,10,harmonic.GRID[3]) is x
    assert late.control(x,x,0.) is x


def test_shared_and_independent_terms_differ():
    x = np.array([3.,0.,0.])
    z = np.zeros(3)
    y = harmonic.correct(x,z,z,1.5,9.,("common",.25,0.))
    np.testing.assert_allclose(y,[2.75,-.25,-.25])
    np.testing.assert_allclose(harmonic.correct(x,z,z,1.5,9.,("axis",.25,0.)),[2.25,0.,0.])


def test_period_clamped_by_phase_governor():
    assert harmonic.curvature(6.)==harmonic.curvature(8.)
    assert harmonic.curvature(15.)==harmonic.curvature(12.)


def test_overdue_schedule_at_public_read():
    def frame(i,up):
        return dict(obs=dict(now=i/30,samples=[dict(vz=.30) if up else None]),
                    effect=dict(request=dict(time=.5+(i-4.5)/30)))
    frames = [frame(i,i==1) for i in range(6)]
    clock = np.tile([1.5,8,0],(6,1))
    w = late.schedule(frames,0,clock)
    np.testing.assert_allclose(w[15],[.75,0.,0.,0.,.75,.75])
    np.testing.assert_allclose(w[30],.75)
    np.testing.assert_allclose(w[:,:4],late.schedule(frames[:4],0,clock[:4]))


def test_declared_branches_and_outcome_controls():
    for name,n in (("development",96),("replication",24)):
        for prefix,key,index in (("","selected",3),("overdue-","observed",15),("decay-","observed",1)):
            d = read(prefix+name)
            assert d["match"][key]==index and len(d["rows"])==n
            assert all((r["entry"] is None)==(len(r["slots"])==1) for r in d["rows"])
            assert d["stats"][index]["changes"]=={}
            if prefix:
                assert d["stats"][index]["floor"]==d["stats"][0]["floor"]
            if name=="development":
                assert not d["stats"][index]["passed"]


def test_ceilings_are_diagnostic_only():
    d = read("development")
    assert d["ceiling"]["improved"]==37
    assert d["ceiling"]["max_powers"]==169
    assert max(s["n"] for s in d["stats"])==162


def test_expiries_and_complete_tail_counts():
    h = read("horizon")
    for name,all_cases,complete in (("development",38,26),("replication",10,9)):
        rows = h[name]["rows"]
        for role in ("join","harmonic","overdue","decay"):
            known = [r["slots"][role] for r in rows if "travel" in r["slots"][role]]
            assert len(known) == all_cases
            assert sum("arm" in v for v in known)==complete
            assert all(len(v["tail"])==16 and v["excess"]>=-1.e-8 for v in known)
