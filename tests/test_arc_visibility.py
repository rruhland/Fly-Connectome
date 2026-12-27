import gzip
import json
from pathlib import Path

from scripts.continual import arc_visibility as m


def test_cutoff_and_marks_are_independent():
    frame = lambda t:dict(gate=dict(read=t,stamp=t-.020),ball=[1.,2.,3.],face=[4.,5.])
    series = [frame(t) for t in (.9,1.,1.03,1.10,1.50,1.54)]
    pattern = [m.Delivery(0.,-20.,True,True),m.Delivery(30.,10.,False,True)]
    def read(k):
        return m.cover(series,1.,pattern,k)
    assert read("full")==series
    assert read("end")==series[:3]
    assert len(read("both"))==3 and read("both")[2]["ball"] is None
    assert len(read("extra"))==5 and read("extra")[3:]==series[3:5]
    assert len(read("gaps"))==6 and read("gaps")[3:]==series[3:]
    assert all(d["ball"] for d in series)
    assert m.cover(series,None,pattern,"extra")==series


def test_batch_availability_and_camera_age():
    pattern = [m.Delivery(0.,-46.,False,True),m.Delivery(0.,-15.,True,False)]
    series = [dict(gate=dict(read=0.,stamp=t),ball=[0.],face=[1.]) for t in (-.040,-.010)]
    x, y = m.cover(series,0.,pattern,"gaps")
    assert x["ball"] is None and x["face"]==[1.]
    assert y["face"] is None and y["ball"]==[0.]


def test_timing_stress_preserves_outcome_denominator():
    path = Path("artifacts/cl1864_arc_visibility/results.json.gz")
    d = json.loads(gzip.decompress(path.read_bytes()))
    assert sorted(map(int,d["totals"]))==list(range(51,59))
    for i,v in d["totals"].items():
        assert sum(len(r) for r in d["groups"][i])==141
        for k,t in v.items():
            assert t["right"]+t["wrong"]+t["tied"]==19
            assert sum(t["missing_by"])==t["under"]
            assert t["n"]+t["under"]-t["over"]==221
        assert v["full"]["right"]==18
        assert v["extra"]["error"]<v["both"]["error"]
