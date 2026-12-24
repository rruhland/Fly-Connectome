import json
from scripts.continual import shoulder_exposure as study


def test_records_reconstruct_existing_events():
    report = study.study()
    assert report == json.loads((study.ROOT/"results.json").read_text())
    old = json.loads((study.ROOT.parent/"cl848_hold_risk/results.json").read_text())
    assert old["hashes"][report["source"]] == report["sha256"]
    events = [r for r in report["r8"]["rows"] if r["event"]]
    for a,b in zip(events, old["main"]["reversals"], strict=True):
        assert all(a[key] == b[key] for key in ("axis","activation","interval","held"))
        assert not a["robust"] and a["following"] >= 2
    assert [(r["activation"],r["gap"],r["writes"][0]) for r in events[:2]] == [(51,0,1),(52,-3,0)]
    assert not report["r8"]["matched"]["direction"]["coverage"]


def test_match_depth():
    a = dict(changes=[0,0,1],previous=-4,gap=-3)
    for depth, change in enumerate((dict(previous=4),dict(previous=-3),dict(changes=[1,0,1]),
                                    dict(changes=[0,0,-1]),dict(gap=0),dict(gap=-5))):
        assert study.depth(a,dict(a,**change)) == depth
    assert study.depth(dict(a,changes=[0,0]),dict(a,changes=[0,0])) == 3


def test_one_read_two_neighbors_and_one_activation_omitted():
    rows = [dict(activation=i,interval=2,axis=axis,previous=-4,changes=[0,0,0],gap=0,event=axis==target)
            for i,target in enumerate(("shoulder","elbow")) for axis in study.AXES]
    score = study.matched(rows)["gap"]
    assert (score["pairs"],score["reads"],score["shoulder_only"],score["other_only"]) == (4,2,2,1)
    assert score["difference"] == .25 and score["leave_one"] == [-.5,1]
