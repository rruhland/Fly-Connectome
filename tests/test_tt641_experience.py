from scripts.experimental import tt641_report as results
from scripts.experimental.tt4_transfer_trial import _read, _hash
import numpy as np

T = results.T


def test_no_additional_votes_for_the_common_full_dataset():
    row = dict(ok=[False,True,False,False,True,False,True,True,False,False,False])
    a = results.matrix(row,"ok")
    assert a.shape==(3,4) and a[:,3].all()
    assert a[:,0].sum()==0 and a[:,1].sum()==1 and a[:,2].sum()==2


def test_recover_held_results_in_lightweight_grader():
    s = _read(T.ROOT/"summary.json")
    assert s["protocol"]==_hash(T.PLAN)
    counts = []
    for i,h in enumerate(s["files"]):
        f = T.ROOT/f"fold-{i}.json.gz"
        assert _hash(f)==h
        rows = _read(f)["rows"]
        counts.extend(rows)
    assert len(counts)==len({(v["game"],v["i"]) for v in counts})==250
    for g in T.T.HELD:
        earlier = _read(T.T.ROOT/f"test-{g:02}.json.gz")["rows"]
        for row in (v for v in counts if v["game"]==g):
            old = earlier[row["i"]]
            assert old["ok"][:2]==row["ok"][:2]
            np.testing.assert_allclose(old["loss"][:2],row["loss"][:2],atol=1e-9,rtol=0)
