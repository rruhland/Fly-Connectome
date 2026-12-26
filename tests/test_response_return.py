import gzip
import json
from pathlib import Path

import pytest

from scripts.continual import response_return as run,response_return_score as trial


def test_paired_schedules():
    for g in range(4):
        a,b = list(run.offers(g,False)),list(run.offers(g,True))
        assert len(a)==len(b)==9
        for j,((p,*x),(q,*y)) in enumerate(zip(a,b,strict=True)):
            assert p[0]==q[0] and p[2:]==q[2:] and x==y
            assert (p[1]!=q[1])==(2<=j<=4)
            assert (q[1] is None)==(j==8)
            assert q[2]==run.ANGLES[g][int(3<=j<=5)]
            if j<8:
                assert q[1]==(.76 if g%2 else .57)


def test_preimpact_difference_rejected():
    def row(level,mark,issued,at):
        t = dict(obs=dict(now=at,mark=mark),issued=issued,encoder=[0],effect=dict(ratio=None))
        return dict(seed=1,level=level,contacts=[dict(time=.25),dict(time=.55)],trace=[t])
    with pytest.raises(AssertionError):
        trial.visibility(row(.6,1,0,.2),row(.7,2,0,.2))
    with pytest.raises(AssertionError):
        trial.visibility(row(.6,1,0,.3),row(.7,1,1,.3))
    out = trial.visibility(row(.6,1,0,.3),row(.7,2,1,.3))
    assert out['visible_ms']==pytest.approx(50)
    assert out['switch']['action_left']==pytest.approx(250)
    assert out['switch']['lesson_left'] is None


def test_no_short_run_counts_as_a_pair():
    rows = [dict(offer=j,active=v) for j,v in enumerate(([],[True,True],[False,True,True]))]
    result = trial.phases(rows)
    assert not result['cold']['second']
    assert result['repeat']['second'] and not result['repeat']['pair']
    assert result['change']['pair'] and not result['change']['triple']


def test_joint_memory_controls_start_matched():
    def load(folder):
        with gzip.open(folder/'part-0.json.gz') as f:
            return {r['role']:r for r in json.load(f) if r['offer']==0}
    old = load(run.ROOT/'switch')
    new = load(Path('artifacts/cl1220_joint_exchange'))
    for x,y in [('restart','carry'),('between','startup')]:
        assert new[x]['trace']==old[y]['trace']
