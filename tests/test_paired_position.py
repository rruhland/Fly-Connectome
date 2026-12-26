"""CL1640 and CL1642. Validate evidence at the read, including new dropouts."""
import json

import pytest

from scripts.continual import flicker_play_score as stress
from scripts.continual import paired_position_score as run


def test_positional_pair():
    a,b = [0,25,8],[20,50,20]
    wrist = dict(ball=a,stamp=1.01)
    assert run.sim.paired(1.,a,b,wrist,1.03)
    assert not run.sim.paired(1.,a,b,wrist,1.07)
    assert not run.sim.paired(1.,a,b,wrist,1.)
    assert not run.sim.paired(1.,a,b,dict(wrist,stamp=.94),1.)
    assert not run.sim.paired(1.,a,b,dict(wrist,ball=None),1.03)
    assert not run.sim.paired(1.,None,b,wrist,1.03)
    assert not run.sim.paired(1.,a,None,wrist,1.03)


@pytest.mark.parametrize('panel',run.PANELS)
def test_previous_panels(panel):
    expected = json.loads((run.ROOT/'results.json').read_bytes())['stats'][panel]
    checks = [json.loads((run.ROOT/f'check-{panel}-{g}.json').read_bytes()) for g in range(4)]
    rows = [r for b in checks for r in b['rows']]
    for k in run.MODES:
        assert run.prior.summary(rows,k)==expected[k]
    assert expected['paired']['hits']==expected['base']['hits']
    assert not expected['paired']['jumps'] and not expected['paired']['held']
    for g,d in enumerate(checks):
        p = run.sim.path(g,panel) if g==1 else run.cap.path(g,panel)
        details = [x for r in run.read(p) for x in run.mark(r,g!=1)]
        assert d['detail']==details and d['count']==len(d['rows'])*75
        assert sum(x['pair'] for x in details)==int(g==1)


def test_stress_inputs_and_pairings():
    for g in range(4):
        for mode in stress.MODES:
            sim = stress.sim
            rows = run.read(sim.path(g,mode))
            info = json.loads((sim.ROOT/f'cost-{mode}-{g}.json').read_bytes())
            stress.check_masks(rows,info['log'],g)
            assert {sim.style(g,r['offer']) for r in rows}==set(sim.MISSING)
            assert all(sim.level(g,r['offer'])==r['level'] for r in rows)
            if mode=='paired':
                for r in rows:
                    run.mark(r,False)


def test_flicker_breaks_soft_brake():
    summary = json.loads((stress.ROOT/'results.json').read_bytes())
    rows = [r for g in range(4) for r in json.loads((stress.ROOT/f'check-{g}.json').read_bytes())['rows']]
    assert len(rows)==20
    assert [x['seed'] for x in summary['details'] if x['pair'] and x['next_stop']]==[164203,164211,164231]
    for k,n in zip(stress.MODES,[8,0,3],strict=True):
        expected = run.prior.summary(rows,k)
        assert all(summary['stats'][k][q]==v for q,v in expected.items())
        assert expected['jumps']==n and expected['hits']==13 and not expected['held']
        assert all(r[k]['hits']==0 for r in rows if r['kind'] in ('flicker','lost'))
