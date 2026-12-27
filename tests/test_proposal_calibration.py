"""CL1763. Check the proposed and executed boundaries separately."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from scripts.continual import proposal_calibration_score as score
from scripts.continual.proposal_calibration_score import ROOT, job, source, parent, policy, grade


@pytest.fixture(scope='module')
def records():
    data = job.read(job.PATH)
    result = json.loads(score.RESULT.read_text())
    preview = json.loads(job.screen.SCREEN.read_text())
    use = json.loads((ROOT/'use.json').read_text())
    for record in (data,result,preview,use):
        assert all(source.digest(path)==value for path,value in record['pins'].items())
    return data,result,preview,use


def model(n):
    c = policy.age.Competition()
    for i in range(n):
        x,y = np.arange(14.)+i,float(i+1)
        c.gram += np.outer(x,x)
        c.cross += x*y
        c.samples.append((x,y))
    return c


def request(j):
    rec = dict(weight=.5,delta=[.02,0.,0.,0.,0.,0.],later=[.01*j,0.,0.,0.,0.,0.],
               decision=dict(use=j in (2,3)),teaching={})
    if j==3:
        rec['different_at'] = 4
    return dict(choice=dict(f=[0.]*6),revision=rec)


def test_rebuild_only_observed_prefix():
    many = model(5)
    for n in [0,2,5]:
        a,b = policy.through(many,n),model(n)
        assert np.array_equal(a.gram,b.gram)
        assert np.array_equal(a.cross,b.cross)
        assert len(a.samples)==n
    with pytest.raises(AssertionError):
        policy.through(many,6)


@pytest.mark.parametrize('role,n,lessons',[('monitor',2,3),('proposal',2,3),('divergence',3,5)])
def test_requested_and_executed_switches(role,n,lessons):
    live = SimpleNamespace(requests=[request(j) for j in range(1,5)],
                           player=SimpleNamespace(competition=model(5)))
    memory = parent.History()
    memory.model = model(1)
    policy.retain(memory,live,role)
    expected = policy.scalar.optical.Gain()
    for r in live.requests[:n]:
        policy.scalar.learn(expected,r)
    assert memory.n==n and vars(memory.gain)==vars(expected)
    assert np.array_equal(memory.model.cross,model(lessons).cross)


def test_screen_and_restarts(records):
    data,result,preview,_ = records
    assert preview['advance'] and preview['panels']['930']['now']==187
    assert preview['panels']['930']['prior']==135
    assert result['n']==24 and all(p['matched'] for p in result['pairs'])
    for i in range(24):
        a,b,c = result['trace'][3*i:3*i+3]
        assert a['kept']==b['kept'] and c['kept']['estimate']==a['kept']['estimate']
        assert all(d['written'] is None for d in b['decisions'])
        assert all(d['use']==(d['written'] is not None) for d in a['decisions'])
        assert result['pairs'][i]['vs']['divergence']['first'] is None
    assert len(data['rows'])==78 and result['blocked']==[6,'unit','launch']


def test_outcomes_and_controls(records):
    _,result,_,_ = records
    controls = result['contrasts']
    assert controls['monitor']['direct_gain']==2 and controls['monitor']['direct_loss']==0
    assert controls['monitor']['without_best']==2 and controls['monitor']['total']==6
    assert controls['ordinary']['total']==-12 and not result['passed']
    assert result['unit_n']==6 and result['unit']['vs_proposal']['total']==-4
    for p in result['pairs']:
        d = p['vs']['monitor']
        assert d['delta']==p['scores']['proposal']-p['scores']['monitor']
        if d['first'] is not None:
            assert d['gain'][0]==d['gain'][1]
    for panel in ('914','1102'):
        assert all(r['switches']==0 for r in result['transfer'][panel]['trials'].values())
    assert result['transfer']['909']['unit']['score']['total']==144


def test_measurement_mass(records):
    _,result,_,use = records
    for role,rows in use['roles'].items():
        lost = [r for g in rows for r in g['removed']]
        count = result['counts'][role]
        assert count['optical']==count['retained']['n']+len(lost)
        weight = count['retained']['denominator']-1
        assert count['weight']==pytest.approx(weight/(weight+sum(r['weight'] for r in lost)))
    assert result['counts']['proposal']['retained']['judge']==143
    assert result['counts']['divergence']['retained']['judge']==161


def test_native_witnesses(records):
    data,result,_,_ = records
    witness = json.loads((ROOT/'witness.json').read_text())
    assert all(source.digest(p)==h for p,h in witness['pins'].items())
    assert set(witness['proofs'])=={'9-proposal','15-proposal','15-monitor'}
    for name,g in data['branches'].items():
        i,role = name.split('-')
        assert grade.judge(g)['awards']==result['pairs'][int(i)]['scores'][role]
        if name in witness['proofs']:
            assert grade.judge(dict(g,proof=witness['proofs'][name]))['replayed']
