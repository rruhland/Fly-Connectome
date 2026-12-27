import gzip
import json
import subprocess

import numpy as np
import pytest

from scripts.continual import response_trial as sim, landing_access as land
from scripts.continual.opening_margin import count


def test_schedule_and_scope():
    old = sim.active.launch
    with sim.config():
        for g in range(4):
            assert sim.active.launch is sim.launch
            levels = [sim.active.level(g,i) for i in range(6)]
            assert (levels[0]>.7)==(g in (0,3))
            assert levels[:2]==levels[4:] and levels[2]!=levels[1]
            assert levels[2]==levels[3] and sim.active.level(g,8) is None
    assert sim.active.launch is old


def test_public_response_matches_js():
    js = """
    process.env.CL1693='signed';
    const {read,correct}=require('./scripts/continual/response_trial.cjs');
    const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(data.map(([b,h,m])=>{
      const r=read(b,m);
      return [r,correct(h,r,m)];
    })));
    """
    inputs,expected = [],[]
    for mode in sim.MODES:
        key = 'size' if mode=='size' else 'signed'
        model = json.loads((sim.fit.ROOT/f'{key}.json').read_bytes())
        prior = model['prior']
        for diff in (-2.,-.19,0.,.23,1.5):
            body = prior+np.array([diff,0.,0.])
            v = sim.fit.read(body,prior)
            r = -v if mode=='reverse' else 0. if mode=='erase' else v
            w = sim.fit.gains(r,key)@np.array(model['weights'])
            for h in (0.,-2.1,-5.,-14.,-27.):
                inputs.append([body.tolist(),h,mode])
                expected.append([r,sim.fit.prior.basis([h],model['centers'])[0]@w])
    obs = subprocess.check_output(['node','-e',js],input=json.dumps(inputs),text=True)
    np.testing.assert_allclose(json.loads(obs),expected,atol=1.e-10)


@pytest.mark.parametrize('g',range(4))
def test_each_coupled_record(g):
    report = json.loads((sim.ROOT/f'check-{g}.json').read_bytes())
    for mode in sim.MODES:
        rows = json.loads(gzip.decompress(sim.path(g,mode).read_bytes()))
        assert len(rows)==7 and report['proof'][mode]['reissued']==525
        for r,d in zip(rows,report['rows'],strict=True):
            assert r['seed']==d['seed']
            assert count(r,45)==d[mode]['hits'] and count(r,50)==d[mode]['high']
            if r['offer']==8:
                assert not any(t['started'] for t in r['trace'])
            else:
                assert any(t['started'] for t in r['trace'])
                assert d['signed']['hits']==d['erase']['hits']==d['reverse']['hits']==d['size']['hits']


def test_steering_and_expiry():
    tape = np.zeros((18,5))
    tape[:,0] = 26
    u = land.steer(tape,3,11)
    np.testing.assert_array_equal(u[0],tape)
    assert np.all(u[:,:3]==tape[:3]) and np.all(u[:,11:]==u[:,10:11])
    assert abs(np.diff(u,axis=1)).max()<=4 and abs(u).max()==34
    assert np.all(u[:,:,1:4]==tape[:,1:4])


def test_axis_controls():
    base = json.loads((land.ROOT/'results.json').read_bytes())
    axes = json.loads((land.ROOT/'axes.json').read_bytes())
    for r,b in zip(axes['rows'],base['rows']['revision'],strict=True):
        assert r['seed']==b['seed']
        assert b['hits']==b['scores'][0]==b['both']['best']
        c = r['events'][1+b['hits']]
        np.testing.assert_allclose(c[:5],b['miss'],atol=1.e-8)
        assert np.linalg.norm(c[5:7])<=c[2]+1.e-8
        for k in ('start','revision','later'):
            d = r[k]
            assert d['n'][0]==b['hits'] and d['floor'][0]==b['low']
            v = np.array(d['floor'])[d['unique']]
            assert len(v)==len(set(d['unique']))
            assert d['viable']==[int(sum(v>=i)) for i in (1,2,3)]
            assert np.all(np.array(d['floor'])<=d['n'])


def test_drift_uses_only_observations_through_revision():
    from scripts.continual import landing_access_drift as d
    rows = list(d.compare())
    assert len(rows)==12 and sum(r['outside'] and r['match'] for r in rows)==10
    trial = json.loads(gzip.decompress(sim.path(0,'signed').read_bytes()))[0]
    trace = trial['trace']
    end = next(i for i,t in enumerate(trace) if t['choice'] and t['effect']['n']==1 and
               t['effect']['request'] and t['effect']['ratio'] is not None)
    assert d.drift(trace[:end]) is None
    assert d.drift(trace[:end+1])==d.drift(trace)
