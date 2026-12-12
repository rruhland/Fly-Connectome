from pathlib import Path

from scripts.experimental import tt943_memory_type as runner,tt944_posture_warning as W
from scripts.experimental.tt4_transfer_trial import _hash,_read

Q = runner.Q
T,U,A = Q.T,Q.U,Q.A


def check(module):
    p = _read(module.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    return p,s


def test_right_pulses():
    p,s = check(U)
    results = []
    for job,h in zip(p['jobs'],s['files'],strict=True):
        f = U.ROOT/('probes-%02d-%02d.json.gz'%(job['i'],job['j']))
        z = _read(f)
        assert _hash(f)==h and s['protocol']==z['protocol'] and z['job']==job
        for r in z['records']:
            c = r['case']
            assert [a['j'] for a in r['results']]==list(range(-5,6))
            paid = [a['j'] for a in r['results'] if a['v']['legal']]
            assert c['paid']==(0 in paid)
            results.append(dict(i=job['i'],leg=c['leg'],base=c['paid'],paid=paid))
    assert s['results']==results and len(results)==11
    assert sum(r['base'] for r in results)==7
    assert sum(len(r['paid']) for r in results)==69
    assert not any(r['paid'] for r in results if not r['base'])
    assert not s['advance']


def test_transfer_width_warning():
    _,a = check(A)
    _,b = check(T)
    assert [v['faults'] for v in a['stats']]==[4,5]
    assert all(v['wins']==6 and not v['advance'] for v in a['stats'])
    right = [r for r in a['rows'] if r['skill']=='right']
    flags = [r for r in right if r['pred'][0]['width']>.7625]
    assert len(right)==11 and len(flags)==3 and not any(r['paid'] for r in flags)
    flags = [r for r in b['rows'] if r['pred']['width']>.7625]
    assert b['slow']==3 and len(b['rows'])==26
    assert len(flags)==13 and sum(r['paid'] for r in flags)==3 and not b['advance']


def test_negative_steering():
    p,s = check(Q)
    assert s['repair']==_hash(runner.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(runner.PLAN)['pins'].items())
    data = {}
    for i,(r,h) in enumerate(zip(p['cases'],s['files'],strict=True)):
        f = runner.path(i)
        z = _read(f)
        assert z['r']==r and z['protocol']==s['protocol'] and _hash(f)==h
        assert [v['sign'] for v in z['rows']]==[0,1,-1]
        assert len({v['arrival'] for v in z['rows']})==1
        for v in z['rows']:
            assert v['pred']==r['pred'] and Q.digest_json(v['tape'])==v['replay']['commands']
        grade = [int(v['replay']['legal']) for v in z['rows']]
        assert r['paid']==bool(grade[0])
        data.setdefault(r['job']['tag'],[]).append(grade)
    assert data==s['grades'] and not s['advance'] and s['lost']==1


def test_control_four_forecast():
    _,s = check(W)
    train = [v for v in s['rows'] if v['job']['tag'] in ('trio','combined')]
    test = [v for v in s['rows'] if v not in train]
    assert W.fit(train,3,1)==s['rules']['wrist']==s['rules']['best']
    assert W.fit(train,3,1,True)==s['rules']['rotate']
    for name,h in s['rules'].items():
        assert s['result'][name]==dict(train=W.grade(h,train),test=W.grade(h,test))
    assert not s['advance'] and s['result']['wrist']['test']['lost']==3


def test_rest_posture():
    from scripts.experimental import tt945_recovery_posture as Z
    p,s = check(Z)
    z = _read(Z.ROOT/'rest.json')
    assert not s['advance'] and s['study']==_hash(Z.ROOT/'rest.json')
    assert z['stats']['total']==77 and z['stats']['median']==5 and s['replies']==1
    assert Z.right(Z.ROOT,'rest')==s['right'][1]
    state = p['start']
    for i,h in zip(Z.Y.INDICES,z['files'],strict=True):
        f = Z.ROOT/f'rest-{i:02}.json.gz'
        g = _read(f)
        assert _hash(f)==h and g['protocol']==s['protocol'] and g['start']==state
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert Z.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
        Z.G.check_families(g)
        state = g['end']


def test_shared_calibration():
    from scripts.experimental import tt946_history as V
    _,s = check(V.Q)
    assert s['history']==_hash(V.PLAN)
    assert all(_hash(Path(f))==h for f,h in _read(V.PLAN)['pins'].items())
    rows = [v for v in _read(W.ROOT/'summary.json')['rows'] if v['job']['tag'] in ('trio','combined')]
    assert s['train_fidelity']==V.Q.fidelity(rows,V.Q.np.array(s['initial']))
    assert s['train_fidelity']['agreement']==23/29
    assert 'weights' not in s and not s['advance']


def test_net_cord_award():
    from scripts.experimental import tt948_practice_award as B
    for mod,expected in ((B.Q,27),(B,29)):
        p,s = check(mod)
        assert s['original']==expected and s['tapes']==39
        assert s['advance']==(expected==29)
        wrong = []
        controls = []
        for i,(b,h) in enumerate(zip(p['jobs'],s['files'],strict=True)):
            f = mod.ROOT/f'point-{i:02}.json'
            z = _read(f)
            assert _hash(f)==h and z['protocol']==s['protocol']
            for c,r in zip(b['cases'],z['rows'],strict=True):
                assert c==r['c']
                if c['paid']!=r['anchor']:
                    wrong.append((b['job']['i'],c['k']))
                controls.extend(r['extra'])
        assert wrong==([(7,1),(13,12)] if expected==27 else [])
        assert len(controls)==39 and all(x==y for x,y in controls)
    assert len(p['cords'])==2
    code = B.inject(B.L.F.CPP.read_text())
    assert 'geom == net) continue' in code and 'land_y = y; best = 0.' in code


def test_population_uses_awards():
    import numpy as np
    from scripts.experimental import tt949_population_learning as A
    p = _read(A.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    z = _read(A.ROOT/'fit.json.gz')
    assert z['protocol']==_hash(A.PLAN)
    labels = [int(c['paid']) for b in p['jobs'] for c in b['cases']]
    assert len(labels)==29 and sum(labels)==16
    assert [v[0] for v in z['rows']]==labels
    assert z['stats']==A.score(z['rows'])
    assert z['advance']==(z['stats']['net']>=3)
    history = iter(z['history'])

    def fake_awards(d):
        h = next(history)
        assert list(d.shape)==[25,20,5]
        assert not np.any(d[:,8:]) and not np.any(d[0])
        return np.array(h['paid'])

    from unittest.mock import patch
    with patch.object(A,'batch',lambda grades,params:fake_awards(
            np.pad(np.cos(np.outer((np.arange(8)+.5)*np.pi/8,np.arange(2)))@params,
                   ((0,0),(0,12),(0,0))))):
        w,h = A.learn([],labels,p['seed'])
    assert np.allclose(w,z['weights']) and len(h)==3
    for i,r in enumerate(h):
        np.testing.assert_allclose(r['cost'],z['history'][i]['cost'])
        np.testing.assert_allclose(r['params'],z['history'][i]['params'])
