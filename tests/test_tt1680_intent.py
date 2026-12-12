from pathlib import Path

import numpy as np

from scripts.experimental import tt1680_intent as T
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_no_surprise_and_bounded_correction():
    rng = np.random.default_rng(1680)
    data = rng.normal(size=(30,11)),rng.normal(size=(30,20)),rng.normal(size=(30,14,5))
    intent = T.Intent(data,data[0][0],1.1)
    base = intent.schedule.copy()
    obs = intent.expected.copy()
    np.testing.assert_array_equal(intent.correct(obs,.1),base)
    obs[:5] += 20
    np.testing.assert_array_equal(intent.correct(obs,.1,body=True),base)
    changed = intent.correct(obs,.1)
    assert .01<abs(changed-base).max()<=.15+1.e-12
    np.testing.assert_array_equal(intent.schedule,base)


def test_restricted_joint_motion_and_single_award():
    limits = np.stack([np.full(6,.1),-np.ones(6),np.ones(6)])
    ref = np.array([.2,0.,0.,.7,.8,0.])
    goals = np.full((2,14,5),3.)
    goals[1] *= -1
    moves = T.drive(goals,ref,limits)
    assert moves.shape==(2,32,5) and abs(moves).max()<=.8 and not moves[:,14:].any()
    issued = ref[:5]+np.cumsum(.1*moves,axis=1)
    assert abs(issued).max()<=1.+1.e-12
    data = np.zeros((1,11)),np.zeros((1,20)),np.zeros((1,14,5))
    args = data,np.ones(11),np.ones(20),ref,limits[0],moves[1],-1,.1
    assert T.feedback(*args,False) is data
    updated = T.feedback(*args,True)
    assert all(len(a)==2 for a in updated) and all(len(a)==1 for a in data)
    np.testing.assert_allclose(T.M.fold(updated[2][-1],-1,.1),issued[1,:14])


def test_physical_record_and_separation():
    p = _read(T.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN)
    mixed,rows = s['mixed'],s['rows']
    assert len(mixed)==82 and len(rows)==92
    assert len({r['prefix'] for r in mixed+rows})==174
    assert T.report(mixed,rows)==s['result']
    for key in ('release','launch'):
        train = set(p['launches' if key=='launch' else key])
        dev = {r[key] for r in mixed}
        test = {r[key] for r in rows}
        assert train.isdisjoint(dev|test) and dev.isdisjoint(test)
    size = p['n']
    for r in rows:
        assert size==r['n']
        if r['alert']<=.5:
            assert len(set(r['legal'][:-1]))==1
        else:
            assert r['legal'][4]==r['legal'][5]
        size += r['legal'][4]


def test_trust_uses_only_chosen_feedback():
    from scripts.experimental import tt1681_gain as G
    s = _read(G.ROOT/'summary.json')
    assert s['protocol']==_hash(G.PLAN)
    assert all(_hash(Path(f))==v for f,v in _read(G.PLAN)['pins'].items())
    assert G.report(s['rows'])==s['total']
    keys = np.array([v['obs'] for v in s['mixed']])
    labels = np.array([v['legal'] for v in s['mixed']],float)
    models = [G.Trust(keys,labels,role) for role in G.ROLES[1:]]
    for r in s['rows']:
        x = np.array(r['obs'])
        for i,model in enumerate(models,1):
            v,g = model.predict(x)
            np.testing.assert_allclose(v,r['predictions'][i-1])
            np.testing.assert_allclose(g,r['gain'][i-1])
            assert 0<=g<=2
            act = int(v[1]>v[0] and r['alert']>.5)
            assert act==r['act'][i]
            if not act:
                assert r['legal'][i]==r['legal'][0]
            model.observe(x,act,r['legal'][i])


def test_previous_credit_identifies_changed_decisions():
    from scripts.experimental import tt1681_gain as G
    rows = _read(G.ROOT/'summary.json')['rows']
    assert [i for i,r in enumerate(rows) if r['legal'][2]!=r['legal'][3]]==[10,71,80]
    # Contributions to the score difference at decision time. Preserve the
    # recorded interventions and all other residuals, including later ones.
    for i,j,expected in [(10,8,.149462),(71,45,.146778)]:
        past,r = rows[j],rows[i]
        assert not past['act'][3] and not past['legal'][3]
        k = np.exp(-np.sum((np.array(past['obs'])-r['obs'])**2)/32)
        term = .35*k*past['predictions'][2][0]
        np.testing.assert_allclose(term,expected,atol=1.e-6)
        a,b = r['predictions'][2]
        assert 0<b-a<term and r['act'][3] and not r['act'][2]
