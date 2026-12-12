from pathlib import Path
import numpy as np
from scripts.experimental import tt826_prior_recall as E, tt828_forward_influence as F
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_old_contact_and_memory_holdouts():
    t = _read(E.V.ROOT/'summary.json')
    assert not t['imitate'] and not t['after']
    assert t['pooled']['legal']==[51,47,52,47]
    assert t['opening']==[0,1,0,1]
    assert all(_hash(E.V.path(c))==c['digest'] for c in t['rows'])
    s = _read(E.ROOT/'summary.json')
    assert s['source']==_hash(E.V.ROOT/'summary.json')
    assert s['advance'] and not s['credit']
    pred = _read(E.ROOT/'decisions.json')
    assert sorted(sum([d['held'] for d in pred['folds']],[]))==list(range(60))
    for f in pred['folds']:
        assert f['roles']['lifetime']['practice']==21
        assert not any(f['roles']['lifetime']['prediction'][-1])


def test_local_forward_influence_against_centered_difference():
    m = F.T.D.Motor()
    trial = _read(F.T.ROOT/'point-07-0.json.gz')
    c = trial['source']
    p = _read(Path(c['file']))['points'][c['point']]
    w = p['windows'][c['legs'][0]]
    x,y = w['ticks'][9:11]
    s = F.H.B.body(y['q'],x['q'],y['ref'])
    d = F.T.decode(m,w)[0]
    dz = np.random.default_rng(828).normal(size=d.shape)
    eps = 1.e-6
    q,_,_ = F.influence(m,s,d,None,'local')
    base = np.stack([s,s])
    drives = np.stack([d+eps*dz,d-eps*dz]).reshape(2,-1)
    hi,lo = F.T.B.H.C.anticipate(base,drives,m.limits,m.actor.gain,m.motor)
    np.testing.assert_allclose(q@dz.ravel(),(hi-lo)/(2.*eps),atol=1.e-7)
    r = _read(F.ROOT/'summary.json')
    assert not r['advance'] and r['held']['n']==51
