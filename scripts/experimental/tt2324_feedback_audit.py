"""Rebuild the practice decisions solely from public movement records."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2323_feedback_practice as H
from .tt4_transfer_trial import _read,_write,_hash

G,B,S,Q,F = H.G,H.B,H.S,H.Q,H.F
ROOT = H.ROOT


def load():
    parts = []
    for j in range(3):
        f = ROOT/f'part-{j}.npz'
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(H.PLAN))
        with np.load(f) as g:
            parts.append(dict(g))
    return {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}


def audit(data):
    # Retrain on the earlier 14 alone and recover candidate scores in one batch.
    train = B.load()
    prior = {k:v[train['k']<14] for k,v in train.items()}
    keep = train['k']>=14
    for j,mode in enumerate(G.MODES):
        model = G.train(prior,mode)
        mask = data['mode']==j
        x,valid = G.features(data['x'][mask],data['eta'][mask],data['enc'][mask],data['ref'][mask],mode)
        np.testing.assert_array_equal(valid,data['valid'][mask])
        pred = model.predict(x)
        if mode=='command':
            assert valid.all()
            fallback = model
        np.testing.assert_allclose(pred[valid],data['score'][mask][valid],atol=1.e-11)
        with np.load(G.DATA) as base:
            a,b = G.extract({k:v[keep] for k,v in train.items()},mode)
            np.testing.assert_allclose(model.predict(a[b]),base['scores'][j,b],atol=1.e-11)
    short = ~data['valid']
    if short.any():
        x,_ = G.features(data['x'][short],data['eta'][short],data['enc'][short],data['ref'][short],'command')
        np.testing.assert_allclose(fallback.predict(x),data['score'][short],atol=1.e-11)
    return train['paid'][keep].reshape(63,24)[:,:6]


def report():
    paths = [Path(__file__),H.PLAN]+[ROOT/f'part-{i}.{ext}' for i in range(3) for ext in ('npz','json')]
    assert all(_hash(Path(f))==h for f,h in _read(H.PLAN)['pins'].items())
    d = load()
    initial = audit(d)
    _,bank,order = Q.load()
    rows = list(B.V.records())[S.N:]
    first = np.full((63,4),25)
    robust = np.zeros((63,4),bool)
    for k,(_,_,r,p,w) in enumerate(rows):
        t = w['ticks'][0]
        q,eta = S.P.K.predict(t['x'],H.U.D.Z.E.bank()[2])
        start,noise = H.context(k,bank,order['coverage'],t,eta)
        for j,mode in enumerate(G.MODES):
            mask = (d['k']==k)&(d['mode']==j)
            obs = {n:v[mask] for n,v in d.items()}
            assert (obs['prefix']==r['prefix']).all() and (obs['eta']==eta).all()
            assert (obs['x']==t['x']).all() and (obs['onset']==t['q'][:5]).all()
            np.testing.assert_allclose(obs['enc'][:,0]-t['q'][:5],0.,atol=1.e-10)
            np.testing.assert_array_equal(obs['legal'][:6],initial[k])
            fields = ('score','legal')
            blocks = iter([{n:obs[n][a:a+6] for n in fields} for a in range(0,mask.sum(),6)])
            h = H.history(start,noise,lambda _:next(blocks))
            np.testing.assert_allclose(h['moves'],obs['moves'],atol=1.e-10)
            assert np.all(obs['shifts']==obs['shifts'][0])
            if h['legal'].any():
                first[k,j] = np.argmax(h['legal'])+1
                robust[k,j] = obs['shifts'][0].all()
            else:
                assert mask.sum()==24
    groups = {}
    for name,sl in [('rapid',slice(20)),('drill',slice(20,63))]:
        ref = _read(F.ROOT/'summary.json')['groups'][name]
        outcomes = {}
        for j,mode in enumerate(G.MODES):
            wins = first[sl,j]
            outcomes[mode] = dict(curve=[int((wins<=b).sum()) for b in (6,12,18,24)],
                robust=int(robust[sl,j].sum()),saved_by_body=int(((first[sl,0]<25)&(wins==25)).sum()),
                lost_by_body=int(((first[sl,0]==25)&(wins<25)).sum()))
        a = outcomes['body']['curve'][-1]
        groups[name] = dict(outcomes=outcomes,graded=ref['graded']['curve'],tied=ref['wins']['curve'],
            passed=a>=max(ref['wins']['curve'][-1]+3,outcomes['command']['curve'][-1]+2,
                          ref['graded']['curve'][-1]-2))
    return dict(pins=S.W.T.G.B.A.pins(paths),groups=groups,first=first.tolist(),
        passed=all(g['passed'] for g in groups.values()))


if __name__=='__main__':
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['groups'],s['passed'])
