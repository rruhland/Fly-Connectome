"""CL020. Conditional posture correction and independent native archive scoring."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import flight_screen as fs
from .early_warning import read, digest

ROOT = Path('artifacts/cl020_flight_stroke')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('original','carry','frozen','cold','wrong','wins','drag','hindsight')
LIMIT = np.array([.08]*5+[1.])


def fold(error, sign):
    return np.array(error)*[sign/.01, 1/.03, 1/.03]


def fit(gram, innovation, old_coef):
    # Joint ridge. Eliminate the old kernel weights, then solve the 3x3 system.
    projected = np.linalg.solve(gram+.12*np.eye(len(gram)), innovation)
    cross = .12*innovation.T
    weights = np.linalg.solve(np.eye(3)+cross@projected,cross@old_coef)
    return projected, weights


def change(prediction, reference, sign, match, model):
    projected, weights = model
    remaining = fold(np.asarray(prediction)-reference, sign)-match@projected
    shift = (remaining@weights)*[sign,1.,1.,1.,sign,1.]
    return np.clip(shift,-LIMIT,LIMIT)


def train(k, pins, held):
    cache = {}
    def fetch(path):
        p = Path(path)
        if p not in cache:
            pins[str(p)] = digest(p)
            cache[p] = read(p)
        return cache[p]
    prior = fetch(k.ROOT/'summary.json')
    assert digest(k.DATA) == prior['data']
    pins[str(k.DATA)] = digest(k.DATA)
    with np.load(k.DATA) as data:
        old = dict(data)
    keys, errors, offsets = [], [], []
    for group in k.W.GROUPS[:3]:
        for r in fetch(group.ROOT/'summary.json')['rows']:
            assert r['launch'] not in held
            ticks = fetch(r['f'])['points'][r['point']]['windows'][r['leg']]['ticks']
            x = ticks[0]['x']
            sign, key, guess = k.prior(x)
            t = next(j for j,row in enumerate(ticks) if row['x'] and row['x'][1]<=fs.m.Y)
            target = fs.m.crossing(ticks[t-1]['x'],ticks[t]['x'],t)
            keys.append(key)
            errors.append(fold(target-fs.m.project(x)[0],sign))
            offsets.append(guess)
    np.testing.assert_array_equal(keys,old['keys'])
    gram = k.kernel(old['keys'],old['keys'])
    np.testing.assert_allclose((gram+.12*np.eye(133))@old['coef'],old['goals']-offsets,atol=1e-10)
    return old, fit(gram,np.array(errors),old['coef'])


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt2311_rapid_transfer as audit
    ref = audit.check('carry')
    s.X.verify()
    pins = {str(p):digest(p) for p in (PLAN,fs.ROOT/'results.json',s.ROOT/'carry.npz',
                                        s.X.ROOT/'summary.json',s.P.F.BANK)}
    recorded = read(fs.ROOT/'results.json')
    public = fs.forecasts()[0]
    assert recorded['advance'] and public == [{k:v for k,v in r.items() if k != 'native'}
                                              for r in recorded['rows']]
    recorded = dict(rows=public)
    held = {r['launch'] for r in recorded['rows']}
    k = s.P.K
    old, model = train(k,pins,held)
    rows = []
    a, motor, sim = s.L.setup(0)
    items = s.cases(motor)
    with s.L.P.T.course(a), s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,cut,latch,reference,q,eta,base,*_) in enumerate(items[14:],14):
            assert r['prefix'] == ref['prefix'][i]
            o = next(h for h in recorded['rows'] if (h['file'],h['point'],h['leg'])==
                     (r['f'],r['point'],r['leg']))
            assert r['launch']==o['launch'] and o['panel']==r['panel']
            x = r['onset']
            sign,key,_ = k.prior(x)
            match = k.kernel(key[None],old['keys'])[0]
            pose, clock = k.predict(x,old)
            np.testing.assert_allclose(np.r_[pose,clock],np.r_[q,eta],atol=1e-10)
            preds = o['predicted'] | {'hindsight':o['optical']}
            corrections = np.vstack([np.zeros(6)]+[
                change(preds[role],preds['drag'],sign,match,model) for role in ROLES[1:]])
            tapes = np.concatenate([s.P.T.motion(reference,motor.limits,q+d[:5],eta+d[5],base)
                                    for d in corrections])
            assert np.max(np.abs(tapes)) <= .8
            events, hits = [], []
            for dz in (0.,-.001,.001):
                state = s.A.shifted(a,cut,dz) if dz else cut
                out = s.D.score(a,sim,state,latch,tapes)
                events.append(out['legal'].astype(bool).tolist())
                hits.append((out['approach'][:,18]>0).tolist())
            assert events[0][0] == ref['legal'][i,0]
            if events[0][0]:
                np.testing.assert_array_equal([e[0] for e in events[1:]],ref['shifts'][i,0])
            rows.append(dict(panel=r['panel'], launch=r['launch'], leg=r['leg'], prefix=r['prefix'],
                             fast=o['fast'], delta=corrections.tolist(), awards=events, hits=hits,
                             changes=np.linalg.norm((tapes-tapes[:1]).reshape(len(tapes),-1),axis=1).tolist()))
    receipt = dict(rows=rows,roles=ROLES,pins=pins,code=digest(Path(__file__)),
                   weights=model[1].tolist(),cpu=process_time()-start)
    (ROOT/'native.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(receipt['cpu'], len(rows))


if __name__ == '__main__':
    run()
