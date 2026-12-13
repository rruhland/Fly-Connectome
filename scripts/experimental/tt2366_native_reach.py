"""Reissue actual rally prefixes, then require a native award for each example."""
from pathlib import Path
import json
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2365_last_arrival as X
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2366_native_reach')
PLAN = ROOT/'protocol.json'
S,U = X.S,X.U
V = S.P.B
P = S.D.P


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (X,V,V.Z,P.cache,P.R.O)]
    files += [Path(__file__),X.PLAN,X.DATA,U.C.BANK,V.PLAN]
    files.extend(Path(g['f']) for g in _read(V.PLAN)['groups'])
    p = _read(X.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(pins=p['pins'],method='Hindsight reach audit of 14 TT2260 low '
        'deliveries. Preselect from nominal TT2360 winners, preferring paired '
        'then earlier index. Include own-case practice explicitly. For each '
        'selected stroke start from the original point launch, reissue all '
        'actions until the optical onset, verify encoders and the original '
        'far strike, then apply the 32 joint commands and hold until an '
        'actual award. Verify matching departure velocity. Each reissue '
        'stands alone and may never be added to another for a streak.'))


def examples():
    d,b,_ = U.load()
    for i,(group,_,r,p,w) in enumerate(U.T.C.D.B.V.records()):
        if group!='practice':
            break
        assert r['prefix']==b['prefix'][i]
        win = d['win'][i,1:]
        paired = d['shifted'][i,1:,:,0].all(1)
        cert = p['placements']['requested'][r['leg']]['preview']['reach_certificate']
        row = dict(i=i,leg=r['leg'],launch=r['launch'],prefix=r['prefix'],onset=w['t'],
                   cert=cert,index=None)
        if win.any():
            j = int(np.argmax(win.astype(int)+paired.astype(int)))
            row.update(index=j,own=bool(b['own'][i,j]),paired=bool(paired[j]),
                exit=d['exit'][i,j+1,2:5].tolist(),z=b['z'][j].tolist(),
                pose=d['pose'][i].tolist(),eta=float(d['eta'][i]))
        yield row,p,w


def replay(a,m,r,p,w):
    start = w['t']
    advance = P.R.O.advance
    P.cache._replay(a,p,0,start,advance)
    t = w['ticks'][0]
    np.testing.assert_array_equal(t['q'],a.joints)
    far = p['placements']['delivered'][r['leg']]['far_contact']
    events = json.loads(json.dumps(a.events))
    assert far in events and events==p['events'][:len(events)],(far,events[-3:])
    u = S.P.T.motion(t['ref'],m.limits,r['pose'],r['eta'],r['z'])[0]
    assert np.isfinite(u).all() and abs(u).max()<=.8
    index = len(a.events)
    for j in range(160):
        action = np.r_[u[j],0.] if j<len(u) else np.zeros(6)
        end,cap,info = advance(a,action)
        assert not cap
        for e in info['events']:
            if e['kind']=='legal_return' and e['side']==1:
                sep = next(v for v in a.events[index:] if v.get('collider')=='learner_racket')
                err = float(np.max(abs(np.subtract(sep['velocity'],r['exit']))))
                assert err<1.e-7
                return dict(award=e,separation=sep,error=err,steps=j+1,u=u.tolist())
        assert not end,(r['i'],a.events[-1])
    raise AssertionError('Missing native award')


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a,m,_ = S.L.setup(slot)
    a.max_steps = 1000000
    rows = []
    for r,p,w in list(examples())[slot::3]:
        proof = None
        if r['index'] is not None:
            with P.T.course(a),V.Z.enabled(a),P.S.C.NEAR.local.partner.enabled([]):
                proof = replay(a,m,r,p,w)
        print(r['i'],proof and proof['error'],flush=True)
        rows.append(dict(**r,proof=proof))
    _write(ROOT/f'part-{slot}.json.gz',dict(plan=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
