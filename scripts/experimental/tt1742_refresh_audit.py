"""Check executed rates and reconstructed memory, and mark short replay windows."""
from pathlib import Path
import sys
if __name__=="__main__":
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1741_servo_practice as S
from .tt4_transfer_trial import _read,_write,_hash

R,D,P = S.R,S.D,S.P
Z = R.Z
ROOT = Path('artifacts/tt1742_refresh_audit')


def verify_memory(r,w):
    g = D.read(Path(r['f']))
    j = r['j'] if 'j' in r else r['point']
    k = r['k'] if 'k' in r else r['leg']
    mem = P.T.Memory('carry',g['start'])
    for i,p in enumerate(g['points'][:j+1]):
        for credit in p['credit'][:k if i==j else None]:
            mem.update(credit['eligibility'],credit['legal'])
    state = mem.state()
    if 'credit_updates' in g['start']:
        assert not g['start']['credit_updates'] and not g['end']['credit_updates']
        state['credit_updates'] = []
    assert P.R.digest_json(state)==w['memory'], (r['launch'],k)
    return k


def run(slot):
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    matches = {v['prefix'] for v in _read(R.ROOT/'summary.json')['rows']}
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for item in S.items(m):
            r,pt,w,c,l = item
            if r['family']=='other':
                continue
            k = verify_memory(r,w)
            contact = pt['placements']['delivered'][k]['near_contact']
            j = contact['step']-w['t']-1 if contact else None
            checks = []
            if r['prefix'] in matches:
                fixed = D.read(Z.L.ROOT/f"fixed-{r['slot']:02}.json.gz")['points'][r['point']]
                edits = R.T.pulses(w['ticks'][0]['x'])[[0,4]]
                z,_,_ = R.measure(a,sim,m,item,edits)
                for b,p in enumerate([pt,fixed]):
                    alt = p['windows'][k]
                    assert [t['x'] for t in alt['ticks'][:11]]==[t['x'] for t in w['ticks'][:11]]
                    end = p['placements']['delivered'][k]['near_contact']['step']
                    commands = np.array(p['actions'][w['t']+6:end])[:,:5]
                    err = np.max(np.abs(commands-z['rates'][b,:len(commands)]))
                    assert err<1.e-7, (r['launch'],b,err)
                    checks.append(dict(n=len(commands),error=float(err)))
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=k,j=j,
                short=j is not None and len(w['ticks'])<=j+2,
                early=j is not None and j<=10,checks=checks))
    assert len(rows)==85 and sum(len(r['checks']) for r in rows)==16
    files = [Path(__file__),Path(R.__file__),Path(S.__file__),R.PLAN,S.PLAN,R.ROOT/'summary.json']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(ROOT/'summary.json',dict(pins=pins,rows=rows))
    print(sum(c['n'] for r in rows for c in r['checks']),max(c['error'] for r in rows for c in r['checks']))
    print([(r['launch'],r['leg'],r['short'],r['early']) for r in rows if r['short'] or r['early']])


if __name__=='__main__':
    run(sys.argv[1])
