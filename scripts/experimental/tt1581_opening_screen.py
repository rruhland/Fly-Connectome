"""Screen the pinned starts for the existing TT994 unusual optical trigger."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt1580_opening_roster as D, tt1535_opening_probe as M
from .tt4_transfer_trial import _hash, _read, _write

R, T = M.R, M.T
SCREEN = D.ROOT/'screen.json'


def memory(g):
    if 'right' in g['start']:
        return T.Memory('carry',g['start'])
    return T.Memory('carry',dict(_read(M.BASE)['end'],**g['start']))


def first(a,b):
    return next((j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y),None)


def inspect(m,g,p):
    w = p['windows'][0]
    t = w['t']
    old = p['actions'][t:t+len(w['ticks'])]
    mem = memory(g)
    prior, note = M.inspect(m,mem,w)
    diff = first(old,prior)
    if 'right' in g['start']:
        assert diff is None
        assert R.digest_json(mem.state())==w['memory']
    with patch.object(m,'mode','unusual'):
        other, check = M.inspect(m,mem,w)
    change = first(prior,other)
    z = (note or {}).get('reflex')
    ratio = z['ratio'] if z else None
    offered = bool(z and z['offered'])
    active = offered and ratio>1.
    assert active==bool(((check or {}).get('reflex') or {}).get('action'))
    assert change is None or (active and change>=10)
    return dict(first_prior=diff,first_unusual=change,ratio=ratio,offered=offered,
                active=active,packet=R.digest_json([w['pre'],w['ticks'][:11]]))


def screen(slot):
    start = process_time()
    p = _read(D.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    m = T.motor('prior')
    avoid = _read(M.L.PLAN)['deck']['fingerprints']
    seen,rows = set(),[]
    with T.course(a):
        for r in p['cases']:
            f = Path(r['f'])
            g = _read(f)
            plan = f.parent/'protocol.json'
            assert g['protocol']==_hash(plan) and g['complete'] and g['index']==r['slot']
            pt = M.opening(g)
            launch = str(pt['card']['id'])
            fp = _read(plan)['deck']['fingerprints'][launch]
            reason = ('TT1502' if launch in avoid or fp in avoid.values() else
                      'repeat' if fp in seen else None)
            seen.add(fp)
            result = {} if reason else inspect(m,g,pt)
            rows.append(dict(**r,launch=int(launch),fingerprint=fp,skip=reason,
                             assigned=g['points'][0]['card']['id'],**result))
            if len(rows)%20==0:
                print(len(rows),round(process_time()-start,2),flush=True)
    files = [Path(m.__file__) for m in (M,R,T,T.E,T.Gate)]
    files.append(Path(__file__))
    _write(SCREEN,dict(protocol=_hash(D.PLAN),rows=rows,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))
    print([(r['panel'],r['slot'],r.get('active'),r.get('first_prior'),r['skip']) for r in rows
           if r['skip'] or r['active'] or r['first_prior'] is not None])


if __name__=='__main__':
    screen(sys.argv[1])
