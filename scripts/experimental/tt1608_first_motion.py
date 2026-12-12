"""Separate early preparation from re-reading an incoming shot six ticks later."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1607_repeated_cuts as B, tt1601_warning_practice as U
from .tt4_transfer_trial import _read,_write,_hash
D,P,T = U.D,U.P,U.T
ROOT = Path('artifacts/tt1608_first_motion')
PLAN = ROOT/'protocol.json'
ROLES = ['early','catch_up','revised']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(B.__file__),Path(U.__file__),Path(T.__file__),U.BANK,
             U.PLAN,U.ROOT/'summary.json',B.PLAN,B.DATA,B.ROOT/'summary.json',D.DATA,D.PLAN]
    assert not _read(B.ROOT/'summary.json')['errors']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='Matched 40 direct programs from TT1601. Compare taking '
        'over at onset, letting ordinary control run for six ticks then trying to '
        'reach the same scheduled reference, or setting a new schedule with the '
        'latest public packet. Compute each separately on the same physical arrivals. '
        'Reuse archived scores for TT1430 revised, checking original outcomes. '
        'No TT1507 seed launches. Report fault coverage and lost opportunities '
        'on the 82 TT1430 and separately on the 23 TT1605 prior approaches. '
        'Historical action coverage, no controller selection or streak inference.',
        gate='If early control yields >=4 net extra faults with a legal option '
        'on mixed and >=2 extra on TT1605 vs revised, move practice to onset. '
        'Use catch-up to determine whether early motion itself helped.'))


def catch_up(tick,ref,limits,early):
    step = limits[0,:5]
    # The scheduled reference already includes target clipping and speed limits.
    goals = np.asarray(tick['ref'][:5])+np.cumsum(step*early,axis=1)
    now = np.asarray(ref[:5])
    out = np.zeros_like(early)
    for j in range(26):
        out[:,j] = np.clip((goals[:,6+j]-now)/step,-.8,.8)
        now = now+step*out[:,j]
    return out


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    losses = np.array([not r['paid'] for r in rows])
    solution = y[losses].any(2)
    return dict(n=len(y),faults=int(losses.sum()),solved=solution.sum(0).tolist(),
        union=int(solution.any(1).sum()),retained=(solution&solution[:,:1]).sum(0).tolist(),
        total_legal=y[losses].sum((0,2)).tolist(),best=y.sum(0).max(1).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    past = {r['prefix']:r for r in _read(U.ROOT/'summary.json')['rows']}
    with np.load(U.BANK) as f:
        coef,params = f['coef'],f['params'][:40]
    rows = []
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for panel,source in [('mixed',D),('1605',B)]:
            first,second = [list(source.load(m,k)) for k in (0,6)]
            for item,other in zip(first,second,strict=True):
                r,pt,w,c,latch = item
                assert r['prefix']==other[0]['prefix'] and r['launch'] not in _read(U.PLAN)['sources']
                t,h = [w['ticks'][k] for k in (0,6)]
                early = T.motion(t['x'],t['ref'],m.limits,coef,params)
                late = catch_up(t,h['ref'],m.limits,early)
                offer = [late]
                if panel=='1605':
                    offer.append(T.motion(h['x'],h['ref'],m.limits,coef,params))
                y = []
                for off,(_,_,_,cut,l),moves in [(0,item,early),(6,other,np.concatenate(offer))]:
                    u = np.concatenate([D.tape(pt,w['t']+off)[None],moves])
                    result = D.score(a,sim,cut,l,u)
                    assert result['legal'][0]==r['paid']
                    y.extend(result['legal'][1:].reshape(-1,40).tolist())
                if panel=='mixed':
                    y.append(past[r['prefix']]['legal'][1:41])
                rows.append(dict(panel=panel,launch=r['launch'],prefix=r['prefix'],paid=r['paid'],legal=y))
            print(panel,len(rows),round(process_time()-start,1),flush=True)
    s = {k:stats([r for r in rows if r['panel']==k]) for k in ('mixed','1605')}
    a,b = [v['solved'] for v in s.values()]
    ok = a[0]>=a[2]+4 and b[0]>=b[2]+2
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,passed=ok,cpu=process_time()-start))
    print(s,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
