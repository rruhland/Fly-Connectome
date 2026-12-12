"""Require full launch reissue and log any discrepancy in the bounce fingerprint."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import tt855_opening_authority as T
from .tt4_transfer_trial import _read,_write,_hash

O,A,S = T.O,T.A,T.S
original = O.branch


def branch(c,state,u):
    p = _read(Path(c['origin']))['points'][c['point']]
    t = c['t']
    if np.array_equal(u,p['actions'][t:]):
        return original(c,state,u)
    assert np.max(np.abs(u))<=.8000001 and np.max(abs(u[:,5]))==0
    a = S.M.WORLD[0][0]
    with enabled([]):
        a.launch(p['shot'],card=p['card'])
        a.partner.reset(seed=p['card']['seed'])
        for v in p['actions'][:t]:
            end,cap,_ = O.advance(a,v)
            assert not end and not cap
        assert a.joints.tolist()==p['windows'][0]['pre'][-8]['q']
        for j in range(170):
            end,cap,info = O.advance(a,u[j] if j<len(u) else np.zeros(6))
            assert not cap
            if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
                break
        offers = O.rally_outcomes(a.events)
        assert len(offers)==1 and offers[0]['reward'] is not None
        w = a.point_placements()['delivered'][0]
        arrival = A.receipts.arrival(a.events,w)
        old = p['placements']['delivered'][0]
        assert T.digest_json(w['far_contact'])==T.digest_json(old['far_contact'])
        def sep(events):
            return next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket')
        assert T.digest_json(sep(a.events))==T.digest_json(sep(p['events']))
        err = {k:float(np.max(np.abs(np.subtract(w['near_bounce'][k],old['near_bounce'][k]))))
               for k in ('time','ball','velocity','spin','location')}
        hit = w['near_contact']
        return dict(legal=offers[0]['legal'] and arrival==c['arrival'],award=offers[0]['legal'],
                    arrival=arrival,delta=err,events=T.digest_json(a.events),ticks=j+1,
                    hit=hit['step'] if hit else None,commands=T.digest_json(u.tolist()))


enabled = S.C.NEAR.local.partner.enabled


def run():
    summary = T.ROOT/'summary.json'
    s = _read(summary)
    p = _read(T.PLAN)
    assert s['protocol']==_hash(T.PLAN)
    files = [Path(__file__),T.PLAN,T.ROOT/'resume.json',summary]
    S.C.worker([1])
    S.M.WORLD[0][0].max_steps = 1000000
    for i,c in enumerate(p['cases']):
        f = T.ROOT/f'probe-{i:02}.json.gz'
        files.append(f)
        assert _hash(f)==s['files'][f.name]
        old = _read(f)
        with enabled([]),patch.object(S.M.C.core,'draw',A.DRAW),patch.object(O,'branch',branch):
            r = T.trial(c,i)
        assert T.digest_json(r)==T.digest_json({k:old[k] for k in r})
        print(i,len(r['moves']),flush=True)
    _write(T.ROOT/'verified.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        repair='TT855 resume compared live tuples with the archived JSON lists. '
        'Canonicalize both contact and departure with the same JSON digest. '
        'All searches, candidates, replay labels and bounce discrepancies '
        'reproduced. No timing comparisons.'))


if __name__=='__main__':
    run()
