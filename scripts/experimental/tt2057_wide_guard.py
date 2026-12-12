"""Opt-in physical defense on wide escapes and independent native checks."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2056_wide_reply as G, tt1850_net_fallback as partner
from .tt4_transfer_trial import _hash,_read,_write

N,F = G.N,G.F
ROOT = Path('artifacts/tt2057_wide_guard')
PROFILE = 'tt2057-wide-escape-v1'
check_game = partner.check_game


@contextmanager
def enabled(arena):
    with partner.enabled(arena) as p:
        original = p.advance
        tried = None
        def advance():
            nonlocal tried
            original()
            if (len(p.requests)<2 or p.stroke is not None or p.plan_stage!=1
                    or p.requests[-1]['selected_index'] is not None or arena._last_hitter!=1
                    or p.reception!=arena.contacts):
                return
            req = p.requests[-1]
            if req is tried:
                return
            tried = req
            path = N.forecast(p)
            if not len(path) or abs(path[0,1])<.50:
                return
            note = dict(profile=PROFILE)
            with patch.object(N,'forecast',lambda _:path):
                G.solve(p,note)
            req['wide_defense'] = note
            if p.stroke is not None:
                req.update(selected_index=2,selected_sector='wide_defense',
                           selected_target=p.target.tolist(),commit_time_s=float(arena.data.time))
        with patch.object(p,'advance',advance):
            yield p


def verify(a,pt):
    a.launch(pt['shot'],card=pt['card'])
    p = a.partner
    p.reset(seed=pt['card']['seed'])
    paid = len(pt['placements']['delivered'])
    for i,u in enumerate(list(pt['actions'])+[[0.]*6]*120):
        _,_,end,cap,_ = a.exchange(np.asarray(u),N.W.W.motor.MP.FAR_COMMAND)
        assert not cap
        if end or sum(e['kind']=='legal_return' and e['side']==-1 for e in a.events)>paid:
            break
    j = max(i for i,e in enumerate(pt['events']) if e['kind']=='legal_return')+1
    assert N.W.digest_json(a.events[:j])==N.W.digest_json(pt['events'][:j])
    note = p.requests[-1].get('wide_defense')
    proof = None
    if sum(e['kind']=='legal_return' and e['side']==-1 for e in a.events)>paid:
        sep = next(e for e in reversed(a.events) if e.get('collider')=='rival_racket')
        raw = [np.asarray(sep[k]) for k in ('ball','velocity','spin')]
        proof = N.S.certificate(p,p.flight._window(*raw,-1,False,.98,min_y=-1.86))
        if note and 'departure' in note:
            np.testing.assert_allclose(raw,note['departure'],atol=1.e-7,rtol=0)
    return dict(launch=pt['card']['id'],matched=j,steps=i+1,note=note,
        actual=proof,events=a.events[j:],extended=max(0,i+1-len(pt['actions'])))


def run():
    C = N.R.H.G.S.C
    ready = _read(C.NEAR.source.PLAN)['ready']
    files = [Path(__file__),Path(G.__file__),Path(N.__file__),Path(partner.__file__),
        Path(N.S.__file__),Path(N.W.__file__),G.ROOT/'summary.json']
    rows = []
    with (C.speed.fast_court(),N.W.W.court(ready) as (a,_),N.R.H.T.course(a),
          C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for mode,i in [('online',2),('initial',7),('direct',6)]:
            f = F.ROOT/mode/f'fixed-{i:02}.json.gz'
            files.append(f)
            for pt in _read(f)['points']:
                if pt['reason']!='opponent_miss':
                    continue
                with N.spin.enabled(a):
                    baseline = N.W.replay(a,pt,pt['opening_count'])
                with enabled(a):
                    r = verify(a,pt)
                rows.append(dict(source=str(f),baseline=baseline,**r))
                print(mode,r['launch'],bool(r['note']),bool(r['actual']),flush=True)
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins=F.W.T.G.B.A.pins(files),rows=rows))


if __name__=='__main__':
    run()
