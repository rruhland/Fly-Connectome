"""Was a new physical defense necessary for TT1823's short net return?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1823_low_games as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1826_short_net_check')
D = F.partner.D


def run():
    source = F.ROOT/'prior-06.json.gz'
    assert _hash(source)==_read(F.ROOT/'prior.json')['files'][6]
    pt, = _read(source)['points']
    req, = [r for r in pt['placements']['requested'] if 'net_fallback' in r]
    assert req['leg']==1 and pt['card']['id']==12946
    C,W = F.H.G.S.C,D.W
    ready = _read(C.NEAR.source.PLAN)['ready']
    with (C.speed.fast_court(),W.W.court(ready) as (a,_),F.H.T.course(a),
          C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        with F.partner.enabled(a):
            W.replay(a,pt,pt['opening_count'])
            sep = [e for e in a.events if e.get('collider')=='rival_racket'][1]
            raw = [np.array(sep[k]) for k in ('ball','velocity','spin')]
            proof = D.S.certificate(a.partner,a.partner.flight._window(*raw,-1,False,.98,min_y=-1.86))
        with D.spin.enabled(a):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            for i,u in enumerate(pt['actions']):
                _,_,end,cap,_ = a.exchange(np.array(u),W.W.motor.MP.FAR_COMMAND)
                assert not cap
                if end or sum(e['kind']=='legal_return' and e['side']==-1 for e in a.events)==2:
                    break
            events = list(a.events)
    j = next(i for i,e in enumerate(pt['events']) if e['kind']=='legal_return' and e['side']==1)
    assert W.digest_json(events[:j+1])==W.digest_json(pt['events'][:j+1])
    s = dict(script=_hash(Path(__file__)),source=_hash(source),launch=pt['card']['id'],
             prefix=j+1,old=events[j+1:],new=pt['events'][j+1:],actual=proof,steps=i+1)
    print(s['launch'],events[-1],proof)
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    run()
