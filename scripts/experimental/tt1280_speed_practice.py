"""Reissue high-speed physical approaches once for matched feedback training."""
from contextlib import nullcontext
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1105_replay_physics as V, tt1020_referee_cache as cache, tt1035_teacher_feedback as E
from . import tt1255_early_transfer as F,tt1251_mixed_pressure as M,tt1210_rapid_onset as R
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1280_speed_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
S,T = R.S,R.T
PANELS = {1189:R.B,1251:M,1187:R.N,1255:F}


def eligible(x):
    return x is not None and x[4]<-4.25


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (V,cache,E,R,F,M,V.J,V.C)]
    files += [Path(__file__),V.C.L.F.CPP]
    groups = []
    for key,p in PANELS.items():
        src = p.ROOT/'prior.json'
        files += [p.PLAN,src]
        for i,h in enumerate(_read(src)['files']):
            f = p.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(_read(f)['points']):
                legs = [k for k,w in enumerate(pt['windows']) if k and eligible(w['ticks'][0]['x'])]
                if legs:
                    groups.append(dict(panel=key,i=i,f=str(f),j=j,legs=legs))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        groups=groups,method='All earned deliveries with ordinary onset camera vy below '
        '-4.25 m/s. Cut at +6. Reissue historical joint actions under same '
        'opponent. Require exact encoder and baseline award agreement using '
        'TT1105 training environment. Separate opaque snapshots from public '
        'measurements. Historical development only. No online or streak claims.'))


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in cfg['pins'].items())
    t = process_time()
    S.C.worker([int(slot)])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    cuts,rows = [],[]
    sim = cache._env(a).engine.predict
    for g in cfg['groups']:
        pt = _read(Path(g['f']))['points'][g['j']]
        with T.course(a),PANELS[g['panel']].S.enabled(a) if g['panel']!=1255 else F.N.S.enabled(a),S.C.NEAR.local.partner.enabled([]):
            with F.guard.enabled(a) if g['panel']==1255 else nullcontext():
                start = 0
                for k in g['legs']:
                    w = pt['windows'][k]
                    end = w['t']+6
                    cache._replay(a,pt,start,end,R.O.advance)
                    start = end
                    d,args = cache.H.original(m,pt,k)
                    assert np.array_equal(a.joints,args[1])
                    cuts.append(cache._Cut.capture(a,args))
                    latch = V.table_contact(pt['events'],end)
                    with V.referee(latch):
                        z = E.measure(sim,args,d[None])
                    paid = pt['credit'][k]['legal']
                    assert z['legal'][0]==paid
                    tick = w['ticks'][6]
                    rows.append(dict(**g,k=k,launch=pt['card']['id'],paid=paid,latch=latch,
                        x=tick['x'],q=tick['q'],prev=w['ticks'][5]['q'],ref=tick['ref'],
                        onset=w['ticks'][0]['x'],source=R.digest_json(w['ticks'][:7])))
        print(g['panel'],g['i'],len(rows),round(process_time()-t,1),flush=True)
    V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fixture=_hash(DATA),rows=rows,
          cpu=process_time()-t))


def load(m):
    d = _read(ROOT/'summary.json')
    assert d['protocol']==_hash(PLAN) and d['fixture']==_hash(DATA)
    with np.load(DATA) as f:
        for r,state,flag in zip(d['rows'],f['state'],f['received'],strict=True):
            args = (m.actor.gain,*[np.array(r[k]) for k in ('q','prev','ref')],m.limits[0])
            yield r,cache._Cut(state,flag,args)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
