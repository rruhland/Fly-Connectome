"""CL139. Check one public signed correction on native cuts from real games."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import wide_capture as cap, switched_access as replay, roll_scale
from .wide_capture import ROOT,PLAN,_read,_write,digest

DATA = ROOT/'trial.npz'
ROLES = ('stock','toward','away')


def correction(x):
    return int(np.sign(x)) if abs(x)>.25 else 0


def records(files,m,long):
    for slot in range(4):
        path = ROOT/f'cuts-{slot}.npz'
        meta = path.with_suffix('.json')
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update([path,meta])
        with np.load(path) as src:
            d = dict(src)
        np.testing.assert_array_equal(d['limits'],m.limits)
        for n,(panel,a,i,j,k) in enumerate(d['index']):
            assert a==slot
            game = _read(cap.source(panel,slot,i))
            p = game['points'][j]
            w = p['windows'][k]
            cut = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,0))
            first = not k and not any(q['offers'] for q in game['points'][:j])
            yield d['index'][n],p,w,cut,bool(d['latch'][n]),first


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    stand = roll_scale.b.stand
    a,m,sim,stock = stand.setup(t)
    for model in (a.model,sim.model):
        cap.opening.geometry(model,'stock')
    files = {PLAN,Path(__file__),F.BANK}
    files.update(Path(o.__file__) for o in (cap,roll_scale,stand,replay,long,view,t.A,opt,F,F.Q.K,F.W.M,F.Q.T,F.Q.L))
    with np.load(F.BANK) as f:
        bank = dict(f)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for key,p,w,c,latch,first in records(files,m,long):
            k = key[-1]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            forecast = opt.flight(tick['x'])
            shift = correction(forecast[0])
            u = roll_scale.motions(F,bank,tick,m.limits)[[3,3-shift,3+shift]]
            n = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[0,:n],np.array(p['actions'][w['t']:w['t']+n])[:,:5],atol=1.e-10,rtol=0.)
            options = u if shift else u[:1]
            take = [0,1,2] if shift else [0,0,0]
            outcome = []
            for dz in (0.,-.001,.001):
                cut = t.A.shifted(a,c,dz) if dz else c
                out,pre = replay.extended(a,sim,cut,latch,options)
                if not dz:
                    full = dict(approach=out['approach'][take],landing=out['landing'][take],
                                exit=out['exit'][take],pre=pre[take])
                outcome.append(out['legal'][take].astype(bool))
            delivery = p['placements']['delivered'][k]
            assert bool(outcome[0][0])==p['credit'][k]['legal'],(key,p['card']['id'])
            assert bool(full['approach'][0,18])==bool(delivery.get('near_contact')),(key,p['card']['id'])
            rows.append(dict(index=key,launch=p['card']['id'],onset=tick['x'],forecast=forecast,first=first,
                             u=u,shift=shift,outcome=outcome,**full))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(DATA.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(len(rows),process_time()-start)
    a.close()
    stock.close()


if __name__=='__main__':
    run()
