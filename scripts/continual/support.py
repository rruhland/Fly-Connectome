"""CL065. Hold incoming motion and the public player fixed across placements."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np
from . import support_capture as cap, motion_capture as earlier, stand
from .live_score import _read,_write,digest

ROOT = cap.ROOT
DATA = ROOT/'comparison.npz'
ROLES = ('low','raised','clamp')
SHIFTS = np.array([[0.,0.,0.],[0.,0.,.06],-stand.DELTA])
PANELS = ((earlier.DATA,earlier.rd.BASE),(cap.DATA,cap.wng.ROOT/'original/direct'))


def fixtures(t):
    from scripts.experimental import tt37_opponent as live
    low,m,sim,stock = stand.setup(t)
    with patch.object(cap.live,'DELTA',stand.DELTA+SHIFTS[1]),cap.live.arena_context():
        raised = live.arena()
    models = [(low,sim),(raised,t.L.P.cache._env(raised).engine.predict),
              (stock,t.L.P.cache._env(stock).engine.predict)]
    for a,engine in models:
        fixed = a.model.body('tt20_table_end_clamp')
        parts = np.flatnonzero(a.model.geom_bodyid==fixed.id)
        assert len(parts)>0 and set(parts)<=set(engine.second)
    return m,models


def translate(low,other,c,delta):
    if other is low:
        c.restore(low)
        import mujoco
        mujoco.mj_forward(low.model,low.data)
        return c
    with patch.object(stand,'DELTA',delta):
        d = stand.relocate(other,c)
        stand.verify(other,low,c,d)
    return d


def trial(t,world,sim,cut,latch,u):
    out = t.D.score(world,sim,cut,latch,u[None])
    win = bool(out['legal'][0])
    stable = np.zeros(2,bool)
    if win:
        for k,dz in enumerate((-.001,.001)):
            alt = t.A.shifted(world,cut,dz)
            stable[k] = t.D.score(world,sim,alt,latch,u[None])['legal'][0]
    return dict(win=win,stress=stable,approach=out['approach'][0],departure=out['exit'][0],
                landing=out['landing'][0])


def records(m,long,files):
    for panel,(path,folder) in enumerate(PANELS):
        meta = path.with_suffix('.json')
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update([meta,path])
        with np.load(path) as f:
            d = dict(f)
        np.testing.assert_array_equal(m.limits,d['limits'])
        signatures = _read(folder/'fixed.json')['files']
        for n,(i,j,k) in enumerate(d['index']):
            src = folder/f'fixed-{i:02}.json.gz'
            assert digest(src)==signatures[i]
            files.add(src)
            p = _read(src)['points'][j]
            w = p['windows'][k]
            cut = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,0))
            yield (panel,n,i,j,k),p,w,cut,bool(d['latch'][n]),d['commands'][n]


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt1730_approach_history as opt
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    m,models = fixtures(t)
    guards = [ArmClearance(a.model) for a,sim in models]
    low = models[0][0]
    with np.load(player.BANK) as f:
        bank = dict(f)
    saved,violations = [],[]
    files = {cap.PLAN,Path(__file__),DATA,player.BANK}
    files.update(Path(o.__file__) for o in (t.D,t.A,long,opt,player,stand,cap.live))
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for key,p,w,c,latch,tape in records(m,long,files):
            k = key[-1]
            r = p['placements']['delivered'][k]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = player.gesture(tick,m.limits,bank,1)
            n = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[:n],tape[:n],atol=1.e-10,rtol=0)
            results = []
            for j,(a,sim) in enumerate(models):
                d = translate(low,a,c,SHIFTS[j])
                fails = guards[j].violations(a.data,update=False)
                if fails:
                    violations.append([list(map(int,key)),j,fails])
                    break
                with t.L.P.T.course(a):
                    result = trial(t,a,sim,d,latch,u)
                if not j:
                    assert result['win']==p['credit'][k]['legal']
                    assert bool(result['approach'][18])==bool(r.get('near_contact'))
                results.append(result)
            if len(results)<3:
                continue
            saved.append(dict(index=key,launch=p['card']['id'],onset=tick['x'],q=tick['q'],u=u,
                              bounce=r['near_bounce']['ball'],relative=r['near_bounce']['time']-w['t']/60,
                              forecast=opt.flight(tick['x']),**{z:np.stack([v[z] for v in results]) for z in results[0]}))
    print(len(saved),violations,flush=True)
    if saved:
        np.savez_compressed(DATA,**{k:np.stack([r[k] for r in saved]) for k in saved[0]})
        _write(ROOT/'checks.json',dict(violations=violations,shifts=SHIFTS.tolist(),cpu=process_time()-start,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    for a,sim in models:
        a.close()


if __name__=='__main__':
    run()
