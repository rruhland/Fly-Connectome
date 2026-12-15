"""CL261. Keep incoming state, demonstration and command prefix unchanged."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import range_control as ctrl,table_surface_trials as source
from .table_surface_trials import motor,old,cap,capture,trial,digest,_read,_write
from .position_trials import advance

ROOT = Path('artifacts/cl261_range_control')
MODES = ('regular','muted')


def branch(t,long,a,sim,body,s,lead,u):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    assert not s['latch'] and not s['received']
    with patch.object(advance,'LEAD',lead):
        out,pre = advance.extended(a,sim,c,False,u)
        y = np.zeros((len(u),3),bool)
        y[:,0] = out['legal']
        ids = np.flatnonzero(y[:,0])
        if len(ids):
            for k,dz in enumerate((-.001,.001),1):
                cut = t.A.shifted(a,c,dz)
                alt,_ = advance.extended(a,sim,cut,False,u[ids])
                y[ids,k] = alt['legal']
    return dict(award=y,approach=out['approach'],pre=pre,departure=out['exit'],landing=out['landing'])


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    src = source.ROOT/f'panel-{panel}.json'
    evidence = _read(src)
    assert all(digest(p)==h for p,h in evidence['pins'].items())
    cal = evidence['calibration']
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,src,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (ctrl,source,source.rebound,old,motor,motor.prior,motor.cam,
        motor.path,capture,cap,trial,trial.stand,t,t.A,long,advance,advance.a,bodymap))
    cases = old.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = trial.stand.setup(t)
    arm = bodymap.Arm()
    player = motor.Motor(False)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for idx,(group,path,g) in enumerate(capture.games(files)):
            if group!=panel:
                continue
            for j,p in enumerate(g['points']):
                for k,w in enumerate(p['windows'][1:],1):
                    s = cases[idx,j,k]
                    tick,h = cap.index(p,k)
                    lead = w['t']-tick
                    prior = evidence['rows'][len(rows)//2]
                    assert (prior['launch'],prior['leg'],prior['lead'])==(p['card']['id'],k,lead)
                    for mode in MODES:
                        b = MODES.index(mode)
                        base,src_id,f,_ = source.rebound.action(player,h,cal[mode]-cal['regular'])
                        rid,u = ctrl.tapes(player.params,f,h,arm,lead+32)
                        assert src_id==rid==prior[mode]['ids'][b] and abs(u).max()<=.8
                        np.testing.assert_array_equal(base[:lead+32],u[0])
                        with source.surface(a,sim,source.LEVELS[mode]):
                            out = branch(t,long,a,sim,body,s,lead,u)
                        exp = prior[mode]['award'][b]
                        assert bool(out['award'][0,0])==exp[0]
                        if exp[0]:
                            np.testing.assert_array_equal(out['award'][0],exp)
                        assert bool(out['approach'][0,18])==prior[mode]['hit'][b]
                        rows.append(dict(launch=prior['launch'],leg=k,mode=b,forecast=f,source=rid,
                            commands=np.pad(u,((0,0),(0,14-lead),(0,0))),**out))
            print(panel,idx,len(rows),round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    assert len(rows)==2*len(evidence['rows'])
    path = ROOT/f'trial-{panel}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(roles=ctrl.ROLES,modes=MODES,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
