"""CL278. Cross two table settings and three mounts on the same public cues."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import joint_changes as agent,surface_controls as prior,tool_contrast_score as source
from .surface_controls import native,live,motor,policy,LEVELS,digest,_read,_write
from .tool_contrast import SHIFTS,half_table,access,blade_rotation,setup

ROOT = Path('artifacts/cl278_joint_changes')
ANGLE = .13


def inputs(files):
    cases = native.old.cuts(files)
    histories = []
    for panel in range(2):
        path = live.ROOT/f'live-{panel}.json'
        files.add(path)
        info = _read(path)
        assert all(digest(k)==v for k,v in info['pins'].items())
        histories.append(iter(info['rows']))
    for idx,(group,path,g) in enumerate(live.capture.games(files)):
        for j,p in enumerate(g['points']):
            if len(p['windows'])<2:
                continue
            tick,h = live.cap.index(p,1)
            w = p['windows'][1]
            r = next(histories[group])
            assert r['launch']==p['card']['id'] and tick==r['cue'] and h['x']==r['h']['x']
            s = cases[idx,j,1]
            np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],atol=1.e-10,rtol=0.)
            regular = [v['x'] for v in w['pre'][-(w['t']-tick):]+w['ticks']]
            assert regular[0]==r['track'][0]==h['x']
            yield group,s,r,p['credit'][1]['legal'],dict(regular=regular,muted=r['track'])
            break
    assert all(next(it,None) is None for it in histories)


def run(slot,root=ROOT,loader=inputs,counts=(15,13),extra=()):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as bodymap
    start = process_time()
    files = {*extra,root/'PROTOCOL.md',Path(__file__),motor.BANK,bodymap.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (agent,agent.tool,prior,source,source.job,half_table,access,blade_rotation,
                   live,policy,policy.control,policy.prior,native,native.old,native.source,motor,motor.prior,motor.cam,
                   motor.path,live.capture,live.cap,native.trial,native.trial.stand,t,t.A,long,native.advance,native.advance.a,bodymap))
    _,train,_ = source.load(files)
    data = list(loader(files))
    assert len({r['launch'] for _,_,r,_,_ in data})==len(data)==sum(counts)
    assert not set(train['launch'])&{r['launch'] for _,_,r,_,_ in data}
    practice = agent.tool.Practice(train['forecast'],train['award'])
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,settings = setup(t,core,SHIFTS[slot]*ANGLE/source.job.STEP,files)
    arm,base = bodymap.Arm(),motor.Motor(False)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for mode in ('regular','muted'):
            for panel in range(len(counts)):
                players = {k:agent.Player(base,arm,practice,k) for k in agent.ROLES}
                for group,s,r,original,tracks in data:
                    if group!=panel:
                        continue
                    access.relocate(a,s,body,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    params = [p.choose(r['h'],SHIFTS.index(-SHIFTS[slot]) if k=='informed' else None)
                              for k,p in players.items()]
                    u,details = zip(*params,strict=True)
                    unique,inv = np.unique(np.stack(u),axis=0,return_inverse=True)
                    inv = inv.ravel()
                    assert abs(unique).max()<=.8
                    with native.source.surface(a,sim,LEVELS[mode]):
                        out = native.branch(t,long,a,sim,body,s,14,unique)
                    y = out['award'][inv]
                    side = half_table.outcome(y[:,0],out['landing'][inv])
                    approach = out['approach'][inv]
                    hit = approach[:,18]==1
                    if mode=='muted':
                        i = agent.ROLES.index('surface')
                        np.testing.assert_array_equal(u[i],r['tape'])
                        if slot==0:
                            assert y[i,0]==r['won'] and hit[i]==r['hit']
                    elif slot==0:
                        assert y[agent.ROLES.index('reset'),0]==original
                    label = motor.cam.measurement(tracks[mode])
                    margins = np.full(len(y),np.inf)
                    if label is not None:
                        margins[hit] = 60*approach[hit,0]-label[0]
                        assert np.all(margins>0),(r['launch'],margins)
                    for p,award in zip(players.values(),side,strict=True):
                        p.write(label[1] if label else None,int(award))
                    rows.append(dict(panel=panel,mode=mode,launch=r['launch'],measured=label is not None,
                          margin=float(margins.min()) if np.isfinite(margins.min()) else None,
                          branches=len(unique)+2*int(out['award'][:,0].sum()),details=details,choice=inv.tolist(),
                          award=side.tolist(),hit=hit.tolist(),stable=y.all(1).tolist()))
                print(slot,mode,panel,len(rows),round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    _write(root/f'slot-{slot}.json',dict(rows=rows,cpu=process_time()-start,settings=settings,roles=agent.ROLES,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
