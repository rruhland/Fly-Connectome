"""CL289. Native interventions at the first inward public packet."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import common_ready as prior,ready_recall as learner
from .common_ready import (cap,capture,old,cue,early,transplant,job,access,drive,stand,advance,teacher,
                           motor,digest,_read,_write)

ROOT = Path('artifacts/cl289_ready_recall')


def library(arm,files,inputs):
    options = {}
    for panel in range(2):
        path = prior.ROOT/f'panel-{panel}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        targets = {}
        for (launch,_),_,_,r,_ in prior.prior.cases(panel,files):
            targets.setdefault(launch,[]).append(r)
        for v in d['rows']:
            if v['low']:
                awards = v['trials']['ready']['awards']
                j = np.flatnonzero(np.all(awards,axis=1))[0]
                row = targets[v['launch']][j]
                options[v['launch']] = row[7:12],drive.T.drive(arm,row),row[2]
    lib = []
    for r,p in inputs:
        sample = dict(source=r['launch'],leg=r['leg'],packet=np.array(r['packets'][0][1]))
        if r['low']:
            lib.append(dict(sample,pose=options[r['launch']]))
        elif r['legal']:
            lib.append(dict(sample,goal=np.array(cap.index(p,r['leg'])[1]['ref'])))
    assert len(options)==11 and len(lib)==68
    return lib


def result(v,j):
    return dict(award=v['award'][j].tolist(),hit=bool(v['approach'][j,18]==1))


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (prior,learner,learner.stroke,early,early.record,prior.prior,prior.prior.previous,
           cue,transplant,cap,capture,old,access,stand,drive.T,teacher,teacher.job,access.prior.window,advance,
           advance.a,job,t,t.A,long,phy,cad,kine,motor,motor.prior,motor.cam,motor.path))
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    player = motor.Motor(False)
    cuts,normal = early.cuts(files),old.cuts(files)
    inputs = list(cue.arrivals(files))
    bank = library(arm,files,inputs)
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    path = cue.ROOT/f'early-{panel}.npz'
    files.update((path,path.with_suffix('.json')))
    assert all(digest(k)==v for k,v in _read(path.with_suffix('.json'))['pins'].items())
    with np.load(path) as z:
        earlier = {int(v):{k:z[k][i] for k in z.files if k!='launch'} for i,v in enumerate(z['launch'])}
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p in inputs:
            if r['panel']!=panel:
                continue
            ix = r['game'],r['point'],r['leg']
            before = cuts[ix+(0,)]
            s = normal[ix]
            tick = int(before['tick'])
            wait = r['first']-tick
            acts = np.array(p['actions'][tick:r['normal']])
            h = cap.index(p,r['leg'])[1]
            lead = r['onset']-r['normal']
            first = np.array(r['packets'][0][1])
            onset = p['windows'][r['leg']]['ticks'][0]['x']
            library_fold = [v for v in bank if v['source']!=r['launch']]
            pick = learner.choose(library_fold,first)
            fallback = learner.choose(library_fold,first,True)
            def prepare(end,u):
                return prior.change(a,body,long,guard,phy,before,end,u,wait,True)
            def ordinary(target):
                state,reason = prepare(dict(s,ref=target),acts)
                if reason:
                    return dict(invalid=reason,award=[False]*3,hit=False)
                u = player.choose(h['x'],state['q'],state['ref'])[0][None,:lead+32]
                return result(job.branch(t,long,a,sim,body,state,lead,u),0)
            base = ordinary(fallback['goal'])
            low = 'pose' in pick
            options = {}
            if r['low']:
                state,reason = prepare(earlier[r['launch']],acts[:wait])
                assert reason is None
                n = r['onset']-r['first']
                demos = [v for v in library_fold if 'pose' in v]
                u = np.stack([learner.tape(v['pose'],state['ref'],body.limits,n,onset) for v in demos])
                assert len(u)==10 and abs(u).max()<=.8
                v = job.branch(t,long,a,sim,body,state,n,u)
                options = {entry['source']:result(v,j) for j,entry in enumerate(demos)}
                played = options[pick['source']] if low else base
            elif low:
                pose = pick['pose']
                state,reason = prepare(dict(s,ref=pose[0]-6*pose[1]),acts)
                if reason:
                    played = dict(invalid=reason,award=[False]*3,hit=False)
                else:
                    u = learner.tape(pose,state['ref'],body.limits,lead,onset)[None]
                    played = result(job.branch(t,long,a,sim,body,state,lead,u),0)
            else:
                assert pick is fallback
                played = base
            rows.append(dict(index=ix,launch=r['launch'],low=r['low'],original=r['legal'],base=base,played=played,
                             selected=low,source=pick['source'],fallback=fallback['source'],options=options))
            print(panel,len(rows),r['launch'],r['low'],low,r['legal'],played['award'][0],flush=True)
    a.close()
    scene.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
