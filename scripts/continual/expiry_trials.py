"""CL291. Replay joint preparation under different recovery rules."""
import sys
import os
from pathlib import Path
from time import process_time
import numpy as np
from . import prepare_trials as trial,expiry
from .prepare_trials import (setup,learner,cap,cue,motor,job,access,stand,drive,advance,digest,_read,_write)

ROOT = Path('artifacts/cl291_expiry')
ROLES = ('control','timed','median','resume')


def load(panel,files):
    path = trial.ROOT/f'panel-{panel}.json'
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return {tuple(v['index']):v for v in d['rows']}


def train(bank,inputs,files):
    practice = load(0,files)
    pairs = []
    for r,p in inputs:
        if r['panel']==0:
            row = practice[r['game'],r['point'],r['leg']]
            t = r['first']-p['windows'][r['leg']-1]['outgoing'][4][0]
            pairs.append((t,row['low'],row['wait']['award'][0],row['ready']['award'][0]))
    assert len(pairs)==55
    return expiry.fit(bank,pairs)


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (trial,setup,trial.prior,learner,learner.stroke,expiry,cue,cap,access,stand,
         drive.T,advance,advance.a,job,t,t.A,long,phy,cad,kine,motor,motor.prior,motor.cam,motor.path))
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    player = motor.Motor(False)
    inputs = list(cue.arrivals(files))
    bank = trial.examples(arm,files,inputs)
    deadline,center = train(bank,inputs,files)
    data = list(trial.states(panel,files,inputs))
    known = load(panel,files)
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p,before,s in data:
            ix = r['game'],r['point'],r['leg']
            ref = known[ix]
            first = np.asarray(r['packets'][0][1])
            pick = learner.choose(bank,first)
            ordinary = learner.choose(bank,first,True)
            assert (pick['source'],pick['leg'])==(ref['source'],ref['demo'])
            assert all(v['source']!=r['launch'] for v in bank)
            wait = r['first']-int(before['tick'])
            length = r['normal']-int(before['tick'])
            lead = r['onset']-r['normal']
            h = cap.index(p,r['leg'])[1]
            onset = p['windows'][r['leg']]['ticks'][0]['x']
            actions,seen = {},{}
            for role in ROLES:
                u,low = expiry.program(before['ref'],body.limits,setup.READY,center,deadline,wait,
                                       length,pick,ordinary,role)
                key = u.tobytes(),low
                if key not in seen:
                    state,reason = setup.change(a,body,long,guard,phy,before,s,u,len(u),False)
                    if reason:
                        result = dict(invalid=reason,award=[False]*3,hit=False)
                    else:
                        if low:
                            tail = learner.tape(pick['pose'],state['ref'],body.limits,lead,onset)
                        else:
                            tail = player.choose(h['x'],state['q'],state['ref'])[0][:lead+32]
                        assert tail.shape==(lead+32,5) and abs(tail).max()<=.8
                        result = trial.prior.result(job.branch(t,long,a,sim,body,state,lead,tail[None]),0)
                    seen[key] = result
                actions[role] = dict(seen[key],low=low)
            assert actions['control']==dict(ref['ready'],low=ref['low'])
            rows.append(dict(index=ix,launch=r['launch'],time=wait,expired=wait>deadline,branches=len(seen),
                             original=ref['wait'],actions=actions))
            print(panel,len(rows),flush=True)
    a.close()
    scene.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,deadline=deadline,center=center.tolist(),cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
