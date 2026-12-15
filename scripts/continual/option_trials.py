"""CL292. Compare the same learned stroke from two real joint configurations."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import expiry_trials as prior,stroke_options as learner
from .expiry_trials import (trial,setup,cap,cue,motor,job,access,stand,drive,advance,digest,_read,_write)

ROOT = Path('artifacts/cl292_stroke_options')


def paired(a,body,long,guard,phy,r,p,before,s,center):
    start = int(before['tick'])
    wait = r['first']-start
    actions = np.asarray(p['actions'][start:r['normal']])
    state,reason = setup.change(a,body,long,guard,phy,before,dict(s,ref=center),actions,wait,True)
    assert reason is None
    return [s,state]


def native(t,long,a,body,sim,r,p,player,states):
    lead = r['onset']-r['normal']
    packet = np.asarray(cap.index(p,r['leg'])[1]['x'])
    base = [player.choose(packet,v['q'],v['ref']) for v in states]
    f = base[0][2]
    np.testing.assert_array_equal(f,base[1][2])
    bank = player.params
    initial = [np.r_[v['q'][:5],v['ref'][:5]] for v in states]
    choices = [learner.ranked(bank,f,x) for x in initial]
    ids = list(dict.fromkeys(j for row in choices for j in row))
    rows = []
    for i,s in enumerate(states):
        assert choices[i][0]==base[i][1]
        u = np.stack([learner.motion(bank,j,f,initial[i],lead+32) for j in ids])
        np.testing.assert_array_equal(base[i][0][:lead+32],u[ids.index(choices[i][0])])
        assert abs(u).max()<=.8
        result = job.branch(t,long,a,sim,body,s,lead,u)
        rows.append(dict(q=initial[i].tolist(),rank=[ids.index(j) for j in choices[i]],
                         award=result['award'].tolist(),hit=(result['approach'][:,18]==1).tolist()))
    return dict(index=[r['game'],r['point'],r['leg']],launch=r['launch'],forecast=f.tolist(),
                states=rows,ids=ids,lead=lead,branches=sum(len(ids)+2*sum(y[0] for y in v['award']) for v in rows))


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (prior,trial,setup,trial.prior,learner,learner.path,cue,cap,access,stand,
         drive.T,advance,advance.a,job,t,t.A,long,phy,cad,kine,motor,motor.prior,motor.cam,motor.path))
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    player = motor.Motor(False)
    inputs = list(cue.arrivals(files))
    bank = trial.examples(arm,files,inputs)
    _,center = prior.train(bank,inputs,files)
    data = list(trial.states(panel,files,inputs))
    known = prior.load(panel,files)
    checks = {}
    if panel:
        path = prior.ROOT/f'panel-{panel}.json'
        files.add(path)
        info = _read(path)
        assert all(digest(k)==v for k,v in info['pins'].items())
        checks = {tuple(r['index']):r['actions']['median'] for r in info['rows'] if not r['actions']['median']['low']}
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p,before,s in data:
            states = paired(a,body,long,guard,phy,r,p,before,s,center)
            row = native(t,long,a,body,sim,r,p,player,states)
            ix = tuple(row['index'])
            for i,d in enumerate(row['states']):
                if i and ix not in checks:
                    continue
                ref = checks[ix] if i else known[ix]['wait']
                j = d['rank'][0]
                assert d['award'][j]==ref['award'] and d['hit'][j]==ref['hit']
            rows.append(row)
            print(panel,len(rows),flush=True)
    a.close()
    scene.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,verified=len(checks),center=center.tolist(),cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
