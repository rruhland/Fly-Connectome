"""CL275. Transfer a fixed low stroke across panels and measure displaced wins."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import shared_inputs as src,recall_motor as stock
from .shared_inputs import ROOT,prior,motor,cue,cap,capture,old,digest,_read,_write
from .pre_reply import job,access,drive,stand,advance,transplant

ROLES = ('stock','late','early','conservative')


def export(arm,files):
    bank = {}
    for panel,(launch,slot) in enumerate([(15328,8),(12658,9)]):
        path = prior.ROOT/f'panel-{panel}.json'
        origin = prior.prior.ROOT/f'panel-{panel}.json'
        files.update((path,origin))
        for f in (path,origin):
            assert all(digest(k)==v for k,v in _read(f)['pins'].items())
        def row(f):
            return next(v for v in _read(f)['rows'] if (v['launch'],v['slot'])==(launch,slot))
        assert all(row(path)['trials'][3]['award'])
        r = np.array(row(origin)['target'])
        bank[launch] = (r[7:12],drive.T.drive(arm,r),r[2])
    return bank


def movement(player,s,h,exemplar,first,lead,onset):
    if not motor.accept(first):
        tape,j,_ = player.choose(h,s['q'],s['ref'])
        return tape[:lead+32],dict(stock=j)
    limits = player.limits
    pre = motor.prepare(exemplar,s['ref'],limits,lead)
    ref = s['ref'][:5].copy()
    for u in pre:
        ref = np.clip(ref+u*limits[0,:5],*limits[1:,:5])
    swing,clock = motor.motion(exemplar,onset,ref,limits)
    return np.concatenate((pre,swing)),dict(clock=clock)


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',stock.BANK,kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (src,motor,motor.cam,motor.path,stock,stock.prior,prior,prior.prior,
                cue,transplant,cap,capture,old,access,stand,drive.T,advance,advance.a,job,t,t.A,long,phy,cad,kine))
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    bank = export(arm,files)
    inputs = list(src.cases(files,long))
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    player = stock.Motor(False)
    np.testing.assert_allclose(body.limits[:,:5],player.limits[:,:5])
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p,before,s in inputs:
            k = r['index'][2]
            w = p['windows'][k]
            t0 = r['normal']
            lead = w['t']-t0
            n = lead+32
            h = cap.index(p,k)[1]
            original,j,_ = player.choose(r['packet'],h['q'],h['ref'])
            active = min(n,lead+len(w['ticks']))
            np.testing.assert_array_equal(original[:active],np.asarray(p['actions'][t0:t0+active])[:,:5])
            donor = 12658 if r['panel']==0 else 15328
            assert donor!=r['launch']
            ticks = t0-r['receipt']
            prior.check(a,body,long,phy,before,s,np.asarray(p['actions'][r['receipt']:t0]))
            changed,reason = prior.prep(a,body,long,guard,phy,before,s,ticks,motor.windup(before['ref'],body.limits))
            trials = {}
            for role in ROLES:
                if role=='conservative':
                    trials[role] = trials['early' if r['outgoing'][3]<0 else 'stock']
                    continue
                case = changed if role=='early' else s
                if case is None:
                    trials[role] = dict(invalid=reason,award=[False]*3)
                    continue
                if role=='stock':
                    u,meta = original[:n],dict(stock=j)
                else:
                    u,meta = movement(player,case,r['packet'],bank[donor],r['first'],lead,w['ticks'][0]['x'])
                assert u.shape==(n,5) and abs(u).max()<=.800000001
                result = job.branch(t,long,a,sim,body,case,lead,u[None])
                h = result['approach'][0]
                trials[role] = dict(meta,award=result['award'][0].tolist(),hit=bool(h[18]) if np.isfinite(h[18]) else False,
                                    approach=h.tolist() if np.isfinite(h).all() else None)
            assert trials['stock']['award'][0]==p['credit'][k]['legal']
            rows.append(dict(r,donor=donor,trials=trials))
            print(r['launch'],[v['award'] for v in trials.values()],flush=True)
    a.close()
    scene.close()
    _write(ROOT/'trials.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
