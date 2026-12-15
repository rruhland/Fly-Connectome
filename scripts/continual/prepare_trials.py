"""CL290. Keep the response library in group A for practice and both tests."""
import sys
import os
from pathlib import Path
from time import process_time
import numpy as np
from . import prepare_capture as record,ready_trials as prior
from .prepare_capture import ROOT,source,digest,_read,_write
from .ready_trials import (cap,capture,old,cue,early,transplant,job,access,drive,stand,advance,teacher,
                           motor,learner)

setup = prior.prior


def examples(arm,files,inputs):
    ids = {r['launch'] for r,p in inputs if r['panel']==0}
    bank = [v for v in prior.library(arm,files,inputs) if v['source'] in ids]
    assert len(bank)==48 and sum('pose' in v for v in bank)==8
    assert not ids & {r['launch'] for r,p in inputs if r['panel']!=0}
    return bank


def extra(files):
    cuts = {}
    for slot in range(4):
        meta = ROOT/f'cuts-{slot}.json'
        files.update((meta,meta.with_suffix('.npz')))
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        with np.load(meta.with_suffix('.npz')) as z:
            d = dict(z)
        for i,k in enumerate(d['index']):
            cuts[tuple(k)] = {name:a[i] for name,a in d.items()}
    assert len(cuts)==58
    for g,(_,_,game) in enumerate(source.games(files)):
        for j,p in enumerate(game['points']):
            for k,w in enumerate(p['windows'][1:],1):
                before,s = [cuts[g,j,k,b] for b in (0,1)]
                tick,norm = record.schedule(p,k)
                assert before['tick']==tick and s['tick']==norm
                prev = p['windows'][k-1]
                packets = cue.samples(prev['anticipation'],p['credit'][k-1]['t'])
                yield dict(game=32+g,point=j,leg=k,launch=p['card']['id'],panel=2,packets=packets,
                           first=packets[0][0],normal=norm,onset=w['t'],legal=p['credit'][k]['legal']),p,before,s


def states(panel,files,inputs):
    if panel==2:
        yield from extra(files)
        return
    cuts,normal = early.cuts(files),old.cuts(files)
    for r,p in inputs:
        if r['panel']==panel:
            ix = r['game'],r['point'],r['leg']
            yield r,p,cuts[ix+(0,)],normal[ix]


def prepare(a,body,long,guard,phy,player,r,p,before,s,pick):
    start = int(before['tick'])
    wait = r['first']-start
    actions = np.asarray(p['actions'][start:r['normal']])
    low = 'pose' in pick
    goal = pick['pose'][0]-6*pick['pose'][1] if low else pick['goal']
    state,reason = setup.change(a,body,long,guard,phy,before,dict(s,ref=goal),actions,wait,True)
    if reason:
        return None,None,reason
    lead = r['onset']-r['normal']
    h = cap.index(p,r['leg'])[1]
    if low:
        onset = p['windows'][r['leg']]['ticks'][0]['x']
        u = learner.tape(pick['pose'],state['ref'],body.limits,lead,onset)
    else:
        u = player.choose(h['x'],state['q'],state['ref'])[0][:lead+32]
    return state,u,None


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (prior,setup,learner,learner.stroke,early,early.record,setup.prior,
           setup.prior.previous,record,source,source.src,cue,transplant,cap,capture,old,access,stand,drive.T,
           teacher,teacher.job,access.prior.window,advance,advance.a,job,t,t.A,long,phy,cad,kine,motor,
           motor.prior,motor.cam,motor.path))
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    player = motor.Motor(False)
    inputs = list(cue.arrivals(files))
    bank = examples(arm,files,inputs)
    data = list(states(panel,files,inputs))
    known = {}
    if panel!=2:
        f = prior.ROOT/f'panel-{panel}.json'
        files.add(f)
        info = _read(f)
        assert all(digest(k)==v for k,v in info['pins'].items())
        known = {tuple(v['index']):v for v in info['rows']}
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p,before,s in data:
            ix = r['game'],r['point'],r['leg']
            fold = [v for v in bank if v['source']!=r['launch']]
            if panel:
                assert len(fold)==len(bank)
            tick,packet = p['windows'][ix[-1]-1]['outgoing'][4]
            assert tick==before['tick']<r['first']<=r['normal']
            pick = learner.choose(fold,np.asarray(r['packets'][0][1]))
            lead = r['onset']-r['normal']
            h = cap.index(p,r['leg'])[1]
            np.testing.assert_allclose(s['q'],h['q'],rtol=0,atol=1.e-10)
            err = early.check(a,body,long,phy,before,s,np.asarray(p['actions'][tick:r['normal']]))
            def grade(state,u):
                assert u.shape==(lead+32,5) and abs(u).max()<=.8
                return prior.result(job.branch(t,long,a,sim,body,state,lead,u[None]),0)
            original = player.choose(h['x'],s['q'],s['ref'])[0][:lead+32]
            base = grade(s,original)
            assert base['award'][0]==r['legal']
            state,u,reason = prepare(a,body,long,guard,phy,player,r,p,before,s,pick)
            changed = dict(invalid=reason,award=[False]*3,hit=False) if reason else grade(state,u)
            verified = False
            if ix in known:
                v = known[ix]
                if 'pose' in pick and str(pick['source']) in v['options']:
                    assert changed==v['options'][str(pick['source'])]
                    verified = True
                elif v['selected'] and 'pose' in pick and pick['source']==v['source']:
                    assert changed==v['played']
                    verified = True
            rows.append(dict(index=ix,launch=r['launch'],packet=packet,source=pick['source'],demo=pick['leg'],
                    low='pose' in pick,wait=base,ready=changed,verified=verified,error=err))
            print(panel,len(rows),flush=True)
    a.close()
    scene.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
