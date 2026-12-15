"""CL273. Restore an earlier live state for each low arrival. No extra time."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import low_notice as cue,far_preparation as earlier
from .low_notice import ROOT,OFFSETS,prior,cap,digest,_write,_read
from .prep_time import teacher,job,drive,stand,access,advance


def simulation_inputs(panel,t,long,files,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    plan = w.G.S.C.NEAR.source.PLAN
    files.add(plan)
    files.update(Path(v.__file__) for v in (w,far,long.D,cap.opening,cap.opening.live.base.stand,earlier))
    notice = _read(ROOT/'notice.json')
    assert not notice['premature'] and all(digest(k)==v for k,v in notice['pins'].items())
    options = {}
    for (launch,slot),_,_,target,ref in prior.cases(panel,files):
        options.setdefault(launch,[]).append((slot,target,ref))
    dest = ROOT/f'early-{panel}.npz'
    pending = []
    cached = {}
    if dest.exists() and dest.with_suffix('.json').exists():
        meta = _read(dest.with_suffix('.json'))
        assert all(digest(k)==v for k,v in meta['pins'].items())
        with np.load(dest) as values:
            for i,key in enumerate(values['launch']):
                cached[int(key)] = {k:values[k][i] for k in values.files if k!='launch'}
    os.sched_setaffinity(0,{core})
    with (cap.opening.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(_read(plan)['ready']) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        for (r,p),rec in zip(cue.arrivals(files),notice['rows'],strict=True):
            assert r['launch']==rec['launch'] and r['first']==rec['first'] and r['low']==rec['low']
            if r['panel']!=panel or not r['low']:
                continue
            if cached:
                pending.append((r,p,cached[r['launch']],options[r['launch']]))
                continue
            cut,latch = earlier.prefix(a,m,p,r['first'],w,long)
            s = dict(state=cut.state,received=cut.received,latch=latch,q=cut.args[1],prev=cut.args[2],ref=cut.args[3])
            pending.append((r,p,s,options[r['launch']]))
    assert len(pending)==len(options)
    if not cached:
        np.savez_compressed(dest,launch=[r['launch'] for r,_,_,_ in pending],
                     **{k:np.stack([s[k] for _,_,s,_ in pending]) for k in pending[0][2]})
        _write(dest.with_suffix('.json'),dict(pins={str(f.resolve().relative_to(Path.cwd())):digest(f)
                     for f in files|{dest} if f.resolve()!=Path(__file__).resolve()}))
    files.update((dest,dest.with_suffix('.json')))
    return pending


def tapes(opts,r,p,s,arm,limits):
    initial = r['first']
    normal = r['normal']
    lead = r['onset']-normal
    u = np.array(p['actions'][initial:normal])
    assert np.max(abs(u[:,5]))<1.e-12
    step,lo,hi = limits[:,:5]
    ids = [len(u)]+[k if k<len(r['packets']) else len(u) for k in OFFSETS]
    programs = []
    for k in ids:
        ref = s['ref'][:5].copy()
        for v in u[:k,:5]:
            ref = np.clip(ref+step*v,lo,hi)
        if k==len(u):
            np.testing.assert_allclose(ref,cap.index(p,r['leg'])[1]['ref'][:5],rtol=0.,atol=1.e-10)
        extra = len(u)-k
        targets = opts.copy()
        targets[:,0] += extra/60
        active = teacher.job.issue(targets,arm,lead+extra,ref,limits)
        prefix = np.broadcast_to(u[:k,:5],(len(opts),k,5))
        programs.append(np.concatenate((prefix,active),axis=1))
    out = np.stack(programs)
    assert abs(out).max()<=.8
    return out


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    files = {ROOT/'PROTOCOL.md',ROOT/'notice.json',Path(__file__),kine.MODEL,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(v.__file__) for v in (cue,cap,prior,job,teacher,teacher.job,stand,access,access.prior.window,
              drive.T,advance,advance.a,t,t.A,long,kine))
    core = sorted(os.sched_getaffinity(0))[panel]
    pending = simulation_inputs(panel,t,long,files,core)
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r,p,s,options in pending:
            slots,targets,ref = zip(*options,strict=True)
            lead = r['onset']-r['first']
            u = tapes(np.stack(targets),r,p,s,arm,body.limits)
            choices,inv = np.unique(u.reshape(-1,lead+32,5),axis=0,return_inverse=True)
            out = job.branch(t,long,a,sim,body,s,lead,choices)
            indices = inv.reshape(u.shape[:2])
            h = out['approach'][indices]
            y = out['award'][indices]
            assert not y[0].any()
            expected = np.stack(ref)
            expected[:,0] += r['lead']/60
            np.testing.assert_allclose(h[0],expected,atol=1.e-8,rtol=0.)
            assert np.isfinite(h).all()
            rows.append(dict(launch=r['launch'],slots=slots,unique=len(choices),
                      awards=y.tolist(),approach=h.tolist(),lead=r['lead'],packets=len(r['packets'])))
            print(panel,r['launch'],h[:,:,18].sum(1),y[:,:,0].sum(1),round(process_time()-start,2),flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
