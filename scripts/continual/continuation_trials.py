"""CL418. Practice and score matched native continuations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import continuation_capture as capture,continuation as controller,local_effects as job
from .continuation_capture import ROOT,digest,_write,_read


def inputs(slot,files):
    path = ROOT/f'cuts-{slot}.json.gz'
    data = _read(path)
    files.add(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    with np.load(ROOT/f'cuts-{slot}.npz') as z:
        states = [dict(received=False,latch=False,**{k:d for k,d in zip(z.files,row,strict=True)})
                  for row in zip(*[z[k] for k in z.files],strict=True)]
    assert len(states)==9
    prior = capture.paths.load(files,capture.study.ROOT/f'case-{slot}.json.gz')['rows']
    for i,row in enumerate(data['rows']):
        assert all(row['same']) and not any(row['blocked'])
        shared = prior[i]['trials']['shared']
        assert list(capture.key(prior[i]))==row['key']
        row['earlier'] = next(v['q'] for v in shared['track'] if v['t']==row['at']-2)
        yield row,states[3*i:3*i+3]


def baseline_check(q,row):
    # The native evaluator ends an unstruck ball past the table early.
    # Require the first endpoint and verify the next whenever still active.
    np.testing.assert_allclose(q[0],row['earlier'],atol=1.e-8,rtol=0.)
    if q[1][0] is None:
        assert q[1]==[None]*5 and not row['hit']
    else:
        np.testing.assert_allclose(q[1],row['check'],atol=1.e-8,rtol=0.)


def practice(row,states,schedule,execute):
    rounds = []
    center = np.zeros(10)
    target = np.asarray(row['target'])
    for stage in schedule:
        def play(weights):
            return execute(row,states[stage],weights)
        weights = controller.proposals(center)
        y,hit,q,n = play(weights)
        center = controller.update(center,q,target)
        action = center[None]
        y1,hit1,q1,n1 = play(action)
        q = np.concatenate((q,q1))
        y = np.vstack((y,y1))
        hit = np.r_[hit,hit1]
        cost = controller.errors(q,target)
        assert not y[cost==99.].any()
        rounds.append(dict(stage=stage,weights=np.vstack([weights,action]).tolist(),q=np.where(np.isfinite(q),q,None).tolist(),error=cost.tolist(),
             legal=y[:,0].tolist(),award=y.tolist(),hit=hit.tolist(),branches=n+n1))
    return dict(rounds=rounds,chosen=controller.select(rounds))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    native,access = job.native,job.access
    files = {ROOT/'PROTOCOL.md',Path(__file__),job.motor.BANK,body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (capture,controller,job,job.motor,native,native.source,native.old,
        native.advance,native.advance.a,access,access.stand,t,t.A,long,body))
    cases = list(inputs(slot,files))
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    def execute(row,s,weights):
        access.relocate(a,s,hand,long,np.zeros(3))
        assert not guard.violations(a.data,update=False)
        u = controller.motions(weights,s['ref'],hand.limits,row)
        commands,ix = np.unique(u,axis=0,return_inverse=True)
        ix = ix.ravel()
        k = row['at']-row['first']
        history = []
        orig = sim.trajectories
        def tap(*args,**kwargs):
            result = orig(*args,**kwargs)
            if not history:
                history.append(kwargs['traces'][:,k-2:k,6:11].copy())
            return result
        with patch.object(sim,'trajectories',tap),native.source.surface(a,sim,job.LEVELS['regular']):
            out = native.branch(t,long,a,sim,hand,s,14,commands)
        q = history[0][ix]
        assert not np.isinf(q).any()
        return out['award'][ix],out['approach'][ix,18]==1,q,len(commands)+2*int(out['award'][:,0].sum())
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for row,states in cases:
                baseline = controller.motions(np.zeros((1,10)),states[2]['ref'],hand.limits,row)[0]
                common = np.asarray(row['control'])[:len(baseline),:5]
                np.testing.assert_allclose(baseline[:len(common)],common,atol=1.e-10,rtol=0.)
                methods = {k:practice(row,states,s,execute) for k,s in controller.SCHEDULES.items()}
                original = methods['direct']['rounds'][0]
                baseline_check(original['q'][0],row)
                assert original['hit'][0]==row['hit'] and not original['legal'][0]
                rows.append(dict(key=row['key'],prior=row['prior'],methods=methods))
                print(slot,row['key'],row['prior'],[[sum(r['legal']) for r in m['rounds']]
                       for m in methods.values()],flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
