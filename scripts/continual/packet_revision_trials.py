"""CL424. A causal write stream under the original historical camera trajectories."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import packet_revision as skill,early_curve_score as context,motion_tempo_trials as prior
from .motion_tempo_trials import job,evaluator,fit,digest,_read,_write

ROOT = Path('artifacts/cl424_packet_revision')


def stream(panel,files):
    src = prior.prior.held if panel else fit.cuts
    history = context.ROOT/'results.json.gz'
    files.add(history)
    d = _read(history)
    assert all(digest(k)==v for k,v in d['pins'].items())
    original = {(r['id'],r['leg']):r for r in d['rows'][panel]}
    rows = []
    for slot in range(4 if panel else 2):
        for _,p,t,j,r,h in src.cases(slot,files):
            uid = p['card']['id']
            rec = original.pop((uid,j))
            assert rec['tick']>skill.K
            delta,w = skill.change(h['x'],p['obs'][t+skill.K][1])
            rows.append(dict(id=uid,leg=j,i=rec['i'],n=rec['n'],f=rec['first'],later=rec['later'],
                             delta=delta.tolist(),weight=w))
    assert not original
    return sorted(rows,key=lambda v:(v['i'],v['leg']))


def load(slot,files):
    samples,train = prior.load(slot,files)
    panel = slot//2
    a,b = stream(panel,files),stream(1-panel,files)
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    fixed = skill.writes(b)
    log = {(r['id'],r['leg']):r for r in skill.schedule(a,fixed)}
    return samples,train,log,fixed


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    path = prior.ROOT/f'case-{slot}.json.gz'
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),path,Path(prior.__file__),Path(context.__file__)}
    files.update(Path(k) for k in d['pins'])
    files.update(Path(m.__file__) for m in (skill,skill.motor,skill.interface,skill.cam,skill.flight))
    samples,train,log,fixed = load(slot,files)
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for (i,j,uid,s,h,sign),o in zip(samples,d['rows'],strict=True):
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                q,u = prior.prior.read(m.observer,train,h,sign)
                r = log[uid,j]
                assert r['f']==q[:6].tolist() and (o['id'],o['leg'])==(uid,j)
                begin = perf_counter_ns()
                actions = skill.commands(train,q,u,r,h['ref'],m.limits)
                ns = perf_counter_ns()-begin
                np.testing.assert_array_equal(actions[0],o['commands'][0])
                assert np.all(actions[:,:4]==actions[0,:4]) and abs(actions).max()<=.8
                result = evaluator.observe(t,long,a,sim,hand,s,actions,face)
                assert result['outcomes'][0]==o['outcomes'][0]
                rows.append(dict(r,ns=ns,commands=actions.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,fixed=fixed,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
