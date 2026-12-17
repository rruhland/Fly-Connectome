"""CL417. Synthetic play is confined to evaluation and the explicitly supplied arm."""
import os
import sys
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import pulse_trials as old,joint_play as policy
from .pulse_trials import table,job,evaluator,skill,fit,prior,digest,_read,_write

ROOT = Path('artifacts/cl417_joint_play')
PROFILES = np.array([[14,2,11,1,7],[1,12,2,14,6]])*skill.PERIOD


def deliver(ref,stride,u,radius):
    issued = delivered = ref
    result = []
    for row in u:
        issued = issued+stride*row
        prev = delivered
        delivered = np.maximum(issued-radius,np.minimum(issued+radius,prev))
        result.append((delivered-prev)/stride)
    y = np.stack(result)
    assert np.abs(y).max()<=.8+1e-12
    return np.clip(y,-.8,.8)


def ordinary(player,h,sign):
    return skill.motion(2.,np.array(h['ref']),player.bank.limits,*old.goals(player,h,sign))


def lesson(player,h,sign,radius):
    u = ordinary(player,h,sign)
    hold = u.copy()
    hold[9:] = 0.
    issued = np.stack([hold,u,hold])
    delivered = [deliver(np.array(h['ref']),player.bank.limits[0,:5],v,r)
                 for v,r in zip(issued,[radius,radius,np.zeros(5)])]
    return issued,np.stack(delivered)


def learn(player,h,issued,encoders):
    return [policy.evidence(np.asarray(q)[-1],np.array(h['ref']),u[:18],player.bank.limits)
            for q,u in zip(encoders,issued,strict=True)]


def actions(player,h,sign,radius,estimates):
    nominal = ordinary(player,h,sign)
    limits,ref = player.bank.limits,np.array(h['ref'])
    options = policy.options(*estimates,radius)
    sent = np.stack([policy.pursue(ref,limits,nominal,w) for w in options])
    np.testing.assert_allclose(sent[0],nominal,rtol=0.,atol=1e-12)
    received = np.stack([deliver(ref,limits[0,:5],u,radius if i<6 else np.zeros(5)) for i,u in enumerate(sent)])
    return sent,received


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    src = old.ROOT/f'case-{slot}.json.gz'
    d = _read(src)
    assert all(digest(k)==v for k,v in d['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,Path(policy.__file__),*map(Path,d['pins'])}
    (uid,s,h,sign),samples = old.inputs(slot,files)
    player = table.Player(body.Arm(),'cold',table.skill.Policy(job.motor.Motor(False).limits[0]))
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    radius = PROFILES[slot%2]
    def execute(s,u):
        job.access.relocate(a,s,hand,long,np.zeros(3))
        assert not guard.violations(a.data,update=False)
        return evaluator.observe(t,long,a,sim,hand,s,u,face)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            issued,delivered = lesson(player,h,sign,radius)
            record = execute(s,delivered)
            assert min(v.get('tick',100) for v in record['outcomes'])>18
            start_ns = perf_counter_ns()
            estimates = learn(player,h,issued,record['encoders'])
            fit_ns = perf_counter_ns()-start_ns
            practice = dict(id=uid,issued=issued.tolist(),delivered=delivered.tolist(),fit_ns=fit_ns,
                            estimates=np.stack(estimates).tolist(),**record)
            for (i,j,uid,s,h,sign),r in zip(samples,d['rows'],strict=True):
                sent,u = actions(player,h,sign,radius,estimates)
                result = execute(s,u)
                assert (uid,j)==(r['id'],r['leg'])
                np.testing.assert_allclose(sent[6],r['commands'][6],atol=1e-12,rtol=0.)
                if slot<2:
                    assert result['outcomes'][6]['side']==r['outcomes'][6]['side']
                rows.append(dict(i=i,leg=j,id=uid,issued=sent.tolist(),delivered=u.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,practice=practice,radius=radius.tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
