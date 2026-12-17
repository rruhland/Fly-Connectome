"""CL408. Execute a matched prefix for each sensing control and verify the reissued trajectory."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import response_timing as agent,velocity_stream_trials as previous,drive_switch as timing
from .velocity_stream_trials import fit,cuts,job,digest,_read,_write
from .response_timing import CUT,ROLES

ROOT = Path('artifacts/cl408_response_timing')


def setting(panel,i):
    sign = 1-2*panel
    single = ((.8,0,1.),(1.,2,1.))
    return ((1.,0,1.),single[panel],(.8,2,1.+sign*.1),(1.,0,1.-sign*.1),
            single[1-panel],(.8,2,1.-sign*.1))[i//4]


def training(files):
    ids,keys,values = fit.load(files)
    samples = []
    for slot in range(4):
        for _,p,t,j,r,h in cuts.base.cases(slot,files):
            q,b = np.array([v[2:] for v in p['obs'][t:t+CUT+1]]).transpose(1,0,2)
            assert p['card']['id'] in ids[:,0]
            samples.append((q,b))
    assert len(samples)==70
    return agent.fit(samples),(keys[::16],values[::16])


def cases(panel,files):
    inputs = []
    for k in (2*panel,2*panel+1):
        order = {p['card']['id']:i for i,p,_ in cuts.points(k,files)}
        for s,p,t,j,r,h in cuts.cases(k,files):
            uid = p['card']['id']
            i = order[uid]
            packets = []
            for v in p['obs'][t:t+11]:
                x = None if v[1] is None else np.array(v[1],float)
                if x is not None:
                    x[3:] *= setting(panel,i)[2]
                packets.append(x)
            inputs.append((i,j,uid,s,r['sign'],packets))
    return sorted(inputs,key=lambda x:x[:2])


def run(panel):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (agent,agent.sensor,agent.stream,agent.stream.motor,agent.stream.cam,fit,
        previous,cuts,cuts.base,job,job.motor,job.motor.cam,job.motor.path,timing,timing.native,timing.advance,
        timing.advance.a,job.access,job.access.stand,t,t.A,long,body))
    coef,train = training(files)
    inputs = cases(panel,files)
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(hand.limits,m.limits)
    rows = []
    history = None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,sign,x in inputs:
                gain,lag,speed = setting(panel,i)
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                predictions = [agent.read(m.observer,train,x,sign,mode)[0] for mode in (False,True)]
                start_u = np.stack([agent.issue(p,0.) for p in predictions])
                def execute(cmd):
                    u,idx = np.unique(timing.deliver(cmd,lag),axis=0,return_inverse=True)
                    ix = idx.ravel()
                    q,approach,y = timing.evaluate(t,long,a,sim,hand,s,14,u,gain)
                    hit = approach[:,18]==1
                    times = np.where(hit,approach[:,0]*60.,-1.)
                    assert np.all(times[hit]>10.)
                    enc = agent.sensor.encoder(q[:,:CUT+1])
                    assert np.isfinite(enc).all()
                    return enc[ix],times[ix],y[ix],len(u)+2*int(y[:,0].sum())
                q,_,baseline,n = execute(start_u)
                sent,lead = agent.choices(coef,m.limits,predictions,start_u,q,history)
                history = lead[ROLES.index('carry')]
                enc,tick,y,b = execute(sent)
                for k,role in enumerate(ROLES):
                    z = int(role not in ('fixed','body'))
                    np.testing.assert_array_equal(sent[k,:CUT],start_u[z,:CUT])
                    np.testing.assert_array_equal(enc[k],q[z])
                np.testing.assert_array_equal(y[[7,0]],baseline)
                rows.append(dict(i=i,leg=j,id=uid,lead=lead,enc=q.tolist(),tick=tick.tolist(),
                     y=y.tolist(),setting=[gain,lag,speed],commands=sent.tolist(),branches=b+n))
                print(panel,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{panel}.json.gz',dict(cpu=process_time()-start,rows=rows,coef=coef.tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
