"""CL1561. Native, matched direct policies from current public inputs and past lessons."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import packet_calibration_archive as source, local_drive_native as clock
from .packet_calibration_archive import ROOT, cal, archive


def opportunities(job,states,cause,files):
    for slot in range(4):
        for row in job.test.cases(slot,files):
            yield (488,523)[slot//2],int(row[0]['index'][0]),row
        for row in states.cases(slot,files):
            i = int(row[0]['index'][0])
            yield (909,914)[i//24],i%24,row
    for row in cause.cases(files):
        yield 1558,int(row[0]['index'][0]),row


def commands(earlier,bank,job,strong,limits,panel,r,ref,predictions):
    f = np.array(r['choice']['f'])
    if panel in (909,914):
        def query(new):
            return strong.read(bank,new,ref,limits)
    else:
        def query(new):
            return job.worker.base.motor.recall(*earlier,np.r_[new,r['choice']['key']],'small')
    initial = query(f)
    return np.stack([cal.reconcile(initial,query(x)) if not np.array_equal(x,f) else initial
                     for x in np.array(predictions)])


def evaluate(t,job,env,cut,batch):
    def actor(tape):
        return lambda j,q,ref:tape[j]
    wins = []
    for dz in (0.,-.001,.001):
        start = t.A.shifted(env[2],cut,dz) if dz else cut
        out,u,q,steps = job.fork.evaluate(*env,start,list(map(actor,batch)))
        for k,n in enumerate(steps):
            np.testing.assert_array_equal(batch[k,:n],u[k,:n])
        assert np.all(q[:,:cal.K+1]==q[:1,:cal.K+1])
        wins.append(out['legal'].astype(bool).tolist())
        if not dz:
            result = dict(hit=(out['approach'][:,18]==1).tolist(),steps=steps,
                          q=q.tolist(),rates=u.tolist())
    result['wins'] = wins
    return result


def main():
    start = clock.cpu()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    from . import braking_credit as job, stroke_states as states, crossing_cause as cause
    from . import intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==cal.LOCK
    modules = (source,clock,cal,cal.cam,archive,job,job.worker,job.worker.base.motor,job.cuts,
               job.cuts.revise,job.test,states,cause,direct,direct.memory,direct.practice,
               job.fork,job.engine,job.engine.access,
               job.engine.native,job.engine.native.advance,job.engine.native.advance.a,
               long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E)
    prior = cause.ROOT/'trials.json.gz'
    files = {Path(__file__),protocol,prior,long.C.L.F.CPP,*[Path(m.__file__) for m in modules]}
    schedule,n = source.schedules(files)
    check = {(r['game'],r['leg']):r for r in archive.read(prior)['rows']}
    earlier = job.worker.training(files)
    bank,_,_ = direct.training(files)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for panel,i,(s,p,tick,j,r,h) in opportunities(job,states,cause,files):
                if r['revision']['length']>4:
                    continue
                example = schedule[panel].pop((i,j))
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = np.array(p['obs'][tick][3][:5])
                batch = commands(earlier,bank,job,direct.memory,hand.limits,panel,r,ref,
                                 example['predictions'])
                if panel in (488,523,1558):
                    # Use the same multiplication order as the historical optical revision.
                    v = r['revision']
                    k = np.r_[r['choice']['f'],r['choice']['key']]
                    initial = job.worker.base.motor.recall(*earlier,k,'small')
                    exact = job.cuts.revise.revise(earlier,k,initial,v['delta'],v['weight']*v['gain'])
                    np.testing.assert_allclose(exact,batch[0],rtol=0.,atol=1.e-10)
                    batch[0] = exact
                if panel!=1558:
                    length = min(len(batch[0]),len(p['actions'])-tick,r.get('recovery',tick+46)-tick)
                    np.testing.assert_array_equal(batch[0,:length],np.array(p['actions'][tick:tick+length])[:,:5])
                else:
                    old = check[i,j]['trials'][0]
                    np.testing.assert_array_equal(batch[0,:old['steps'][0]],np.array(old['rates'][0])[:old['steps'][0]])
                result = evaluate(t,job,(long,sim,arena),cut,batch)
                if panel!=1558:
                    original = p['placements']['delivered'][j]
                    assert result['wins'][0][0]==original['near_landed']
                    assert result['hit'][0]==(original['near_contact'] is not None)
                else:
                    assert [z[0] for z in result['wins']]==[z['legal'][0] for z in check[i,j]['trials']]
                rows.append(dict(panel=panel,game=i,leg=j,id=p['card']['id'],**example,**result))
                print(panel,i,j,result['wins'][0],flush=True)
    finally:
        arena.close()
        stock.close()
    assert not any(schedule.values()) and len(rows)==48
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pins=pins,cpu=clock.cpu()-start,prior=n,roles=cal.ROLES)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    main()
