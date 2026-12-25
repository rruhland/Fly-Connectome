"""CL1110. Repeat nominal attempts, then independently verify small height changes."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import strike_repetition as study,motion_limits as limits
from .strike_repetition import ROOT,teacher,reach
from .motion_limits import job,states,engine,worker,digest,load


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP,body.MODEL,engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (study,limits,teacher,reach,reach.teach,reach.fit,reach.teach.geometry,
        body,job,job.pace,job.effect_practice.flight,job.prior,states,states.capture,engine,engine.access,
        engine.access.stand,engine.native,worker,advance,advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    cap = np.array(load(job.effect_practice.flight.ROOT/'results.json',files)['cap'])
    index = {(r['id'],r['leg']):r for r in load(job.ROOT/f'case-{slot}.json.gz',files)['rows'] if r['f'][1]<1.1}
    arm,shift = body.Arm(),engine.load_shift()
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with patch.object(long,'LENGTH',advance.a.LENGTH):
            fn = long.compiled.__wrapped__(False)
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,p,tick,j,r,h in states.cases(slot,files):
                uid = p['card']['id']
                if (uid,j) not in index:
                    continue
                prev = index.pop((uid,j))
                lead = r['tick']-tick
                ref = np.array(h['ref'][:5])
                f = np.array(r['choice']['f'])
                assert lead==prev['lead'] and f.tolist()==prev['f'] and ref.tolist()==prev['ref']
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                baseline = job.tapes(np.array([prev['code']]),np.array(prev['rate']),lead,60*f[2],ref,hand.limits)
                f[2] += lead/60
                plan,cost = study.plan(arm,shift,ref,cap,f,hand.limits)
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']),patch.object(advance,'LEAD',14+lead):
                    def grade(batch):
                        assert np.max(abs(batch))<=.8
                        out,tr = limits.collect(a,sim,cut,long,fn,batch)
                        success = np.flatnonzero(out['legal'])
                        stable = out['legal'].astype(bool)
                        for dz in (-.001,.001):
                            if len(success):
                                case = t.A.shifted(a,cut,dz)
                                result,_ = advance.extended(a,sim,case,False,batch[success])
                                stable[success] &= result['legal'].astype(bool)
                        return dict(legal=out['legal'].astype(bool).tolist(),stable=stable.tolist(),
                                    hit=(out['approach'][:,18]==1).tolist(),stamp=job.prior.stamp(batch)),tr
                    anchor,_ = grade(baseline)
                    for k in ('legal','stable','hit'):
                        assert anchor[k][0]==prev['scores']['pace'][k][0]
                    scores = {}
                    for name,rotate in [('learn',False),('rotate',True)]:
                        trials = []
                        attempt = plan
                        for step in range(3):
                            if step==0 and rotate:
                                outcome,tr = original
                            else:
                                batch = teacher.tapes(attempt,lead,ref,hand.limits)
                                outcome,tr = grade(batch)
                                if step==0:
                                    original = outcome,tr
                            updated,e = study.revise(plan,attempt,tr,ref,hand.limits,rotate)
                            trials.append(dict(outcome,code=attempt.tolist(),errors=e))
                            attempt = updated
                        scores[name] = trials
                    rows.append(dict(id=uid,leg=j,game=prev['game'],anchor=anchor,cost=cost.tolist(),scores=scores))
                    print(slot,prev['game'],[[sum(o['stable']) for o in trials] for trials in scores.values()],flush=True)
    finally:
        a.close()
        stock.close()
    assert not index
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
