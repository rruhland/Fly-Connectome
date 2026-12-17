"""CL397. Disjoint historical openings, no explicit sensing movement."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import os
import numpy as np
from . import effect_recall as agent,probe_recall_trials as saved,direction_memory_trials as native
from .direction_memory_trials import access,timing,learner,digest,_read,_write
from .effect_recall import ROLES,axis

ROOT = Path('artifacts/cl397_effect_recall')


def source(slot,files):
    data,_ = native.job.practice.load(files)
    body = axis.model.fit(data['q'][:,0],data['ref'])[0]
    prior = saved.trial.load(saved.ROOT/f'trial-{slot}.json.gz',files)
    records = []
    for i,((_,r,s),v) in enumerate(zip(saved.capture.population(slot,files),prior['rows'],strict=True)):
        assert r['id']==v['id'] and r['id'] not in data['launch']
        # Read the median controller's nominal commands, no calibration policy.
        nominal = np.array(v['u'])[v['ix'][saved.ROLES.index('ordinary')]]
        ref = np.array(r['obs'][r['req']['tick']][3][:5])
        sign,true = saved.capture.change(slot,i)
        expected = v['groups'][0]['results']['empty']
        np.testing.assert_array_equal(np.clip(nominal@true.T,-.8,.8),
                     np.array(v['u'])[v['ix'][saved.ROLES.index('empty')]])
        records.append((s,r['id'],ref,nominal,sign,true,expected))
    return body,records


class Study:
    def __init__(self,body,limits):
        self.body,self.limits = body,limits
        self.history = []
        self.carry = axis.Store()
        self.by_setting = {k:axis.Store() for k in (-1,0,1)}

    def test(self,ref,u,enc,setting,true):
        start = perf_counter_ns()
        lesson = axis.sense(self.body,self.limits,ref,u[:axis.CUT],enc)
        mapping,weights = agent.retrieve(self.history,lesson,'address')
        command = agent.issue(self.limits,ref,u,mapping)
        ns = perf_counter_ns()-start
        m = dict(empty=axis.I,current=self.carry.read(lesson,'current'),carry=self.carry.read(lesson),
                 address=mapping,uniform=agent.retrieve(self.history,lesson,'uniform')[0],
                 nearest=agent.retrieve(self.history,lesson,'nearest')[0],
                 label=self.by_setting[setting].read(lesson),exact=true)
        issued = np.stack([command if k=='address' else agent.issue(self.limits,ref,u,m[k]) for k in ROLES])
        self.history.append(lesson)
        self.carry.write(lesson)
        self.by_setting[setting].write(lesson)
        return issued,np.stack([m[k] for k in ROLES]),weights,ns


def run(slot):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (agent,axis,axis.base,axis.model,axis.model.forward,learner.sensor,
          native,native.job.practice,saved,saved.capture,saved.archive,saved.trial,access,access.stand,
          timing,timing.native,timing.advance,timing.advance.a,t,t.A,long,body))
    model,records = source(slot,files)
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    study = Study(model,hand.limits)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,key,ref,u,sign,true,expected in records:
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                action = np.clip(u@true.T,-.8,.8)
                init,_,award = timing.evaluate(t,long,a,sim,hand,s,14,action[None],1.)
                enc = learner.sensor.encoder(init[0,:axis.CUT+1])
                issued,maps,w,ns = study.test(ref,u,enc,sign,true)
                assert abs(issued).max()<=.8
                np.testing.assert_array_equal(issued[:,:axis.CUT],np.tile(u[:axis.CUT],(len(issued),1,1)))
                moves,idx = np.unique(np.clip(issued@true.T,-.8,.8),axis=0,return_inverse=True)
                idx = idx.ravel()
                access.relocate(a,s,hand,long,np.zeros(3))
                q,approach,y = timing.evaluate(t,long,a,sim,hand,s,14,moves,1.)
                hit = approach[:,18]==1
                assert np.all(60*approach[hit,0]>axis.CUT)
                np.testing.assert_array_equal(learner.sensor.encoder(q[:,:axis.CUT+1]),np.tile(enc,(len(q),1,1)))
                np.testing.assert_array_equal(y[idx[0]],award[0])
                assert (hit[idx[0]],*map(bool,[award[0,0],award.all()]))==(expected['hit'],bool(expected['side']),expected['stable'])
                rows.append(dict(id=key,setting=sign,enc=enc.tolist(),issued=issued.tolist(),maps=maps.tolist(),
                    weights=w,award=y[idx].tolist(),hit=hit[idx].tolist(),ns=ns,
                    branches=1+len(moves)+2*(int(y[:,0].sum())+int(award[0,0]))))
                print(slot,key,flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
