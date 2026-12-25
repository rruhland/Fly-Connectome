"""CL1115. Physical preparation from a preceding stroke, across actual cue times."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import recovery_clock as clock,recovery_states as source,stance_trials as prior
from .recovery_states import ROOT
from .stance_trials import states,body,load,worker,digest,engine


def examples(slot,files):
    index = {(r['id'],r['leg']):r for r in load(prior.ROOT/f'case-{slot}.json.gz',files)['rows'] if r['leg']}
    later = (x for x in states.cases(slot,files) if x[3])
    for (s,p,t,j,r,h),(c,_,end,k,req,_) in zip(source.cases(slot,files),later,strict=True):
        assert (j,r)==(k,req) and end==r['tick'] and s['index'][0]==c['index'][0]
        uid = p['card']['id']
        if (uid,j) in index:
            yield index.pop((uid,j)),p,s,c,t,end
    assert not index


def trial(a,hand,long,guard,sim,t,s,c,p,start,end,lead,tape):
    u = np.vstack((np.array(p['actions'][start:end-lead])[:,:5] if start<end-lead else np.empty((0,5)),
                   tape[:lead]))
    state,reason,tr = clock.progress(a,hand,long,guard,s,c,u)
    if reason:
        return dict(reason=reason,wins=[False]*3,hit=False),tr
    with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
        result = prior.prior.evaluate(t,long,a,sim,hand,state,tape[None,lead:])
    return dict(reason=None,wins=[x[0] for x in result['wins']],hit=result['hits'][0][0]),tr


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt29_rally_physics as phy
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (clock,source,clock.teacher,clock.teacher.pace,prior,prior.study,
        prior.prior,body,states,states.capture,prior.memory,worker,engine,engine.access,engine.access.stand,
        engine.native,advance,advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E,phy))
    base = {(r['id'],r['leg']):r for r in load(states.ROOT/f'case-{slot}.json.gz',files)['rows']}
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for row,p,s,c,lo,hi in examples(slot,files):
                obs = p['obs']
                b = base[row['id'],row['leg']]
                old = prior.memory.decode(np.array(b['code']),60*b['f'][2],np.array(row['ref']),hand.limits)
                def simulate(i,command):
                    return trial(a,hand,long,guard,sim,t,s,c,p,lo,hi,hi-i,command)
                original,trace = simulate(hi,old)
                assert original['reason'] is None,(row['game'],original)
                err = float(np.max(abs(np.array(trace)-np.array([o[2][:5] for o in obs[lo:hi+1]]))))
                assert err<1.e-7 and original['wins']==row['scores']['original']['wins'],(row['game'],err,original)
                times = clock.boundaries(obs,lo,hi)
                trials = {}
                for i in sorted(set(times.values())):
                    moves = clock.tape(row['code'],np.array(obs[i][3]),hi-i,hand.limits)
                    result,_ = simulate(i,moves)
                    trials[i] = dict(result,stamp=prior.prior.study.prior.stamp(moves))
                rows.append(dict(id=row['id'],leg=row['leg'],game=row['game'],f=row['f'],error=err,
                    times=times,original=original,full=row['scores']['full'],attempts={k:trials[i] for k,i in times.items()}))
                print(slot,len(rows),row['game'],original['wins'][0],[k for k,i in times.items() if all(trials[i]['wins'])],flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
