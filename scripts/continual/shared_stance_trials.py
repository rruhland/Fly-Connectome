"""CL1112. Compare one acquired stance to two fixed controls on identical arrivals."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import shared_stance as study,stance_trials as start,first_states as states
from .shared_stance import ROOT,prior,engine,load,digest,worker,POSTURES,PREDICT


def commands(name,r,ref,limits,cap):
    actions = {}
    for timing in ('wait','early'):
        actions[name+'_'+timing] = study.command(r,ref,limits,cap,early=timing=='early')
    if name=='learned':
        for role in PREDICT:
            actions[role] = study.command(r,ref,limits,cap,np.array(r['rates'][role]))
    return actions


def records(files):
    lesson = load(ROOT/'lesson.json',files)
    for k,v in lesson['pins'].items():
        assert digest(k)==v
        files.add(Path(k))
    tests = study.data(files)[1]
    return lesson,{(r['id'],r['leg']):dict(r,rates=p['rates']) for r,p in zip(tests,lesson['records'],strict=True)
                   if (r['id'],r['leg'])==(p['id'],p['leg'])}


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt29_rally_physics as phy
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    clock = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (study,start,start.body,states,states.capture,prior,prior.study,
        prior.memory,prior.study.prior,worker,engine,engine.access,engine.access.stand,engine.native,advance,
        advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E,phy))
    lesson,index = records(files)
    cap = np.array(lesson['cap'])
    assert len(index)==113
    earlier = load(states.ROOT/f'case-{slot}.json.gz',files)['rows']
    bank,excluded,_ = prior.study.prior.training(files)
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for b,(s,p,tick,j,r,h) in zip(earlier,states.cases(slot,files),strict=True):
                uid = p['card']['id']
                row = index[uid,j]
                assert (uid,j)==(b['id'],b['leg']) and uid not in excluded
                lead = r['tick']-tick
                assert row['lead']==lead and r['choice']['f']==row['f']
                np.testing.assert_array_equal(row['key'],np.array(h['x'])/study.vision.SCALE)
                scores = {}
                for name in POSTURES:
                    if name=='usual':
                        state,reason = s,None
                        ref = np.array(h['ref'][:5])
                    else:
                        ref = np.array(lesson['poses'][name])
                        state,reason = start.prepare(a,hand,long,guard,s,ref)
                    proposals = commands(name,row,ref,hand.limits,cap)
                    if name=='usual':
                        old = prior.study.replay(bank,np.array(row['f']),ref,hand.limits,r['revision'])
                        proposals['original'] = np.vstack([np.zeros((lead,5)),old]),-1
                    tapes = np.stack([v[0] for v in proposals.values()])
                    assert np.max(abs(tapes))<=.8 and np.isfinite(tapes).all()
                    if not reason:
                        unique,reverse = np.unique(tapes,axis=0,return_inverse=True)
                        with engine.native.source.surface(a,sim,engine.LEVELS['regular']),patch.object(advance,'LEAD',14+lead):
                            result = prior.evaluate(t,long,a,sim,hand,state,unique)
                    for i,(role,(u,choice)) in enumerate(proposals.items()):
                        wins,hit = [False]*3,False
                        if not reason:
                            k = reverse.ravel()[i]
                            wins,hit = [x[k] for x in result['wins']],result['hits'][0][k]
                        scores[role] = dict(reason=reason,wins=wins,hit=hit,choice=choice,
                            stamp=prior.study.prior.stamp(u),variation=float(abs(np.diff(u,axis=0,prepend=0.,append=0.)).sum()))
                assert scores['original']['wins']==[x[0] for x in b['wins']]
                assert scores['original']['hit']==b['contacts'][0][0]
                rows.append(dict(id=uid,leg=j,game=row['game'],f=row['f'],lead=lead,warning=b['active'],scores=scores))
                if len(rows)%5==0:
                    print(slot,len(rows),{k:sum(v['scores'][k]['wins'][0] for v in rows) for k in scores},flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-clock,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
