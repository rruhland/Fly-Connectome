"""CL513. Fully cross the CL511 action sets with three starting heights."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import rolling_teacher as job, rolling_teacher_score as grade
from .rolling_teacher import cuts,engine,worker,digest

ROOT = Path('artifacts/cl513_shift_support')
OFFSETS = (0.,-.001,.001)


def coverage(award):
    assert award.ndim==2 and award.shape[1]==3 and award.dtype==bool
    any_per_column = award.any(0)
    shared = award.all(1)
    return dict(legal=award.sum(0).tolist(),pairs=[int((award[:,i]&award[:,j]).sum())
        for i,j in ((0,1),(0,2),(1,2))],common=int(shared.sum()),
        separate=bool(any_per_column.all() and not shared.any()),uncovered=bool(not any_per_column.all()))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(grade.__file__)}
    train = worker.training(files)
    records = {r['id']:r for r in grade.load(slot,files)['rows'] if not r['lag'] and 'steps' in r}
    advance = engine.native.advance
    rows = []
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                if j!=p['offers']-1:
                    continue
                uid = p['card']['id']
                row = records.pop(uid)
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                u = cuts.command(train,p,tick,r)
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                awards,hits = [],[]
                def branch(batch):
                    outputs = [advance.extended(a,sim,cut if dz==0 else t.A.shifted(a,cut,dz),
                                False,batch)[0] for dz in OFFSETS]
                    awards.append(np.column_stack([out['legal'] for out in outputs]).astype(bool))
                    hits.append(np.column_stack([out['approach'][:,18]==1 for out in outputs]))
                    return dict(award=awards[-1],approach=outputs[0]['approach'],departure=outputs[0]['exit'])
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    result = job.search(branch,u,r['clock'],hand.limits[0,:5],uid)
                assert result['steps']==row['steps']
                assert [list(sol) for sol in result['solutions']]==row['solutions']
                award = np.vstack(awards)
                hit = np.vstack(hits)
                assert (hit|~award).all()
                print(uid,coverage(award),flush=True)
                rows.append(dict(id=uid,award=award.tolist(),hit=hit.tolist()))
        assert not records
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


def report():
    files = {Path(__file__)}
    summary = []
    cpu = 0.
    for slot in range(4):
        f = ROOT/f'case-{slot}.json.gz'
        files.add(f)
        data = worker._read(f)
        assert all(digest(p)==v for p,v in data['pins'].items())
        cpu += data['cpu']
        records = {r['id']:r for r in grade.load(slot,files)['rows'] if not r['lag'] and 'steps' in r}
        for r in data['rows']:
            row = records.pop(r['id'])
            award,hit = np.asarray(r['award']),np.asarray(r['hit'])
            assert award.shape==hit.shape==(job.BATCH*len(row['steps']),3)
            assert np.flatnonzero(award.all(1)).tolist()==sorted(k*job.BATCH+i for _,k,i,_ in row['solutions'])
            for k,step in enumerate(row['steps']):
                ix = slice(k*job.BATCH,(k+1)*job.BATCH)
                assert award[ix,0].sum()==step['legal'] and hit[ix,0].sum()==step['hit']
            summary.append(dict(id=r['id'],paths=len(award),hits=hit.sum(0).tolist(),**coverage(award)))
        assert not records
    counts = {k:sum(bool(r[k]) for r in summary) for k in ('common','separate','uncovered')}
    assert sum(counts.values())==len(summary)==24 and counts['common']==9
    out = dict(rows=summary,offsets=OFFSETS,counts=counts,advance=counts['separate']>=4,
               branches=sum(r['paths']*3 for r in summary),cpu=cpu,
               pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    print(counts,out['branches'],cpu)
    worker._write(ROOT/'results.json',out)


if __name__=='__main__':
    if len(sys.argv)==1:
        report()
    else:
        run(int(sys.argv[1]))
