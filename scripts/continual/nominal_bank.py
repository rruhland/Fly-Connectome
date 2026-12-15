"""CL243. Distinguish rejecting failed demonstrations from using offset labels."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import pose_recall_score as base
from .pose_recall_score import learner,job,native,prior,digest,_read,_write

ROOT = Path('artifacts/cl243_nominal_bank')
BLIND = learner.ROLES.index('blind')
FULL = learner.ROLES.index('metric')


def prepare(files):
    files.update([Path(__file__),ROOT/'PROTOCOL.md',base.ROOT/'results.json'])
    files.update(Path(o.__file__) for o in (base,job,prior.job.prior,native,learner))
    b,d,bank,_,_ = base.load(files)
    _,_,r,data = prior.job.prior.load(files)
    filtered = dict(bank,stable=np.ones(len(bank['won']),bool))
    compact = {k:v[bank['won']] if k!='limits' else v for k,v in bank.items()}
    methods = np.flatnonzero(bank['won'])
    rows = []
    for j,i in enumerate(d['index']):
        pad = b['start_pad'][i]
        begin = 14-b['lead'][i]
        inputs = r['frozen'][j],b['at_cue'][i],'metric',46-begin
        direct,h = learner.issue(compact,*inputs)
        np.testing.assert_array_equal(direct,d['u'][j,1+FULL,begin:])
        assert methods[h]==d['ids'][j,FULL]
        u,k = learner.issue(filtered,*inputs)
        blind = d['ids'][j,BLIND]
        if bank['won'][blind]:
            assert k==blind
        tape = d['u'][j,0].copy()
        tape[begin:] = u
        equal = np.flatnonzero(np.all(d['u'][j,:,pad:]==tape[pad:],axis=(1,2)))
        rows.append(dict(i=i,tape=tape,pad=pad,id=k,match=int(equal[0]) if len(equal) else -1,
                         blind=blind,full=d['ids'][j,FULL]))
    return rows,b,d,bank,data


def collect():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (long,t,t.A,job.access,job.job,job.stand,job.advance,job.advance.a,native.trial))
    rows,b,d,bank,data = prepare(files)
    states = native.trial.cuts(data,files)
    a,body,sim,stock,_ = job.access.setup(t,min(os.sched_getaffinity(0)),np.zeros(3))
    items = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for row in rows:
            if row['match']>=0:
                continue
            pad,i = row['pad'],row['i']
            u = row['tape'][None,pad:]
            out = job.job.evaluate(t,long,a,body,sim,states[i],14-pad,u)
            items.append(dict(index=i,u=row['tape'],outcome=out['outcome'][0],approach=out['approach'][0]))
    a.close()
    stock.close()
    dest = ROOT/'extra.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in items]) for k in items[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def report():
    files = set()
    start = process_time()
    rows,b,d,bank,_ = prepare(files)
    extra = native.checked(ROOT/'extra.npz',files)
    missing = {i:j for j,i in enumerate(extra['index'])}
    records = []
    for j,row in enumerate(rows):
        i,h = row['i'],row['match']
        if h>=0:
            y = d['outcome'][j,h]
        else:
            k = missing.pop(i)
            np.testing.assert_array_equal(row['tape'],extra['u'][k])
            y = extra['outcome'][k]
        responses = np.stack([d['outcome'][j,BLIND+1],y,d['outcome'][j,FULL+1]])
        records.append(dict(index=int(i),choices=[int(row[key]) for key in ('blind','id','full')],
                     launch=int(b['launch'][i]),match=h,outcome=responses.tolist()))
    assert not missing
    panels = []
    for g in (0,1):
        ix = b['group'][103:]==g
        launch = b['launch'][103:][ix]
        y = np.array([r['outcome'] for r in records])[ix]
        ids = np.array([r['choices'] for r in records])[ix]
        result = {}
        for j,name in enumerate(('blind','nominal','full')):
            h = max(0,j-1)
            a,c = y[:,j,0],y[:,h,0]
            result[name] = dict(total=int(a.sum()),stable=int(y[:,j].all(1).sum()),
                changed=int((ids[:,j]!=ids[:,h]).sum()),saved=launch[a&~c].tolist(),lost=launch[c&~a].tolist())
        panels.append(result)
    return dict(panels=panels,extra=len(extra['index']),branches=int(len(extra['index'])+2*extra['outcome'][:,0].sum()),
                records=records,cpu=_read(ROOT/'extra.json')['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    if not (ROOT/'extra.json').exists():
        collect()
    result = report()
    _write(ROOT/'results.json',result)
    print(result['panels'],result['extra'],result['branches'],result['cpu'])
