"""CL614. Separate movement influence from repeatable value on another launch."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import recall_credit as job
from .recall_credit import ROOT,cuts,worker,digest,engine


def utility(ids,launch,effects):
    # Subtract each whole launch from both numerator and denominator.
    groups,count = np.unique(launch,return_inverse=True,return_counts=True)[1:]
    m = int(groups.max())+1
    shape = (m,1+int(ids.max()))
    def aggregate(x):
        pool = np.zeros(shape)
        np.add.at(pool,(groups[:,None],ids),x/count[groups,None])
        return (pool.sum(0)-pool)[groups[:,None],ids]
    return aggregate(effects)/(1.+aggregate(1.))


def pick(scores):
    return np.where(scores.max(1)>1.e-12,scores.argmax(1)+1,0)


def analyze(rows):
    ids = np.array([r['ids'] for r in rows])
    launch = np.array([r['launch'] for r in rows])
    hit,legal,stable = [np.array([r[k] for r in rows]) for k in ('hit','legal','stable')]
    first = np.array([not r['leg'] for r in rows])
    delta = legal[:,1:].astype(float)-legal[:,:1]
    i = np.arange(len(rows))
    def score(choice):
        effect = legal[i,choice].astype(int)-legal[:,0]
        changed = effect!=0
        return dict(hits=int(hit[i,choice].sum()),legal=int(legal[i,choice].sum()),
                    stable=int(stable[i,choice].sum()),used=int((choice!=0).sum()),
                    saves=int((effect>0).sum()),lost=int((effect<0).sum()),
                    opening=int(effect[first].sum()),launches=len(set(launch[changed])))
    values = utility(ids,launch,delta)
    choices = dict(original=i*0,fixed=i*0+1,learned=pick(values),reverse=pick(-values))
    summary = {k:score(c) for k,c in choices.items()}
    for r,v,j in zip(rows,values,choices['learned'],strict=True):
        r.update(utility=v.tolist(),chosen=int(j))
    rng = np.random.default_rng(614)
    shuffle = [int(legal[i,pick(utility(ids,launch,rng.permuted(delta,axis=1)))].sum()) for _ in range(1000)]
    def cover(mask):
        return dict(n=int(mask.sum()),launches=len(set(launch[mask])),opening=int((mask&first).sum()))
    any_save = ~legal[:,0]&legal[:,1:].any(1)
    robust = ~legal[:,0]&stable[:,1:].any(1)
    space = dict(saves=cover(any_save),robust=cover(robust),risks=cover(legal[:,0]&(~legal[:,1:]).any(1)),
                 saved_pairs=int((delta>0).sum()),lost_pairs=int((delta<0).sum()))
    v = summary['learned']
    p90 = float(np.percentile(shuffle,90))
    score_pass = (v['legal']>=summary['original']['legal']+2 and
                  v['legal']>max(summary['fixed']['legal'],summary['reverse']['legal'],p90) and
                  v['stable']>=summary['original']['stable'])
    return dict(summary=summary,coverage=space,shuffle=shuffle,p90=p90,utility_pass=score_pass,
                capacity_pass=int(robust.sum())>=6)


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',cuts.ROOT/'results.json'}
    train = worker.training(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        for (_,p,t,j,r,_),saved in zip(cuts.cases(slot,files),d['rows'],strict=True):
            ids,strength,u = job.proposals(train,p,t,r)
            np.testing.assert_array_equal(saved['u'],u)
            assert (p['card']['id'],j)==(saved['id'],saved['leg'])
            assert len(set(ids))==8 and len(u)==9
            out = saved['outcomes']
            engine.check(p,j,out[0])
            rows.append(dict(launch=saved['id'],leg=j,ids=ids.tolist(),strength=strength.tolist(),
                             hit=[v['hit'] for v in out],legal=[bool(v['side']) for v in out],
                             stable=[v['stable'] for v in out]))
    assert len(rows)==93 and len(set(r['launch'] for r in rows))==24
    result = analyze(rows)
    assert result['summary']['original']['legal']==69
    print({k:v for k,v in result.items() if k!='shuffle'})
    worker._write(ROOT/'results.json',dict(**result,rows=rows,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
