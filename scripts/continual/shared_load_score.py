"""CL625. Hold out each launch for population selection."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import shared_load as job, motion_attention as motor
from .shared_load import worker,cuts,ROOT,population,digest,eligible


def choose(y,weights):
    # Each row is a separate practice arrival. No privileged diagnostics.
    safe = ~((y[:,0:1,0])&~y[:,:,0]).any(0)
    utility = .5*(y.mean(2)+y.all(2))
    objective = weights@utility
    return int(np.lexsort((np.linalg.norm(population(),axis=1),-objective,~safe))[0])


def select(x,y,f):
    shared = choose(y,np.ones(len(x)))
    w = .1+np.exp(-.5*np.square((x-f)/motor.SCALE[:6]).sum(1))
    local = choose(y,w)
    shuffled = choose(y,w[np.random.default_rng(625).permutation(len(w))])
    return shared,local,shuffled


def reverse(k):
    n = (len(population())-1)//2
    return np.where(k==0,0,np.where(k>n,k-n,k+n))


def assess(rows):
    x = np.array([r['f'] for r in rows])
    y = np.array([r['award'] for r in rows])
    launch = np.array([r['id'] for r in rows])
    net = np.array([r['net'] for r in rows])
    first = np.array([r['leg']==0 for r in rows])
    i = np.arange(len(rows))
    selections = []
    for uid,f in zip(launch,x):
        m = launch!=uid
        selections.append(select(x[m],y[m],f))
    a,b,c = np.array(selections).T
    def report(k):
        v = y[i,k]
        changes = v[:,0].astype(int)-y[:,0,0]
        return dict(index=k.tolist(),used=int((k!=0).sum()),legal=int(v[:,0].sum()),stable=int(v.all(1).sum()),
            net=int(v[net,0].sum()),opener=int(v[first,0].sum()),opening_lost=int((changes[first]<0).sum()),
            saves=int((changes>0).sum()),lost=int((changes<0).sum()))
    stats = {k:report(v) for k,v in dict(original=i*0,shared=a,local=b,shuffled=c,
                                           shared_reverse=reverse(a),local_reverse=reverse(b)).items()}
    recover = int(y[net,:,0].any(1).sum())
    robust = int(y[net].all(2).any(1).sum())
    def passed(k):
        r = stats[k]
        return (recover>=2 and r['legal']>=stats['original']['legal']+2 and r['net']>0 and
                not r['opening_lost'] and r['stable']>=stats['original']['stable'] and
                r['legal']>stats[k+'_reverse']['legal'])
    promote = None
    if passed('shared'):
        promote = 'shared'
    if passed('local') and (not promote or (stats['local']['legal']>stats['shared']['legal']
                                             and stats['local']['stable']>=stats['shared']['stable'])):
        promote = 'local'
    return dict(stats=stats,promote=promote,net_possible=recover,net_robust=robust,
                full_shared=choose(y,np.ones(len(y))))


def report():
    files = {Path(__file__),Path(motor.__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    cpu = 0.
    start = process_time()
    rows = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        source = (r for r in cuts.cases(slot,files) if eligible(r[4]['choice']['f']))
        for (s,p,t,j,r,h),row in zip(source,data['rows'],strict=True):
            assert (row['id'],row['leg'],row['f'])==(p['card']['id'],j,r['choice']['f'])
            served = p['placements']['delivered'][j]
            assert row['hit'][0][0]==(served['near_contact'] is not None)
            assert row['award'][0][0]==served['near_landed']
            own = j==p['offers']-1 and p['terminal']['reason']=='own_half'
            net = own and any(e['kind']=='net' and e['step']>=t for e in p['events'])
            rows.append(dict(row,own=own,net=net))
    assert len(rows)==14 and sum(r['net'] for r in rows)==4
    result = assess(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(**result,rows=rows,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
