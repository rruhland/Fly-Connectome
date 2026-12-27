"""CL1840. Independent pitch decisions on fixed visual development films."""
from pathlib import Path
import sys

import numpy as np

from . import arm_kernel_score as score, kernel_recall as recall
from .arm_kernel_score import action,base,old,pair,src,SIZE,kernel,STEP

ROOT = Path('artifacts/cl1840_kernel_recall')
ROLES = ('ready','association','pooled','recent','swap')
MAP = dict(other='foreign',selected='association',frozen='association')


def inputs():
    return [ROOT/'PROTOCOL.md',Path(__file__),Path(recall.__file__),Path(score.__file__),
            Path(kernel.__file__),score.ROOT/'results.json.gz',*action.inputs()]


def predict(r,state,bank,other):
    m = score.move(r)
    errors = {}
    for k in score.ROLES:
        a,w = recall.recall(state,bank,MAP.get(k,k),other)
        if m is not None:
            errors[k] = kernel.errors(m,a,k!='frozen')
    return errors


def replay(e,u,q,k):
    lo,hi = e['r']['start'],min(len(e['tape'])-1,e['stop'])
    if lo is None or hi<=lo:
        return
    return kernel.Movement(u[k,lo:hi,1:4],q[k,lo:hi+1,6:9]/STEP,u[k,lo-1,1:4])


def intervene(e,r,mem,other,play,sim):
    state = e['state']
    result = [recall.recall(state,mem[v],v,other) for v in ROLES]
    a = np.stack([z[0] for z in result])
    x = np.repeat(e['landing'][None],len(a),axis=0)
    u,q = play(e['p'][0],e,x,a.copy(),detail=True)
    action.record(e,u,q[:,:,:3],sim,r)
    n,h = pair.common.grade(sim,e,u)
    if e['frames']:
        cost,turn,issued,tail = pair.common.base.motion.motion(e,q[:,:,:3],u)
    else:
        cost,turn,issued,tail = np.zeros((4,len(a)))
    out,lessons = {},{}
    for j,k in enumerate(ROLES):
        m = replay(e,u,q,j)
        if j==0 and m is not None:
            observed = score.move(r)
            np.testing.assert_array_equal(m.u,observed.u)
            np.testing.assert_array_equal(m.q,observed.q)
            np.testing.assert_array_equal(m.initial,observed.initial)
        lessons[k] = recall.record(state,m)
        delta = np.flatnonzero((u[j]!=u[0]).any(1))
        t = r['trace'][16+int(delta[0])]['obs']['now'] if len(delta) else None
        out[k] = dict(first=t,n=int(n[6,j]),high=int(h[6,j]),floor=int(n[:,j].min()),
                      strong=int(h[:,j].min()),turns=int(turn[j]),issued=int(issued[j]),
                      tail=float(tail[j]),cost=float(cost[j]),weights=result[j][1],
                      before=[int(t is not None and len(r['contacts'])>i and t<r['contacts'][i]['time'])
                              for i in range(2)],response=recall.response(a[j]))
    return out,lessons


def capture(panel,first,last):
    files = inputs()
    constants = old.archive.sim.constants()
    out = []
    for i in range(first,last):
        r = action.read(panel,i,files)
        e = action.film(panel,i,r,constants)
        out.append(dict(i=i,seed=r['seed'],params=e['p'][0],state=e['state']))
    base.write(ROOT/f'{panel}-{first}.json.gz',dict(rows=out,pins=src.pins(files),cpu=pair.cpu()))


def build(panel,i,r,params):
    assert params['i']==i and params['seed']==r['seed']
    with action.sessions.config(panel,i,'reset',None):
        e = pair.example(base.study.slot(i),r,np.array(params['params']),'active')
    e.update(x0=pair.fit.baseline(e),state=np.array(params['state']))
    action.rates.features(e)
    return e


def records(panel,files):
    count,width = SIZE[panel]
    paths = [ROOT/f'{panel}-{first}.json.gz' for first in range(0,count*width,12)]
    files.extend(paths)
    chunks = [pair.read(p) for p in paths]
    for d in chunks:
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
    return [r for d in chunks for r in d['rows']],sum(d['cpu'] for d in chunks)


def run(panel,files,play,sim):
    count,width = SIZE[panel]
    data,cpu = records(panel,files)
    out = []
    banks = [{k:[] for k in ROLES} for _ in range(count)]
    for slot in range(width):
        pending = []
        for g in range(count):
            i = g*width+slot
            r = action.read(panel,i,files)
            e = build(panel,i,r,data[i])
            bank = banks[g]
            other = banks[(g+1)%count]['ready']
            errors = predict(r,e['state'],bank['ready'],other)
            change,learned = intervene(e,r,bank,other,play,sim)
            pending.append(learned)
            out.append(dict(i=i,seed=r['seed'],errors=errors,play=change))
        for bank,update in zip(banks,pending,strict=True):
            for role in ROLES:
                bank[role].append(update[role])
    return sorted(out,key=lambda x:x['i']),cpu


def summary(rows,width):
    result = {}
    for role in ROLES:
        a = [r['play'][role] for r in rows]
        d = np.asarray([s['n']-r['play']['ready']['n'] for s,r in zip(a,rows,strict=True)])
        by = d.reshape(-1,width).sum(1)
        result[role] = dict(**{k:sum(x[k] for x in a) for k in
                               ('n','high','floor','strong','turns','issued','cost')},
                    gain=int(np.maximum(0,d).sum()),loss=int(np.maximum(0,-d).sum()),
                    openings=sum(x['n']>0 for x in a),
                    displaced=sum(x['n']==0 and r['play']['ready']['n']>0 for x,r in zip(a,rows,strict=True)),
                    before=np.sum([x['before'] for x in a],axis=0),by=by,omit=int(d.sum()-by.max()))
    return result


def main():
    files = inputs()
    panels = {}
    cost = 0.
    with pair.runtime() as (play,sim):
        for name,(_,width) in SIZE.items():
            rows,used = run(name,files,play,sim)
            cost += used
            stats = score.summarize(rows,width)
            result = summary(rows,width)
            panels[name] = dict(rows=rows,stats=stats,plays=result)
            print(name,stats['passed'],result,flush=True)
    base.write(ROOT/'results.json.gz',dict(panels=panels,pins=src.pins(files),cpu=pair.cpu()+cost))


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        capture(sys.argv[1],*map(int,sys.argv[2:]))
