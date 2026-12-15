"""CL092. Action-specific kernel evidence transferable to a nearby public query."""
from pathlib import Path
from time import process_time
import numpy as np
from scipy.spatial.distance import cdist,pdist
from . import drive_recall_score as prior
from .drive_recall import _read,_write,digest,w

ROOT = Path('artifacts/cl092_local_write')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('local','global','pooled','frozen','reset','original','nearest','cold','wins','faults')


def keys(panel):
    return np.stack([w.key(row) for row in panel['forecast']])


def kernel(x,y,width):
    return np.exp(-.5*cdist(x,y,'sqeuclidean')/width**2)


def counts(practice,query,width,role):
    evidence = np.exp(-.5*query['dist']**2)
    shape = (len(evidence),1+evidence.shape[1])
    success = np.full(shape,.5)
    success[:,1:] += evidence
    total = success+.5
    if role!='cold':
        weight = kernel(keys(query),keys(practice),width)
        if role=='pooled':
            weight.fill(1.)
        success += weight@practice['survived'][:,:,4]
        total += weight.sum(1,keepdims=True)
    return np.stack((success,total))


def write(count,j,feedback,weights):
    count[1,:,j] += weights
    if feedback:
        count[0,:,j] += weights


def play(role,practice,query,order):
    width = float(np.median(pdist(keys(practice))))
    assert width>0
    counts0,counts1 = [counts(practice,d,width,role) for d in (practice,query)]
    states = np.concatenate((counts0,counts1),axis=1)
    offset = len(counts0[0])
    where = kernel(keys(query),np.vstack((keys(practice),keys(query))),width)
    if role in ('global','pooled'):
        where.fill(1.)
    if role=='cold':
        # A cold player has no fitted bandwidth. Use one public feature unit.
        where = kernel(keys(query),np.vstack((keys(practice),keys(query))),1.)
    def decide(c):
        return (c[0]/c[1]).argmax(1)
    before = decide(counts0)
    choices = np.empty(len(order),int)
    updates = []
    for k in order:
        j = int(decide(states[:,offset+k:offset+k+1])[0])
        if role=='original':
            j = 0
        elif role=='nearest':
            j = 1+int(query['dist'][k].argmin())
        choices[k] = j
        paid = bool(query['survived'][k,j,4])
        if role in ('local','global','pooled','cold') or role=='wins' and paid or role=='faults' and not paid:
            write(states,j,paid,where[k])
            updates.append(int(k))
    after = decide(states[:,:offset])
    if role in ('original','nearest'):
        before = after = np.zeros(offset,int) if role=='original' else 1+practice['dist'].argmin(1)
    return choices,before,after,updates


def select(d,j):
    return d['survived'][np.arange(len(j)),j]


def compare(a,b):
    return dict(earned=int(b.sum()),added=int((b&~a).sum()),lost=int((a&~b).sum()))


def test_order(practice,query,order):
    rows = {}
    ref = None
    for role in ('frozen',*(k for k in ROLES if k!='frozen')):
        j,before,after,updates = play(role,practice,query,order)
        pre,post = [select(practice,u)[:,4] for u in (before,after)]
        y = select(query,j)
        if role=='frozen':
            ref = j,y
        rows[role] = dict(choices=j.tolist(),updates=updates,changed=int((j!=ref[0]).sum()),
                legal=compare(ref[1][:,4],y[:,4]),robust=compare(ref[1].all(1),y.all(1)),
                early=int(y[order[:3],4].sum()),retention=compare(pre,post))
    assert rows['frozen']==rows['reset']
    return rows


def assess(runs,averages):
    def net(role,k,metric):
        return runs[k]['local'][metric]['earned']-runs[k][role][metric]['earned']
    def total(role,metric):
        return sum(net(role,k,metric) for k in runs)
    proceed = (total('frozen','legal')>=2 and total('frozen','robust')>=0
               and all(net('frozen',k,'legal')>=0 for k in runs)
               and sum(a['local']['legal']-a['frozen']['legal'] for a in averages.values())>0)
    return dict(advance=proceed,locality=proceed and all(total(r,'legal')>0 for r in ('global','pooled')),
                both=proceed and all(total(r,'legal')>0 for r in ('wins','faults')))


def report():
    files = {Path(__file__),PLAN,Path(prior.__file__),Path(w.__file__)}
    a,b = [prior.load(files,j)[0] for j in (0,1)]
    assert len(set(np.r_[a['launch'],b['launch']]))==18
    rng = np.random.default_rng(31592000)
    originals,means,checks = {},{},{}
    for label,p,q in [('cl064',a,b),('cl048',b,a)]:
        n = len(q['launch'])
        originals[label] = test_order(p,q,np.arange(n))
        checks[label] = []
        for _ in range(24):
            order = rng.permutation(n)
            record = test_order(p,q,order)
            checks[label].append(dict(order=order.tolist(),legal={r:v['legal']['earned'] for r,v in record.items()},
                                      robust={r:v['robust']['earned'] for r,v in record.items()}))
        means[label] = {r:{k:float(np.mean([v[k][r] for v in checks[label]])) for k in ('legal','robust')} for r in ROLES}
    return dict(original=originals,average=means,orders=checks,criteria=assess(originals,means),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    start = process_time()
    out = report()
    _write(ROOT/'results.json',out)
    print(out['criteria'],process_time()-start)
    for role in ROLES:
        print(role,*[(d[role]['legal']['earned'],d[role]['robust']['earned'],d[role]['early'],d[role]['changed'],
              d[role]['retention']['added'],d[role]['retention']['lost']) for d in out['original'].values()],
              round(sum(d[role]['legal'] for d in out['average'].values()),3))
