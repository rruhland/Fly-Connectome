"""CL518. Full information practice followed by selected-action credit."""
from pathlib import Path
from time import process_time
import numpy as np
from . import rebound_authority as job
from .rebound_authority import digest,worker

ROOT = Path('artifacts/cl518_rebound_choice')
N = 1+job.COUNT
ROLES = ('original','online','frozen','cold','reset','cue','global','retrospective','teacher')


def feature(f,g,role):
    if role=='global':
        return np.ones(1)
    a = (np.asarray(f)-[0.,1.,.45,0.,-3.,0.])/[.30,.18,.12,.7,1.,1.6]
    d = (np.asarray(g)-f)/[.02,.04,.016,.3,.35,.5]
    z = a if role=='cue' else np.r_[a,d]
    return np.r_[1.,np.clip(z,-3.,3.)/np.sqrt(len(z))]


class Memory:
    def __init__(self,size):
        self.inv = np.broadcast_to(np.eye(size),(N,size,size)).copy()
        self.coef = np.zeros((N,size))

    def read(self,x):
        return int(np.argmax(self.coef@x))

    def learn(self,x,ids,y):
        w = self.inv[ids]@x
        gain = w/(1.+w@x)[:,None]
        self.coef[ids] += gain*(np.asarray(y)-.5-self.coef[ids]@x)[:,None]
        self.inv[ids] -= gain[:,:,None]*w[:,None,:]


def run(rows,role):
    def get(r):
        return feature(r['cue'],r['forecast'],role)
    def warm():
        m = Memory(len(get(rows[0])))
        if role!='cold':
            for r in rows:
                if r['game']<12:
                    m.learn(get(r),np.arange(N),r['legal'][:N])
        return m
    model = warm()
    scores = []
    for r in rows:
        if r['game']<12:
            continue
        if role=='reset' and r['leg']==0:
            model = warm()
        x = get(r)
        action = {'original':0,'retrospective':15}.get(role,model.read(x))
        y = r['legal'][action]
        scores.append(dict(game=r['game'],leg=r['leg'],action=action,legal=y,stable=r['stable'][action]))
        if role=='teacher':
            model.learn(x,np.arange(N),r['legal'][:N])
        elif role not in ('original','retrospective','frozen'):
            model.learn(x,[action],[y])
    return scores


def report():
    start = process_time()
    f = job.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(job.__file__),f}
    data = worker._read(f)
    assert data['advance'] and all(digest(k)==v for k,v in data['pins'].items())
    rows = sorted(data['rows'],key=lambda r:(r['game'],r['leg']))
    lookup = {}
    for slot in range(4):
        for game,p,save in job.cuts.points(slot,files):
            for t,(j,r) in save.items():
                if t==r['tick']:
                    assert (game,j) not in lookup
                    lookup[game,j] = (r,p)
    for r in rows:
        decision,p = lookup.pop((r['game'],r['leg']))
        r['cue'] = decision['choice']['f']
        t = decision['tick']
        k,g = job.reversal(v[1] for v in p['obs'][t:t+r['trigger']+1])
        assert k==r['trigger'] and g.tolist()==r['forecast']
    assert not lookup and len(rows)==93
    scores = {role:run(rows,role) for role in ROLES}
    summary = {}
    for role,tape in scores.items():
        pairs = list(zip(tape,scores['original'],strict=True))
        gains = [sum(int(u['legal'])-int(v['legal']) for u,v in zip(scores['online'],tape)
                     if u['game']==i) for i in range(12,24)]
        summary[role] = dict(n=len(tape),legal=sum(r['legal'] for r in tape),stable=sum(r['stable'] for r in tape),
            saves=sum(a['legal'] and not b['legal'] for a,b in pairs),
            losses=sum(b['legal'] and not a['legal'] for a,b in pairs),
            changes=sum(bool(u['action']) for u in tape),online_gain=gains,without_best=sum(gains)-max(gains))
        print(role,summary[role])
    a,b = summary['online'],summary['original']
    passed = a['legal']>=b['legal']+2 and a['stable']>=b['stable'] and all(
        a['legal']>summary[k]['legal'] for k in ('global','cue'))
    learn = all(summary[k]['without_best']>0 for k in ('frozen','cold','reset'))
    result = dict(scores=scores,summary=summary,advance=passed,continual=learn,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',result)
    print(passed,learn,result['cpu'])


if __name__=='__main__':
    report()
