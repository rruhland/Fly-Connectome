"""CL062. Share estimates of action value across wrist views of familiar and novel tools."""
from itertools import permutations
from pathlib import Path
from time import process_time
import numpy as np

from . import visual_recall as v
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl062_unseen_tool')
PLAN = ROOT/'PROTOCOL.md'
FIXED = v.e.FIXED
ROLES = ('carry','frozen','cold','reset','wins','faults','greedy','separate',
         'wrong','kernel','identity','cycle',*FIXED)
STEPS = np.array([0.,1.,-1.])


class Values:
    def __init__(self,center,interact=True):
        self.center = center
        self.interact = interact
        self.A = np.eye(6)
        self.b = np.zeros(6)

    def inputs(self,angle):
        x = float(np.clip((angle-self.center)/.05,-3.,3.))
        a = STEPS
        return np.column_stack((np.ones(3),np.full(3,x),a,np.full(3,x*x),a*a,a*x*self.interact))

    def pick(self,angle,explore=False):
        z = self.inputs(angle)
        q = z@np.linalg.solve(self.A,self.b)
        if explore:
            q += .5*np.sqrt((z*np.linalg.solve(self.A,z.T).T).sum(1))
        return int(q.argmax())

    def update(self,angle,action,award):
        z = self.inputs(angle)[action]
        self.A += np.outer(z,z)
        self.b += z*(float(award)-.5)

    def copy(self):
        obj = Values(self.center,self.interact)
        obj.A[:] = self.A
        obj.b[:] = self.b
        return obj


def train(history,interact=True):
    model = Values(history[:,0].mean(),interact)
    for x,k,y in history:
        model.update(x,int(k),y)
    return model


def play(prior,angles,awards,launch,role):
    model = Values(angles[0]) if role=='cold' else prior.copy()
    chosen = []
    age = 0
    for j,key in enumerate(launch):
        if role=='reset' and j and key!=launch[j-1]:
            model = prior.copy()
            age = 0
        x = angles[j]
        act = model.pick(x,age<6 and role not in ('frozen','greedy'))
        chosen.append(act)
        age += 1
        win = bool(awards[j,act])
        if role=='frozen' or (role=='wins' and not win) or (role=='faults' and win):
            continue
        model.update(x,act,win)
    return np.array(chosen),model


def known(history,practice_ids,settings,awards):
    """Diagnostic comparator given true tool IDs."""
    counts = np.ones((3,3,2))
    for s,(_,act,y) in zip(practice_ids,history,strict=True):
        counts[s,int(act),int(y)] += 1
    actions = []
    for j,s in enumerate(settings):
        k = int(np.argmax(counts[s,:,1]/counts[s].sum(1)))
        actions.append(k)
        counts[s,k,int(awards[j,k])] += 1
    return np.array(actions)


def schedule(ids):
    launches = list(dict.fromkeys(ids))
    ix = np.array([launches.index(i) for i in ids])
    assert np.all(np.diff(ix)>=0)
    return np.searchsorted(np.arange(1,4)*len(launches)//4,ix,side='right')


def probe(before,after,angles,stable):
    def check(model):
        return np.array([award[model.pick(x)] for x,award in zip(angles,stable,strict=True)])
    a,b = check(before),check(after)
    return dict(before=int(a.sum()),after=int(b.sum()),gained=int((b&~a).sum()),lost=int((a&~b).sum()))


def marks(y,z,baseline,blocks):
    new = blocks%2==0
    return dict(legal=int(y.sum()),stable=int(z.sum()),new=int(z[new].sum()),new_legal=int(y[new].sum()),
        first=int(z[0]),five=int(z[new][:5].sum()),familiar=int(z[~new].sum()),
        gained=int((z&~baseline).sum()),lost=int((~z&baseline).sum()),
        **{f'visit{i}':int(z[blocks==i].sum()) for i in range(4)})


def run(angles,win,stable,launch,ix,other,aim,new,familiar):
    train_ids = [i for i in range(3) if i!=new]
    hist = np.array([[angles[i,j,0],k,float(win[i,j,k])] for j in train_ids
                     for i in range(61,148) for k in [(i-61)%3]])
    prior = train(hist)
    launches = launch[ix]
    blocks = schedule(launches)
    settings = np.where(blocks%2==0,new,familiar)
    t = np.arange(len(blocks))
    feedback = win[ix][t,settings]
    paired = stable[ix][t,settings]
    images = angles[ix,:,aim]
    decisions = {}
    for role in ROLES:
        x = images[t,(settings+int(role=='wrong'))%3]
        if role=='kernel':
            acts = v.play(hist,x,feedback,launches,'carry')
        elif role=='identity':
            acts = known(hist,np.repeat(train_ids,87),settings,feedback)
        elif role=='cycle':
            acts = []
            k = 0
            for j in t:
                acts.append(k)
                if not feedback[j,k]:
                    k = (k+1)%3
            acts = np.array(acts)
        elif role in FIXED:
            acts = np.full_like(t,FIXED.index(role))
        else:
            init = train(hist,False) if role=='separate' else prior
            acts,model = play(init,x,feedback,launches,role)
            if role=='carry':
                retention = probe(prior,model,angles[other,familiar,aim],stable[other,familiar])
        decisions[role] = acts
    anchor = paired[t,decisions['frozen']]
    rows = {}
    for role,acts in decisions.items():
        y,z = feedback[t,acts],paired[t,acts]
        rows[role] = dict(score=marks(y,z,anchor,blocks),actions=acts.tolist(),paid=y.tolist(),
                          paired=z.tolist(),counts=np.bincount(acts,minlength=3).tolist())
    return dict(new=new,familiar=familiar,retention=retention,blocks=blocks.tolist(),rows=rows)


def totals(games):
    def scores(role):
        return {k:sum(g['rows'][role]['score'][k] for g in games) for k in games[0]['rows'][role]['score']}
    results = {role:scores(role) for role in ROLES}
    retained = {k:sum(g['retention'][k] for g in games) for k in games[0]['retention']}
    return dict(results=results,retention=retained)


def test_panel(summary):
    d = summary['results']
    r = summary['retention']
    keep = r['after']>=r['before']
    warm = keep and d['carry']['five']>d['cold']['five'] and all(
           d['carry']['new']>d[k]['new'] for k in ('cold','kernel','cycle','identity',*FIXED))
    online = keep and d['carry']['new_legal']>d['frozen']['new_legal'] and all(
           d['carry']['new']>d[k]['new'] for k in ('frozen','reset','wins','faults'))
    return dict(warm=warm,online=online)


def report():
    x,_ = v.load()
    x = x[:,:,:,0]
    assert np.isfinite(x).all()
    win,stable,_ = v.e.src.load()
    meta = v.e.base.ROOT/'cases.json'
    records = _read(meta)['rows']
    launches = np.array([r['launch'] for r in records])
    subsets = [set(launches[ix]) for ix in (*v.e.PARTS.values(),slice(61,148))]
    assert all(not a&b for a,b in permutations(subsets,2))
    data = {}
    for aim in range(2):
        seen = {}
        for name,ix in v.e.PARTS.items():
            other = v.e.PARTS['rapid' if name=='primary' else 'primary']
            games = [run(x,win,stable,launches,ix,other,aim,n,f) for n,f in permutations(range(3),2)]
            aggregate = totals(games)
            seen[name] = dict(all=aggregate,center=totals([g for g in games if g['new']==0]),
                        extremes=totals([g for g in games if g['new']!=0]),games=games,criteria=test_panel(aggregate))
        data[('ordinary','shift')[aim]] = seen
    files = [PLAN,v.ROOT/'results.json',v.e.src.ROOT/'results.json',meta,Path(__file__),Path(v.__file__)]
    return dict(data=data,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    for aim,p in d['data'].items():
        for panel,z in p.items():
            print(aim,panel,z['criteria'],z['all']['retention'])
            print('carry',z['all']['results']['carry'])
            print('new',[(k,r['new']) for k,r in z['all']['results'].items()])
            print('center, extremes, cold first five',z['center']['results']['carry']['new'],
                  z['extremes']['results']['carry']['new'],z['all']['results']['cold']['five'])
    print(process_time()-start)
