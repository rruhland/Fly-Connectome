"""CL128. One observation after each selected action, including practice."""
from pathlib import Path
import numpy as np
from . import half_table as job
from .half_table import ROOT,MOVES,digest,_read,_write

ROLES = ('shared','independent','cold','reset','frozen','legal','illegal')
METRICS = ('legal','target','paired_target','gained','lost','legal_gained','legal_lost')
PRACTICE = np.arange(61,148)


def load():
    files = {Path(__file__)}
    cpu = 0.
    rows = []
    for slot in range(4):
        f = ROOT/f'trial-{slot}.json'
        files.add(f)
        meta = _read(f)
        assert all(digest(k)==v for k,v in meta['pins'].items())
        cpu += meta['cpu']
        with np.load(f.with_suffix('.npz')) as d:
            rows.append(dict(d))
    order = np.argsort(np.concatenate([r['index'] for r in rows]))
    d = {k:np.concatenate([r[k] for r in rows])[order] for k in rows[0]}
    np.testing.assert_array_equal(d['index'],np.arange(203))
    assert np.all(np.isin(d['sides'],[-1,0,1]))
    legal = d['sides']!=0
    assert np.all((d['sides'][legal]>0)==(d['landing'][:,:,:,0][legal]>=0))
    return d,cpu,files


class Memory:
    def __init__(self,role):
        self.role = role
        self.count = np.ones((2,len(MOVES),3),int)

    def bank(self,goal):
        return self.count[int(self.role=='independent' and goal>0)]

    def observe(self,goal,index,legal,target,practice):
        assert legal or not target
        if self.role in ('cold','reset') and practice or self.role=='frozen' and not practice:
            return
        if self.role=='legal' and not legal or self.role=='illegal' and legal:
            return
        outcome = (goal if target else -goal) if legal else 0
        self.bank(goal)[index,outcome] += 1

    def choose(self,goal):
        values = self.bank(goal)
        return int(np.argmax((2*values[:,goal]+values[:,-goal])/values.sum(1)))


def schedule(launch):
    order = list(dict.fromkeys(launch))
    ids = np.array([order.index(k) for k in launch])
    assert np.all(np.diff(ids)>=0)
    size = round(len(order)/4)
    return np.searchsorted([size,len(order)-size],ids,side='right')


def play(role,prior,practice,first,goals,read):
    brain = Memory(role)
    for i,j in enumerate(practice):
        y = prior[i,j]
        brain.observe(first,j,y!=0,y==first,True)
    actions = []
    for i,goal in enumerate(goals):
        if role=='reset' and i and goals[i-1]!=goal:
            brain = Memory(role)
        j = brain.choose(goal)
        y = read(i,j)
        brain.observe(goal,j,y!=0,y==goal,False)
        actions.append(j)
    return actions


def grade(index,y,goals,block):
    choices = np.atleast_2d(index)
    ii = np.arange(len(goals))
    sides = y.transpose(0,2,1)[ii,choices]
    legal = sides[:,:,0]!=0
    target = sides[:,:,0]==goals
    base = y[:,0,0]
    scores = np.stack((legal,target,(sides==goals[None,:,None]).all(2),
        target&(base!=goals),~target&(base==goals),legal&(base==0),~legal&(base!=0)),axis=-1)
    def section(ids):
        return dict(zip(METRICS,scores[:,ids].sum(1).mean(0).tolist()))
    stages = []
    for i in range(3):
        ids = ii[block==i]
        stages.append(dict(first=section(ids[:1]),five=section(ids[:5]),total=section(ids)))
    return dict(all=section(ii),stages=stages,actions=choices.tolist())


def evaluate(d,ids,plans,first):
    y = d['sides'][ids]
    block = schedule(d['launch'][ids])
    goals = np.where(block==1,first,-first)
    prior = d['sides'][PRACTICE,0]
    methods = {}
    for role in ROLES:
        choices = [play(role,prior,plan,first,goals,lambda i,j:y[i,0,j]) for plan in plans]
        methods[role] = grade(choices,y,goals,block)
    for j,k in enumerate(MOVES):
        methods[str(k)] = grade(np.full(len(ids),j),y,goals,block)
    hit = y[:,0]==goals[:,None]
    fixed = np.zeros(len(ids),int)
    for sign in (-1,1):
        take = goals==sign
        fixed[take] = hit[take].sum(0).argmax()
    methods['fixed_goal'] = grade(fixed,y,goals,block)
    methods['oracle'] = grade(hit.argmax(1),y,goals,block)
    return dict(methods=methods,block=block.tolist(),goals=goals.tolist())


def panel(d,ids,plans):
    orders = [evaluate(d,ids,plans,s) for s in (-1,1)]
    def means(role,stage=None):
        values = [v['methods'][role] for v in orders]
        entries = [x['all'] if stage is None else x['stages'][stage]['total'] for x in values]
        return {k:float(np.mean([v[k] for v in entries])) for k in METRICS}
    total = {k:means(k) for k in orders[0]['methods']}
    def delta(role,stage=None,key='target'):
        return means('shared',stage)[key]-means(role,stage)[key]
    reuse = all(delta(k,0)>=1 for k in ('independent','cold'))
    update = all(delta(k)>=2 for k in ('frozen','cold','legal','illegal')) and delta('frozen',key='legal')>=0
    room = total['oracle']['target']-total['fixed_goal']['target']>=4
    live = delta('0')>=4 and delta('0',key='legal')>=-1 and delta('0',1)>=0 and delta('fixed_goal')>0
    return dict(orders=orders,total=total,opening={k:means(k,0) for k in total},
                reuse=reuse,update=update,room=room,live=live)


def report():
    d,cpu,files = load()
    rng = np.random.default_rng(128)
    plans = [rng.permutation(np.arange(len(PRACTICE))%len(MOVES)) for _ in range(32)]
    groups = dict(later=np.arange(148,203),rapid=np.arange(61))
    assert len(set(d['launch']))==sum(len(set(d['launch'][ids])) for ids in [PRACTICE,*groups.values()])
    panels = {k:panel(d,ids,plans) for k,ids in groups.items()}
    gates = {k:all(v[k] for v in panels.values()) for k in ('reuse','update','room','live')}
    return dict(panels=panels,gates=gates,plans=np.array(plans).tolist(),trials=d['sides'].size,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['gates'],out['cpu'],out['trials'])
    for k,v in out['panels'].items():
        print(k,v['reuse'],v['update'],v['room'],v['live'])
        for role,r in v['total'].items():
            print(role,*[round(n,2) for n in r.values()],v['opening'][role]['target'])
