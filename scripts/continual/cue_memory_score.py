"""CL155. Deterministic prequential comparisons on CL154's archived choices."""
from pathlib import Path
from time import process_time
import numpy as np
from . import cue_memory as agent,stroke_choices_score as trials
from .stroke_choices import _read,_write,digest

ROOT = Path('artifacts/cl155_cue_memory')
MODES = ('fixed','nearest','frozen','online','win','loss','reset','cold',
         'explore_cold','explore_frozen','explore_online')


def table(d,g):
    i, = np.where(d['group']==g)
    a = np.concatenate((d['outcome'][i],d['outcome'][i,d['fixed'][i]][:,None]),axis=1)
    return d['estimate'][i],a[:,:,0],a.all(2),d['launch'][i]


def diff(y,b):
    return dict(won=int(y.sum()),gain=int((y&~b).sum()),loss=int((b&~y).sum()),
                kept=int((b&y).sum()),first5=int(y[:5].sum()),later=int(y[5:].sum()))


def run(train,test,role,forced):
    f,y,stable,launch = test
    name = role.removeprefix('explore_')
    m = agent.Memory([],[]) if name=='cold' else agent.Memory(*train[:2])
    def pick(z):
        return agent.RULE if name=='fixed' else m.predict(z,name=='nearest')
    def retest():
        return np.array([row[pick(z)] for z,row in zip(*train[:2])],dtype=bool)
    def choose(i):
        return int(forced[i]) if role!=name and forced[i]>=0 else pick(f[i])
    before = retest()
    a = []
    effects = {k:dict(n=0,changed=0,gain=0,loss=0) for k in ('win','loss')}
    for i,z in enumerate(f):
        if name=='reset' and i and launch[i]!=launch[i-1]:
            m.reset()
        u = choose(i)
        a.append(u)
        credit = bool(y[i,u])
        signal = 'win' if credit else 'loss'
        if name not in ('cold','reset','online',signal):
            continue
        probe = i+1<len(f) and not (name=='reset' and launch[i]!=launch[i+1])
        if probe:
            assert not np.array_equal(z,f[i+1])
            skipped = choose(i+1)
        m.write(z,u,credit)
        if probe:
            actual = choose(i+1)
            r = effects[signal]
            r['n'] += 1
            r['changed'] += int(actual!=skipped)
            delta = int(y[i+1,actual])-int(y[i+1,skipped])
            r['gain'] += int(delta>0)
            r['loss'] += int(delta<0)
    idx = np.arange(len(a)),a
    after = retest()
    return dict(action=a,nominal=diff(y[idx],y[:,-1]),stable=diff(stable[idx],stable[:,-1]),
                practice_before=int(before.sum()),retention=diff(after,before),effects=effects)


def report():
    start = process_time()
    path = trials.ROOT/'results.json'
    assert all(digest(f)==h for f,h in _read(path)['pins'].items())
    d,_,_ = trials.load()
    groups = []
    for g in (0,1):
        train,test = table(d,1-g),table(d,g)
        assert set(train[3]).isdisjoint(test[3])
        forced = np.full(len(test[0]),-1)
        forced[::8] = np.random.default_rng(155+g).integers(9,size=len(forced[::8]))
        roles = {k:run(train,test,k,forced) for k in MODES}
        y = test[1]
        for r in roles.values():
            r['vs_frozen'] = diff(y[np.arange(len(y)),r['action']],y[np.arange(len(y)),roles['frozen']['action']])
        groups.append(roles)
    def net(r):
        return r['gain']-r['loss']
    online = [r['online'] for r in groups]
    usable = all(net(r['nominal'])>=2 and net(r['stable'])>=0 for r in online)
    writes = (all(net(r['vs_frozen'])>0 for r in online) and sum(net(r['retention']) for r in online)>=0
              and all(sum(net(r['effects'][s]) for r in online)>0 for s in ('win','loss')))
    files = [path,ROOT/'PROTOCOL.md',Path(agent.__file__),Path(__file__)]
    return dict(groups=groups,usable=usable,writes=writes,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['usable'],out['writes'],out['cpu'])
    for g in out['groups']:
        for k,r in g.items():
            print(k,*r['nominal'].values(),r['stable']['won'],r['practice_before'],r['retention']['won'])
        print(g['online']['effects'])
