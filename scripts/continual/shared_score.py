"""CL193. Prequential panels, isolated updates, action controls and block shuffles."""
from pathlib import Path
from time import process_time
import numpy as np
from . import shared_outcomes as agent, choice_limits as data, cue_memory
from .choice_limits import loader,motor,_read,_write,digest

ROOT = Path('artifacts/cl193_shared_outcomes')
MODES = ('mixed','frozen','diagonal','full','wins','faults','reset','cold')


def load():
    d,b,_,files = loader.load(motor)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(agent.__file__),Path(cue_memory.__file__),Path(data.__file__)])
    y = np.concatenate([b['outcome'],d['outcome'][:,[1,2,-1]]],axis=1)
    prior = d['panel']==0
    bank = agent.practice(b['estimate'][prior],y[prior,:,0],d['launch'][prior])
    groups = []
    for g in (0,1):
        ix = np.flatnonzero(~prior&(b['group']==g))
        assert not set(d['launch'][ix])&set(d['launch'][prior])
        groups.append((np.stack([agent.key(v) for v in b['estimate'][ix]]),y[ix],d['launch'][ix]))
    assert not set(groups[0][2])&set(groups[1][2])
    return bank,groups,files


def play(bank,x,y,launch,mode,audit=True):
    model = agent.Player(bank,mode)
    actions,probs = [],[]
    impact = {k:[0,0,0,0] for k in ('win','fault')}
    for i,f in enumerate(x):
        if mode=='reset' and i and launch[i]!=launch[i-1]:
            model.reset()
        p = model.predict(f[None])[0]
        a = len(p)-1 if mode=='mixed' else int(agent.choose(p))
        won = y[i,a,0]
        actions.append(a)
        probs.append(p)
        if mode=='mixed':
            continue
        probe = audit and i+1<len(x) and not (mode=='reset' and launch[i+1]!=launch[i])
        if probe:
            before = int(agent.choose(model.predict(x[i+1:i+2]))[0])
        model.update(f,a,won,p[a])
        if probe:
            after = int(agent.choose(model.predict(x[i+1:i+2]))[0])
            z = impact['win' if won else 'fault']
            delta = int(y[i+1,after,0])-int(y[i+1,before,0])
            z[0] += 1
            z[1] += int(after!=before)
            z[2] += int(delta>0)
            z[3] += int(delta<0)
    retried = agent.choose(model.predict(bank[0])) if audit else None
    if mode=='mixed' and audit:
        retried[:] = y.shape[1]-1
    return np.array(actions),np.array(probs),retried,impact


def compare(y,ref):
    return dict(n=int(y.sum()),gain=int((y&~ref).sum()),loss=int((ref&~y).sum()))


def brier(p,y,previous,indices):
    err = (np.clip(p[indices],0,1)-y[indices,:,0])**2
    return float(err[np.arange(err.shape[1])!=previous[indices-1,None]].mean())


def panel(bank,x,y,launch,rng):
    idx = np.arange(len(y))
    change = np.flatnonzero(launch[1:]!=launch[:-1])+1
    actions,base,retry,_ = play(bank,x,y,launch,'frozen')
    ref = y[idx,actions]
    train = bank[1]
    roles = {}
    for mode in MODES:
        a,p,t,impact = play(bank,x,y,launch,mode)
        actual = y[idx,a]
        roles[mode] = dict(action=a.tolist(),changes=int((actions!=a).sum()),early=int(actual[:5,0].sum()),
                     nominal=compare(actual[:,0],ref[:,0]),stable=compare(actual.all(1),ref.all(1)),
                     retention=compare(train[np.arange(len(t)),t],train[np.arange(len(t)),retry]),
                     impact=impact)
        if mode in ('frozen','full','diagonal','cold'):
            roles[mode]['brier'] = brier(p,y,a,change)
            roles[mode]['common_exclusion'] = brier(p,y,actions,change)
    isolated = {}
    for mode in ('frozen','full','diagonal'):
        p = base.copy()
        for i in change:
            model = agent.Player(bank,mode)
            a = actions[i-1]
            model.update(x[i-1],a,y[i-1,a,0],base[i-1,a])
            p[i] = model.predict(x[i:i+1])[0]
        isolated[mode] = brier(p,y,actions,change)
    blocks = np.split(idx,change)
    assert len(blocks)==len(np.unique(launch))
    draws = []
    for _ in range(128):
        order = np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])
        a = play(bank,x[order],y[order],launch[order],'full',False)[0]
        draws.append(int(y[order,a,0].sum()))
    return dict(n=len(x),launches=len(blocks),roles=roles,isolated=isolated,shuffled=draws,
                quantiles=np.percentile(draws,[10,50,90]).tolist())


def report():
    bank,groups,files = load()
    rng = np.random.default_rng(193)
    start = process_time()
    panels = [panel(bank,*g,rng) for g in groups]
    scores = [r['roles'] for r in panels]
    def won(p,k):
        return p[k]['nominal']['n']
    gate = all(won(p,'full')>max(won(p,'diagonal'),won(p,'frozen')) and
               p['full']['stable']['n']>=p['frozen']['stable']['n'] for p in scores)
    gate &= all(sum(won(p,'full')-won(p,k) for p in scores)>0 for k in ('wins','faults'))
    return dict(panels=panels,passed=gate,shared=float(np.trace(bank[3])/np.trace(bank[2])),
                order=all(won(r['roles'],'full')>r['quantiles'][1] for r in panels),
                cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['order'],r['cpu'],r['shared'])
    for p in r['panels']:
        print(p['launches'],p['isolated'],p['quantiles'])
        for k,v in p['roles'].items():
            print(k,v['nominal'],v['stable']['n'],v['early'],v['retention']['n'],v.get('brier'),v['impact'] if k=='full' else '')
