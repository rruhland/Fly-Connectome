"""CL160. Audit measured error, causal decisions and scoring separately."""
from copy import deepcopy
from pathlib import Path
from time import process_time
import numpy as np
from . import gap_forecast as policy,signed_gap_score as source
from .signed_gap import ROOT as PRIOR,_read,_write,digest

ROOT = Path('artifacts/cl160_gap_forecast')
ROLES = ('zero','height','last','nearest','body','both','legal','fault','binary','trigger','diagnostic',
         'online','cold','reset','wins','losses')
STEPS = (0,8,24,48,103)


def record(d,i):
    return tuple(d[k][i] for k in ('cue','estimate','onset','at_cue'))


def gap(d,i):
    return d['observation'][i,[1,3]]


def train(d,kind,stop=103):
    p = policy.Player(kind)
    if kind in ('zero','trigger','diagnostic','cold'):
        return p
    for i in range(stop):
        won = d['outcome'][i,0,0]
        if kind=='legal' and not won or kind=='fault' and won:
            continue
        p.learn(*record(d,i)[1:],gap(d,i),0)
    return p


def action(p,inputs,role,realized=None):
    cue,estimate,onset,q = inputs
    if role in ('trigger','diagnostic'):
        z = np.array([estimate[1],onset[1]])>1.20 if role=='trigger' else np.repeat(realized[1]>.096,2)
        u,v = [policy.movement(f,float(b)) for f,b in zip((cue,onset),z)]
        return 3*u+v,None
    u,g = p.prepare(cue,estimate,q)
    v,h = p.strike(onset,q)
    return 3*u+v,np.stack([g,h])


def assess(y,b):
    return dict(won=int(y.sum()),first5=int(y[:5].sum()),gain=int((y&~b).sum()),lost=int((~y&b).sum()),
                held=int((y&b).sum()))


def practice_probe(p,d):
    return np.array([d['outcome'][i,action(p,record(d,i),'both')[0],0] for i in range(len(d['index']))])


def trial(train_data,d,role,stop=103):
    p = train(train_data,role,stop)
    updates = role in ('online','cold','reset','wins','losses')
    if updates:
        prior = deepcopy(p)
        before = practice_probe(p,train_data)
    n = len(d['index'])
    a = np.empty(n,int)
    pred = np.full((n,2,2),np.nan)
    effects = {s:dict(n=0,probe=0,change=0,gain=0,lost=0) for s in ('win','loss')}
    for i in range(n):
        if role=='reset' and i and d['launch'][i]!=d['launch'][i-1]:
            p = deepcopy(prior)
        a[i],g = action(p,record(d,i),role,gap(d,i) if role=='diagnostic' else None)
        if g is not None:
            pred[i] = g
        if a[i] or not updates:
            continue
        earned = d['outcome'][i,a[i],0]
        if role=='wins' and not earned or role=='losses' and earned:
            continue
        r = effects['win' if earned else 'loss']
        r['n'] += 1
        probe = i+1<n and not (role=='reset' and d['launch'][i+1]!=d['launch'][i])
        if probe:
            skipped = action(p,record(d,i+1),role)[0]
        p.learn(*record(d,i)[1:],gap(d,i),a[i])
        if probe:
            updated = action(p,record(d,i+1),role)[0]
            y = d['outcome'][i+1,:,0]
            r['probe'] += 1
            r['change'] += int(skipped!=updated)
            r['gain'] += int(y[updated] and not y[skipped])
            r['lost'] += int(y[skipped] and not y[updated])
    fixed = d['fixed']
    if role=='zero':
        np.testing.assert_array_equal(a,fixed)
    i = np.arange(n)
    y,b = d['outcome'][i,a],d['outcome'][i,fixed]
    summary = dict(legal=assess(y[:,0],b[:,0]),stable=assess(y.all(1),b.all(1)),
                   changed=int((fixed!=a).sum()),actions=a.tolist(),effects=effects)
    if updates:
        summary['retention'] = assess(practice_probe(p,train_data),before)
    if np.isfinite(pred).all():
        actual = d['observation'][:,[1,3]]
        miss = (d['approach'][:,0,18]==0)&(actual[:,1]>0)
        for j,k in enumerate(('early','late')):
            high = pred[:,j,1]>policy.RADIUS
            e = np.linalg.norm(pred[:,j]-actual,axis=1)*1000
            summary[k] = dict(mm=np.percentile(e,[50,90]).tolist(),high=int(miss.sum()),
                              detected=int((high&miss).sum()),false=int((high&~miss).sum()))
    return summary,pred


def report():
    t = process_time()
    (practice,d),_,files = source.load()
    path = PRIOR/'results.json'
    assert all(digest(k)==h for k,h in _read(path)['pins'].items())
    files.extend([path,ROOT/'PROTOCOL.md',Path(__file__),Path(policy.__file__),Path(source.__file__)])
    groups,preds = [],[]
    for g in (0,1):
        test = {k:v[d['group']==g] for k,v in d.items()}
        rows = {role:trial(practice,test,role) for role in ROLES}
        r = {k:v[0] for k,v in rows.items()}
        preds.append(np.stack([v[1] for v in rows.values()]))
        curve = [trial(practice,test,'both',n)[0]['legal']['won'] for n in STEPS]
        def passed(x):
            return x['legal']['gain']>x['legal']['lost'] and x['stable']['gain']>=x['stable']['lost']
        good = all(r['both']['late']['mm'][0]<r[k]['late']['mm'][0] for k in ('height','nearest'))
        groups.append(dict(roles=r,curve=curve,accuracy=good,policy=passed(r['both']),online=passed(r['online'])))
    def online(g):
        a,b = g['roles']['online'],g['roles']['both']
        return a['legal']['won']>b['legal']['won'] and a['retention']['lost']<=a['retention']['gain']
    def benefit(g,s):
        r = g['roles']['online']['effects'][s]
        return r['gain']-r['lost']
    writes = all(map(online,groups)) and all(sum(benefit(g,s) for g in groups)>0 for s in ('win','loss'))
    path = ROOT/'predictions.npz'
    np.savez_compressed(path,predictions=np.concatenate(preds,axis=1))
    files.append(path)
    return dict(groups=groups,roles=ROLES,steps=STEPS,writes=writes,cpu=process_time()-t,
                passed=all(g['accuracy'] and g['policy'] for g in groups),
                pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['writes'],r['cpu'])
    for g in r['groups']:
        print(g['curve'],g['accuracy'],g['policy'])
        for k,y in g['roles'].items():
            print(k,*y['legal'].values(),y['stable']['won'],y['changed'],*[round(y[m]['mm'][0],1) for m in ('early','late') if m in y])
        for k in ('early','late','effects','retention'):
            print(k,g['roles']['online'][k])
