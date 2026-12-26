"""CL1629. Compare frozen action values under independently updated movements."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import early_credit as fit
from .early_credit import ROOT, NEW, job, run, train, ref, src, law, fork, trial

ARMS = (*job.SCREEN,*NEW)
COMPARE = dict(reset='base_reset',fixed='base_fixed',recent='base_recent')
MODES = ('base','full','vision','wrong','pooled',*COMPARE,*COMPARE.values())


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def route(play,p,e,t,st,how):
    """The decision uses a prefix ending at the current encoder reading."""
    if t is None or e['frames'][t]['choice']['ratio']>=.75:
        return None
    lo = e['r']['start']
    cut = lo+t
    sub = dict(e,stop=cut,tape=e['tape'][:cut+1])
    u,q = play(p,sub,e['x'][None,:t],st.copy(),learning=how,detail=True)
    return fit.inputs(e['frames'][:t+1],e['origin'],u[0,lo-2:cut,1:4],q[0,lo:cut+1])


def move(play,p,e,t,st,prior,forests,mode):
    if mode in ('reset','base_reset'):
        st[:]=prior
    how = 'fixed' if mode in ('fixed','base_fixed') else 'carry'
    x = e['x'].copy()
    key = 'full' if mode in COMPARE else mode
    features = None if key.startswith('base') else route(play,p,e,t,st,how)
    action,estimate = 0,0.
    if features is not None:
        values = fit.predict(forests[key],features)
        action = int(values.argmax())
        estimate = float(values[action])
        job.pulse(x,t,action)
    u,q = play(p,e,x[None],st,learning=how,detail=True)
    lo = e['r']['start']
    if features is not None:
        again = fit.inputs(e['frames'][:t+1],e['origin'],u[0,lo-2:lo+t,1:4],q[0,lo:lo+t+1])
        np.testing.assert_array_equal(again,features)
    if mode in ('recent','base_recent') and lo is not None:
        du = np.diff(u[0,lo-1:,1:4],axis=0)*run.STEP
        st[0],_ = trial.observe(prior[0],q[0,lo:,6:],du)
    if how=='fixed':
        np.testing.assert_array_equal(st,prior)
    return u[0],dict(action=action,estimate=estimate,
                     inputs=None if features is None else features.tolist())


def counterfactual(play,sim,p,e,t,st,forests):
    """Evaluator only. Calls on an unmodified base history, never teaching later moves."""
    features = route(play,p,e,t,st,'carry')
    x = job.contexts(e,[t,None,None])[:len(fit.ACTIONS)]
    u,_ = play(p,e,x,np.repeat(st,len(x),axis=0))
    job.check_commands(e,u)
    y = sim(p,u,e['setup'])
    n = run.fit.prev.count(y,e['deadline'])
    choices = {}
    for m,forest in forests.items():
        values = fit.predict(forest,features) if features is not None else np.zeros(len(x))
        choices[m] = values.tolist()
    return u[0],dict(choices=choices,scores=n.tolist(),effects=fit.effects(y,e['deadline']).tolist())


def episode(play,sim,history,arm,shape,forests,checks):
    prior = run.start(1)
    states = {m:prior.copy() for m in MODES}
    for e in history:
        r = e['r']
        if arm in NEW:
            p = fit.delayed(job.response(e,'desk',shape),NEW[arm])
        else:
            p = job.response(e,arm,shape)
        t = job.cue_times(e)[0]
        # Decide the real branches before any counterfactual scores exist.
        old = states['base'].copy()
        a = [move(play,p,e,t,states[m],prior,forests,m) for m in MODES]
        u = np.stack([v[0] for v in a])
        job.check_commands(e,u)
        y = sim(p,u,e['setup'])
        n = run.fit.prev.count(y,e['deadline'])
        base,probe = counterfactual(play,sim,p,e,t,old,forests)
        np.testing.assert_array_equal(base,u[0])
        assert probe['scores'][0]==n[0]
        if arm not in NEW:
            archived = checks[arm,e['panel'],r['seed']]
            np.testing.assert_array_equal(base[:,1:4],archived['base'])
            assert probe['scores']==archived['scores'][:len(fit.ACTIONS)]
        if r['offer']==0:
            for k in ('reset','recent'):
                np.testing.assert_array_equal(u[0],u[MODES.index(COMPARE[k])])
                np.testing.assert_array_equal(u[1],u[MODES.index(k)])
            for k,v in probe['choices'].items():
                assert int(np.argmax(v))==a[MODES.index(k)][1]['action']
        cache = {}
        table = {}
        for j,m in enumerate(MODES):
            tape,item = a[j]
            token = tape.tobytes()
            if token not in cache:
                cache[token] = None if r['start'] is None else run.audit.motion(p,tape,r['start'],e['stop'])
            item.update(hits=int(n[j]),pitch=tape[:,1:4].astype(int).tolist(),motion=cache[token],
                        contacts=y[j,y[j,:,3]>0,:4].tolist())
            table[m] = item
        yield dict(panel=e['panel'],group=r['group'],seed=r['seed'],arm=arm,offer=r['offer'],
                   start=r['start'],cue=t,stop=e['stop'],deadline=e['deadline'],table=table,probe=probe)


def stats(rows):
    out = {}
    groups = np.array([r['group'] for r in rows])
    first = np.array([not r['offer'] for r in rows])
    for m in MODES:
        items = [r['table'][m] for r in rows]
        refitems = [r['table'][COMPARE.get(m,'base')] for r in rows]
        n = np.array([v['hits'] for v in items])
        b = np.array([v['hits'] for v in refitems])
        d = n-b
        pair = (n>=2).astype(int)-(b>=2).astype(int)
        mot = [x['motion'] for x in items if x['motion']]
        out[m] = dict(**job.totals(n),first=int(n[first].sum()),actions=sum(v['action']!=0 for v in items),
             changed=sum(v['pitch']!=u['pitch'] for v,u in zip(items,refitems)),
             gains=int(d.clip(min=0).sum()),losses=int(-d.clip(max=0).sum()),
             won=[int(((n>=k)&(b<k)).sum()) for k in (1,2)],
             displaced=[int(((n<k)&(b>=k)).sum()) for k in (1,2)],
             omit=[[int(x[groups!=g].sum()) for x in (d,pair)] for g in range(4)],
             rapid=sum(x['measured']['rapid'] for x in mot),tail=max(x['hold_deg'] for x in mot),
             speed=float(np.median([x['measured']['speed'] for x in mot])),
             jerk=float(np.median([x['measured']['jerk_per_speed'] for x in mot])))
    n = np.array([r['probe']['scores'] for r in rows])
    opportunities = (n[:,0]<2)&(n.max(1)>=2)
    immediate = {}
    for m in rows[0]['probe']['choices']:
        values = np.array([r['probe']['choices'][m] for r in rows])
        a = values.argmax(1)
        z = n[np.arange(len(n)),a]
        hits = (n>=2)&opportunities[:,None]
        ranked = np.where(hits,values,-np.inf).max(1)
        immediate[m] = dict(**job.totals(z),actions=int((a>0).sum()),
            won=int((opportunities&(z>=2)).sum()),displaced=int(((n[:,0]>=2)&(z<2)).sum()),
            positive=int((ranked>0).sum()),
            below_zero=int(((ranked<0)&opportunities).sum()))
    return dict(offers=len(rows),active=sum(r['start'] is not None for r in rows),
                table=out,opportunities=int(opportunities.sum()),immediate=immediate)


def main():
    record = ROOT/'fit.json.gz'
    model = read(record)
    archive = job.ROOT/'bounds.json.gz'
    old = read(archive)
    files = [Path(k) for k in model['pins']]
    assert src.pins(files)==model['pins']
    files += [record,archive,Path(__file__)]
    checks = {(r['arm'],r['panel'],r['seed']):r for r in old['rows']}
    shape = np.array(json.loads((trial.shape.ROOT/'results.json').read_bytes())['fits']['shape'])
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for history in train.histories(files,True):
            for arm in ARMS:
                rows.extend(episode(play,sim,history,arm,shape,model['forests'],checks))
            print('screen',len(rows),ref.job.cpu(),flush=True)
    stats_by_arm = {}
    for name,arms in [('new',NEW),('previous',job.SCREEN),*[(a,[a]) for a in ARMS]]:
        result = stats([r for r in rows if r['arm'] in arms])
        stats_by_arm[name] = result
        print(name,[(v['hits'],v['reached'][1]) for v in result['table'].values()])
    job.write(ROOT/'results.json.gz',dict(stats=stats_by_arm,rows=rows,
              pins=src.pins(files),cpu=ref.job.cpu()))


if __name__=='__main__':
    main()
