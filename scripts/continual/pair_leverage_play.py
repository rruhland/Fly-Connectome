"""CL1622. Chronological play with a frozen table and public first-occurrence cues."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import pair_leverage as job
from .pair_leverage import ROOT, SCREEN, run, law, fork, ref, src, trial

MODES = ('base','full','ratio','constant','reverse','reset','fixed','base_reset','base_fixed',
         'recent','base_recent')
COMPARE = dict(reset='base_reset',fixed='base_fixed',recent='base_recent')


def read(name):
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def choose(table,key,times,frames,body,reverse=False):
    t = times[table['cue']]
    if t is None:
        return 0
    observed = [frames[t]['choice']['ratio'],body]
    return table['actions'][job.cell(key,observed,reverse)]


def route(play,e,p,state,mode,tables,times):
    """Use only past writes and the current encoder packet when choosing an action."""
    if mode.startswith('base'):
        return 0,None
    key = mode if mode in job.TABLES else 'full'
    t = times[tables[key]['cue']]
    if t is None:
        return 0,None
    body = None
    if key=='full':
        # The last row of this prefix reads feedback. No write from it is retained.
        cut = e['r']['start']+t
        sub = dict(e,stop=cut,tape=e['tape'][:cut+1])
        how = 'fixed' if mode=='fixed' else 'carry'
        _,log = play(p,sub,e['x'][None,:t],state.copy(),learning=how,detail=True)
        body = float(log[0,cut,3:6].mean())
    return choose(tables[key],key,times,e['frames'],body if body is not None else 0.,
                  mode=='reverse'),body


def advance(play,e,p,prior,state,mode,tables,times):
    if mode in ('reset','base_reset'):
        state[:] = prior
    action,body = route(play,e,p,state,mode,tables,times)
    x = e['x'].copy()
    cue = job.MENU[action][0]
    job.pulse(x,times[cue],action)
    how = 'fixed' if mode in ('fixed','base_fixed') else 'carry'
    tape,q = play(p,e,x[None],state,learning=how,detail=True)
    start = e['r']['start']
    if body is not None:
        t = times[tables['full']['cue']]
        assert body==float(q[0,start+t,3:6].mean())
    if mode in ('recent','base_recent') and start is not None:
        # Learn the next starting model independently on this movement alone.
        du = np.diff(tape[0,start-1:,1:4],axis=0)*run.STEP
        state[0],_ = trial.observe(prior[0],q[0,start:,6:],du)
    if how=='fixed':
        assert np.array_equal(state,prior)
    return tape[0],action,body


def episode(play,sim,items,tables,checks):
    prior = run.start(1)
    states = [prior.copy() for _ in MODES]
    for e,arm,p,times in items:
        r = e['r']
        refcase = next(checks)
        assert (arm,e['panel'],r['seed'])==(refcase['arm'],refcase['panel'],refcase['seed'])
        actions = [advance(play,e,p,prior,st,m,tables,times)
                   for st,m in zip(states,MODES,strict=True)]
        u = np.stack([a[0] for a in actions])
        job.check_commands(e,u)
        y = sim(p,u,e['setup'])
        scores = run.fit.prev.count(y,e['deadline'])
        np.testing.assert_array_equal(u[0,:,1:4],refcase['base'])
        assert scores[0]==refcase['scores'][0]
        if r['offer']==0:
            for k in ('reset','recent'):
                np.testing.assert_array_equal(u[1],u[MODES.index(k)])
                np.testing.assert_array_equal(u[0],u[MODES.index('base_'+k)])
        table = {}
        cache = {}
        for j,mode in enumerate(MODES):
            a,action,body = actions[j]
            b = MODES.index(COMPARE.get(mode,'base'))
            dif = np.flatnonzero((a!=u[b]).any(1))
            key = a.tobytes()
            if key not in cache:
                cache[key] = None if r['start'] is None else run.audit.motion(p,a,r['start'],e['stop'])
            table[mode] = dict(hits=int(scores[j]),action=action,body=body,
                first_change=int(dif[0]) if len(dif) else None,motion=cache[key],
                contacts=y[j,y[j,:,3]>0,:5].tolist(),pitch=a[:,1:4].astype(int).tolist())
        # Score the same policy once on the original history to separate later credit.
        t = times[tables['full']['cue']]
        k = 0 if t is None else choose(tables['full'],'full',times,e['frames'],
                                        refcase['cells'][tables['full']['cue']][1])
        yield dict(arm=arm,panel=e['panel'],offer=r['offer'],group=r['group'],seed=r['seed'],
                 start=r['start'],stop=r['stop'],deadline=e['deadline'],table=table,
                 direct=dict(action=k,hits=refcase['scores'][k]))


def report(rows):
    out = {}
    groups = np.array([r['group'] for r in rows])
    for mode in MODES:
        items = [r['table'][mode] for r in rows]
        motion = [a['motion'] for a in items if a['motion']]
        v = np.array([a['hits'] for a in items])
        base = np.array([r['table'][COMPARE.get(mode,'base')]['hits'] for r in rows])
        x = v-base
        out[mode] = dict(**job.totals(v),gain=int(x.clip(min=0).sum()),lost=int(-x.clip(max=0).sum()),
            first=sum(a['hits'] for a,r in zip(items,rows) if r['offer']==0),
            changes=sum(a['first_change'] is not None for a in items),
            applied=sum(a['action']!=0 for a in items),
            won=[int(((v>=k)&(base<k)).sum()) for k in (1,2,3)],
            displaced=[int(((v<k)&(base>=k)).sum()) for k in (1,2,3)],
            omit=[int(((v>=2)&(groups!=g)).sum()-((base>=2)&(groups!=g)).sum()) for g in range(4)],
            rapid=sum(m['measured']['rapid'] for m in motion),
            peak=max(m['hold_deg'] for m in motion),
            speed=float(np.median([m['measured']['speed'] for m in motion])),
            jerk=float(np.median([m['measured']['jerk_per_speed'] for m in motion])))
    out['direct'] = job.totals(np.array([r['direct']['hits'] for r in rows]))
    return out


def main():
    fitted,screen = read('practice.json.gz'),read('bounds.json.gz')
    assert fitted['eligible']
    files = [Path(k) for k in screen['pins']]
    assert src.pins(files)==screen['pins']
    files += [ROOT/'bounds.json.gz',Path(__file__)]
    tables = fitted['tables']
    rows = {}
    with run.runtime() as play,law.runtime(fork) as sim:
        for split,reference in [('practice',fitted),('screen',screen)]:
            checks = iter(reference['rows'])
            rows[split] = [z for batch in job.cases(files,split=='screen')
                           for z in episode(play,sim,batch,tables,checks)]
            assert next(checks,None) is None
            print(split,ref.job.cpu(),flush=True)
    stats = dict(practice=report(rows['practice']))
    for key in ('all','standard',*SCREEN):
        stats[key] = report([r for r in rows['screen'] if key=='all' or r['arm']==key
                                 or key=='standard' and r['arm'] in job.old.ARMS])
    job.write(ROOT/'play.json.gz',dict(pins=src.pins(files),tables=tables,rows=rows,stats=stats,
                                      cpu=ref.job.cpu()))
    for k,v in stats.items():
        print(k,[(x['hits'],x['reached'][1]) for x in v.values()])


if __name__=='__main__':
    main()
