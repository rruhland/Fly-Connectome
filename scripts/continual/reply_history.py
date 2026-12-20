"""CL688. Predict the next received cue strictly from the preceding exchanges."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import numpy as np
from . import ready_set
from .follow_games_score import _read,_write,digest

ROOT = Path('artifacts/cl688_reply_history')
SOURCES = ['cl488_fresh_revision/online/live-0','cl523_rolling_mode/rolling/live-0',
           'cl624_fresh_groups/online/live-0','cl651_fresh_motion/carry/live-3']
ROLES = ('online','out','in','count','frozen','cold','shift')


def ray(x):
    assert x[4]<-.85
    return x[0]-(x[1]+1.53)*x[3]/x[4]


def encode(cues,obs,t):
    assert cues and obs[t][0] and t>=4
    last = cues[-1]
    prev = cues[-2] if len(cues)>1 else np.zeros(6)
    a = np.r_[last,prev,int(len(cues)>1)]
    b = [np.array(z[1][:6]) if z[1] else np.zeros(6) for z in (obs[t],obs[t-4])]
    return a,np.r_[b[0],b[0]-b[1]],(last[5]>0,prev[5]<-.7)


def stream(files,source):
    path = ROOT.parent/(source+'.json.gz')
    files.add(path)
    data = _read(path)
    assert all(digest(p)==d for p,d in data['pins'].items())
    for i,g in enumerate(data['games']):
        assert g['complete']
        off,j,rows = 0,0,[]
        for p in g['points']:
            req = g['requests'][j:j+p['offers']]
            saved = {r['tick']-off:(l,dict(r,tick=r['tick']-off)) for l,r in enumerate(req)}
            obs = p['obs']
            cues = [r['choice']['f'] for r in req]
            for r in ready_set.observed(p,saved):
                l,t,first = r['leg'],r['credit'],r['first']
                cue = req[l]['tick']-off
                assert t<first<=cue and obs[first][1][4]<-.85
                x = obs[first][1]
                a,b,cat = encode(cues[:l],obs,t)
                pan = bool(obs[r['end']][3][0]>0) if r['won'] else None
                rows.append(dict(game=i,point=j,leg=l,lead=first-t,remaining=cue-first,uid=r['uid'],
                         target=[r['steep'],r['side']],pan=pan,raw=x[0],ray=ray(x),
                         incoming=a,outgoing=b,cat=cat))
            off += len(obs)
            j += len(req)
        assert j==len(g['requests'])
        yield rows


def vote(bank,r,k):
    if not bank:
        return [.10,.50]
    y = np.array([z['target'] for z in bank],float)
    if k=='count':
        weight = np.array([z['cat']==r['cat'] for z in bank],float)
    else:
        def distance(key):
            x = np.stack([z[key] for z in bank])
            return np.mean(np.square((x-r[key])/x.std(axis=0).clip(.01)),axis=1)
        d = [distance(v) for v,w in [('incoming','out'),('outgoing','in')] if k!=w]
        dist = np.mean(d,axis=0)
        weight = np.exp(-2*(dist-dist.min()))
        if k=='shift':
            y = np.roll(y,len(y)//2,axis=0)
    return ((weight@y+np.array([.1,.5]))/(1+weight.sum())).tolist()


def score(rows,k):
    y = np.array([r['target'] for r in rows])
    p = np.array([r[k] for r in rows])
    warn = p[:,0]>=.25
    positive = y[:,0]
    early = np.array([r['lead']>=8 for r in rows])
    return dict(n=len(y),brier=float(np.mean((p[:,0]-positive)**2)),steep=int(positive.sum()),
        warnings=int(warn.sum()),true=int((positive&warn).sum()),false=int((~positive&warn).sum()),
        early=int(early.sum()),early_steep=int((positive&early).sum()),early_true=int((positive&early&warn).sum()),
        direction=int(((p[:,1]>.5)==y[:,1]).sum()))


def optical(rows):
    before = [r for r in rows if r['remaining']>0]
    won = [r for r in before if r['pan'] is not None]
    return dict(n=len(before),wins=len(won),lead=float(np.median([r['remaining'] for r in before])),
        **{k:dict(cue=sum((r[k]>0)==r['target'][1] for r in before),
                  pan=sum((r[k]<0)==r['pan'] for r in won)) for k in ['ray','raw']})


def report():
    begin = process_time()
    files = {Path(__file__),Path(ready_set.__file__),ROOT/'PROTOCOL.md'}
    train,stats,records,times = [],{},[],[]
    for i,src in enumerate(SOURCES):
        held,all_rows = [],[]
        for game in stream(files,src):
            for r in game:
                if i>=2:
                    assert all(s['uid']!=r['uid'] for s in train+held)
                    for k in ROLES:
                        bank = train if k=='frozen' else held if k=='cold' else train+held
                        t = perf_counter_ns()
                        r[k] = vote(bank,r,k)
                        if k=='online':
                            times.append(perf_counter_ns()-t)
                records.append(dict(panel=src[:5],**{k:v for k,v in r.items() if k not in ('incoming','outgoing','cat')}))
            held.extend(game)
            all_rows.extend(game)
        stats[src[:5]] = s = dict(optical=optical(all_rows))
        print(src,s)
        if i<2:
            train.extend(held)
            continue
        s['models'] = models = {k:score(all_rows,k) for k in ROLES}
        v = models['online']
        s['pass_warning'] = (all(v['brier']<m['brier'] for k,m in models.items() if k!='online')
            and v['true']*2>=v['steep'] and v['false']*20<=v['n']-v['steep'])
        s['pass_pan'] = v['direction']*4>=v['n']*3
        for k,m in models.items():
            print(k,round(m['brier'],4),m['true'],m['false'],m['direction'])
    _write(ROOT/'results.json',dict(stats=stats,rows=records,cpu=process_time()-begin,
            latency_us=(np.percentile(times,[50,99])/1000).tolist(),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
