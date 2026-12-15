"""CL221. Count displaced wins and changes caused by chosen public outcomes."""
from pathlib import Path
import numpy as np
from . import low_recall_trials as study
from .low_recall_trials import ROOT,player,digest,_write,_read


def grade(rows,skills):
    models = {k:player.Recall(skills) for k in ('frozen','online','reset')}
    history = []
    for i,r in enumerate(rows):
        if i and rows[i-1]['launch']!=r['launch']:
            models['reset'] = player.Recall(skills)
        f = np.array(r['feature'])
        assert models['frozen'].rank(f)==r['ranked']
        actions = dict(original=0,far=2 if r['ranked'] else 0,untimed=3 if r['ranked'] else 0)
        for key,m in models.items():
            rank = m.rank(f)
            if not rank:
                actions[key] = 0
                continue
            option = rank[0]
            actions[key] = h = 1+r['ranked'].index(option)
            if key!='frozen':
                m.observe(f,option,r['outcome'][h][0])
        history.append(actions)
    def count(k):
        idx = [r[k] for r in history]
        obs = np.array([r['outcome'][j] for r,j in zip(rows,idx)])
        y = obs[:,0]
        before = np.array([r['outcome'][0] for r in rows])
        ref = before[:,0]
        altered = [i for i,j in enumerate(idx) if j!=history[i]['frozen']]
        return dict(trigger=sum(j>0 for j in idx),legal=int(y.sum()),stable=int(obs.all(1).sum()),
                    hit=sum(r['hit'][j] for r,j in zip(rows,idx)),
                    gain=np.flatnonzero(y&~ref).tolist(),loss=np.flatnonzero(ref&~y).tolist(),
                    stable_gain=np.flatnonzero(obs.all(1)&~before.all(1)).tolist(),
                    stable_loss=np.flatnonzero(~obs.all(1)&before.all(1)).tolist(),
                    changed=altered,first=next((i for i,j in enumerate(idx) if j),None))
    records = []
    for i,r in enumerate(rows):
        if r['ranked']:
            records.append(dict(index=i,launch=r['launch'],leg=r['leg'],nearest=skills[r['ranked'][0]]['index'],
                actions=history[i],legal=[s[0] for s in r['outcome']],stable=[all(s) for s in r['outcome']]))
    return dict(n=len(rows),stats={k:count(k) for k in history[0]},records=records,
                either=sum(any(z[0] for z in r['outcome'][1:3]) for r in rows if r['ranked']))


def report():
    meta = ROOT/'trials.json'
    data = _read(meta)
    assert all(digest(k)==h for k,h in data['pins'].items())
    skills = [{k:np.asarray(v) if isinstance(v,list) else v for k,v in s.items()} for s in data['skills']]
    panels = [grade([r for r in data['rows'] if r['panel']==k],skills) for k in range(2)]
    def beats(k,h):
        return all(v['stats'][k]['legal']>v['stats'][h]['legal'] for v in panels)
    def stable(k):
        return sum(v['stats'][k]['stable'] for v in panels)
    return dict(panels=panels,branches=sum(3*len(r['outcome']) for r in data['rows']),
                frozen=beats('frozen','original') and stable('frozen')>=stable('original'),
                online=all(beats('online',h) for h in ('frozen','reset','original')),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in [Path(__file__),meta]},
                cpu=data['cpu'])


if __name__=='__main__':
    record = report()
    _write(ROOT/'results.json',record)
    print(record['cpu'],record['branches'])
    for p in record['panels']:
        print(p['n'],p['either'])
        for k,v in p['stats'].items():
            print(k,v['trigger'],v['legal'],v['stable'],v['gain'],v['loss'],v['changed'])
