"""CL1576. Read a paired optical risk before each new lesson, then account for actions."""
from copy import deepcopy
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_duel as model, packet_calibration_archive as source
from .packet_calibration_archive import archive,cal

ROOT = model.ROOT
PANELS = dict(source.PANELS)
PANELS[1102] = 'cl1102_inward_play/original/live-0.json.gz'
PRACTICE = (486,488,523)
EVALUATION = (909,914,1102)
ROLES = ('keep','replace','median','fixed','online','reset','cold','rotated')


def examples(games):
    for i,g in enumerate(games):
        track = [o[1] for p in g['points'] for o in p['obs']]
        for j,r in enumerate(g['requests']):
            v = r['revision']
            if not j or v['length']<=4:
                continue
            t = r['tick']
            f = np.array(r['choice']['f'])
            pair = model.evidence(f,track[t:t+5],v['length'])
            label = v.get('later')
            if label is not None:
                at = v['learned_at']
                assert at>4 and (j+1==len(g['requests']) or t+at<g['requests'][j+1]['tick'])
                k,actual = cal.cam.measurement(track[t:t+at+1])
                assert k==at
                np.testing.assert_array_equal(label,actual)
            yield i,j,pair,label


def train(panels):
    prior = model.Judge()
    records = []
    for p in PRACTICE:
        for i,j,pair,label in examples(panels[p]):
            if pair is not None and label is not None:
                prior.write(pair,label)
                records.append((pair[2],model.credit(pair,label)))
    return prior,records


def schedule(games,prior,records):
    online = deepcopy(prior)
    cold = model.Judge()
    history = records.copy()
    last = None
    for i,j,pair,label in examples(games):
        if i!=last:
            reset = deepcopy(prior)
            last = i
        active = [False]*len(ROLES)
        predictions,errors = None,None
        if pair is not None:
            x,y = map(np.asarray,zip(*history))
            rotated = deepcopy(online)
            rotated.cross = x.T@np.roll(y,len(y)//2)
            predictions = [pair[3],*[m.read(pair) for m in (prior,online,reset,cold,rotated)]]
            active = [False,True,*[s>0 for s in predictions]]
            if label is not None:
                errors = model.errors(pair,label).tolist()
        yield (i,j),dict(active=active,estimates=predictions,error=errors,n=online.n,
                        latest=pair[1].tolist() if pair is not None else None)
        if pair is not None and label is not None:
            history.append((pair[2],model.credit(pair,label)))
            for m in (online,reset,cold):
                m.write(pair,label)


def schedules(files):
    paths = {p:archive.DATA/PANELS[p] for p in (*PRACTICE,*EVALUATION)}
    files.update(paths.values())
    games = {k:archive.read(v)['games'] for k,v in paths.items()}
    ids = lambda p:{pt['card']['id'] for g in games[p] for pt in g['points']}
    assert set.union(*(ids(p) for p in PRACTICE)).isdisjoint(set.union(*(ids(p) for p in EVALUATION)))
    prior,records = train(games)
    return {k:dict(schedule(games[k],prior,records)) for k in EVALUATION},prior.n


def compact(r,d):
    assert d['latest']==r['latest']
    n = min(r['steps'])
    u = np.asarray(r['rates'])[:,:n-1]
    q = np.asarray(r['q'])[:,:n]
    first = np.flatnonzero((u[0]!=u[1]).any(axis=1))
    if len(first):
        assert first[0]>=4
        np.testing.assert_array_equal(q[0,:first[0]+1],q[1,:first[0]+1])
    return dict({k:r[k] for k in ('panel','game','leg','id','hit','wins','ms')},**d,
        first=int(first[0]) if len(first) else None,command=abs(np.diff(u,axis=1)).sum((1,2)).tolist(),
        velocity=(60*abs(np.diff(q,n=2,axis=1)).sum((1,2))).tolist())


def summarize(rows):
    goals = np.array([r['wins'] for r in rows])
    nominal = goals[:,0,0]
    stable = goals[:,:,0].all(1)
    result = {}
    for k,name in enumerate(ROLES):
        choice = np.array([int(r['active'][k]) for r in rows])
        actual = np.array([r['first'] is not None for r in rows])&(choice==1)
        first = {}
        for i,r in enumerate(rows):
            if actual[i]:
                first.setdefault((r['panel'],r['game']),i)
        edited = list(first.values())
        wins = goals[np.arange(len(rows)),:,choice]
        now,safe = wins[:,0],wins.all(1)
        errors = [r['error'][c] for r,c in zip(rows,choice,strict=True) if r['error'] is not None]
        result[name] = dict(legal=wins.sum(0).tolist(),stable=int(safe.sum()),selected=int(choice.sum()),
            changed=int(actual.sum()),saved=int(sum(~nominal&now)),lost=int(sum(nominal&~now)),
            stable_new=int(sum(~stable&safe)),stable_lost=int(sum(stable&~safe)),
            first_count=len(first),first_before=int(nominal[edited].sum()),first_after=int(now[edited].sum()),
            vs_fixed=sum(bool(c)!=r['active'][3] for c,r in zip(choice,rows,strict=True)),
            contacts=sum(r['hit'][c] for r,c in zip(rows,choice,strict=True)),
            optical=float(np.mean(errors)),**{field:float(np.mean([r[field][c] for r,c in zip(rows,choice,strict=True)]))
                                             for field in ('command','velocity')})
    return dict(total=len(rows),paired=sum(r['error'] is not None for r in rows),roles=result)


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    files = {Path(__file__),path,*[Path(m.__file__) for m in (source,archive,cal,cal.cam,model)]}
    trials = archive.read(path)
    assert all(archive.digest(p)==h for p,h in trials['pins'].items())
    plan,n = schedules(files)
    rows = []
    for r in sorted(trials['rows'],key=lambda x:(x['panel'],x['game'],x['leg'])):
        rows.append(compact(r,plan[r['panel']].pop((r['game'],r['leg']))))
    assert not any(plan.values())
    stats = {'all':summarize(rows)}
    for k in EVALUATION:
        stats[str(k)] = summarize([r for r in rows if r['panel']==k])
    for k,v in stats.items():
        print(k,v['total'],[(name,m['legal'][0],m['stable'],m['changed'],m['lost'],m['stable_lost'])
                            for name,m in v['roles'].items()])
    ms = np.array([r['ms'] for r in rows])
    costs = dict(median=float(np.median(ms)),p99=float(np.percentile(ms,99)),
                 maximum=float(ms.max()),late=int(sum(ms>1000/60)))
    pins = {str(f.resolve().relative_to(Path.cwd())):archive.digest(f) for f in files}
    out = dict(stats=stats,rows=rows,pins=pins,training=n,roles=ROLES,ms=costs,
               native_cpu=trials['cpu'],score_cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(n,costs,out['native_cpu'],out['score_cpu'])


if __name__=='__main__':
    run()
