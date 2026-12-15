"""CL293. Separate practice from test writes and score paired shot outcomes."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import process_time
from . import stroke_credit as learner,option_score as trial
from .option_score import digest,_read,_write

ROOT = Path('artifacts/cl293_stroke_credit')


def inputs(m,r,i):
    v = r['states'][i]
    ids = [r['ids'][j] for j in v['rank']]
    return m.key(r['forecast'],v['q']),ids


def train(practice,role,i):
    m = learner.Memory(role)
    p = 1-i if role=='other' else i
    for r in practice:
        v = r['states'][p]
        m.practice(*inputs(m,r,p),[v['award'][j][0] for j in v['rank']])
    return m


def replay(rows,practice,i):
    launch_ids = {r['launch'] for r in practice}
    agents = {k:train(practice,k,i) for k in learner.ROLES}
    out = []
    for launch,group in groupby(rows,key=lambda r:r['launch']):
        assert launch not in launch_ids
        launch_ids.add(launch)
        writes = []
        for r in group:
            entries = {}
            v = r['states'][i]
            for role,m in agents.items():
                key,ids = inputs(m,r,i)
                rank = m.select(key,ids)
                y = v['award'][v['rank'][rank]]
                entries[role] = dict(rank=rank,won=y[0],stable=all(y))
                writes.append((m,key,ids[rank],rank,y[0]))
            out.append(dict(index=r['index'],launch=launch,entries=entries))
        for m,key,j,rank,y in writes:
            m.write(key,j,rank,y)
    return out


def summary(rows):
    scores = {}
    for k in learner.ROLES:
        obs = [r['entries'][k] for r in rows]
        win = sum(v['won'] for v in obs)
        net = Counter()
        saved = lost = 0
        for r,v in zip(rows,obs,strict=True):
            d = int(v['won'])-int(r['entries']['first']['won'])
            saved += int(d>0)
            lost += int(d<0)
            net[r['launch']] += d
        scores[k] = dict(legal=win,stable=sum(v['stable'] for v in obs),early=sum(v['won'] for v in obs[:5]),
                  saved=saved,lost=lost,margin=sum(net.values())-max(0,max(net.values())),
                  different=sum(v['rank']!=0 for v in obs),
                  updated=sum(r['entries'][k]['rank']!=r['entries']['frozen']['rank'] for r in rows))
    assert scores['reset']==scores['frozen']
    return scores


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(learner.__file__),Path(trial.__file__)}
    (practice,b,c),_,_,_ = trial.load(files)
    result = {}
    for i,k in enumerate(('original','prepared')):
        groups = [replay(rows,practice,i) for rows in (b,c)]
        a,z = [summary(g) for g in groups]
        total = summary(sum(groups,[]))
        passed = all(g['online']['legal']>g['first']['legal'] for g in (a,z))
        passed &= total['online']['stable']>=total['first']['stable']
        writes = all(g['online']['legal']>g['frozen']['legal'] for g in (a,z))
        writes &= all(total['online']['legal']>total[q]['legal'] for q in ('wins','faults'))
        result[k] = dict(groups=[a,z],combined=total,passed=passed,writes=writes,records=groups)
    return dict(scores=result,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'])
    for k,v in d['scores'].items():
        print(k,v['passed'],v['writes'])
        for role,w in v['combined'].items():
            print(role,[z[role]['legal'] for z in v['groups']],
                  [w[s] for s in ('legal','stable','saved','lost','margin','different','updated')])
