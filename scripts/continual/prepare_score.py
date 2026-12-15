"""CL290. Compare actions on common inputs, credit the chosen one at launch end."""
from itertools import groupby
from collections import Counter
from pathlib import Path
from time import process_time
from . import prepare_trials as trial,prepare_credit as learner
from .prepare_trials import ROOT,digest,_read,_write

ROLES = ('online','frozen','cold','reset','wins','faults','raw','global','always','never','oracle')


def history(rows,train,role):
    agent = learner.Memory(role)
    for r in train:
        for a,name in enumerate(('wait','ready')):
            agent.learn(r['packet'],a,r[name]['award'][0],True)
    seen = set()
    out = []
    for launch,items in groupby(rows,key=lambda r:r['launch']):
        assert launch not in seen
        seen.add(launch)
        writes = []
        for r in items:
            scores = agent.predict(r['packet'])
            use = scores[1]>scores[0]
            if role in ('always','never'):
                use = role=='always'
            if role=='oracle':
                use = not r['wait']['award'][0] and r['ready']['award'][0]
            award = r['ready' if use else 'wait']['award']
            writes.append((r['packet'],int(use),award[0]))
            out.append(dict(index=r['index'],launch=launch,pred=scores,use=use,won=award[0],
                            stable=all(award),wait=r['wait']['award'][0]))
        for x,a,y in writes:
            agent.learn(x,a,y)
    return out


def summary(rows):
    net = Counter()
    for r in rows:
        net[r['launch']] += int(r['won'])-int(r['wait'])
    return dict(won=sum(r['won'] for r in rows),stable=sum(r['stable'] for r in rows),
                early=sum(r['won'] for r in rows[:5]),uses=sum(r['use'] for r in rows),
                gained=sum(r['won'] and not r['wait'] for r in rows),lost=sum(not r['won'] and r['wait'] for r in rows),
                margin=sum(net.values())-max(0,max(net.values())))


def report():
    start = process_time()
    files = {Path(__file__),Path(trial.__file__),Path(learner.__file__),ROOT/'PROTOCOL.md'}
    cpu = sum(_read(ROOT/f'cuts-{slot}.json')['cpu'] for slot in range(4))
    panels = []
    ids = set()
    for i,n in enumerate((55,30,29)):
        f = ROOT/f'panel-{i}.json'
        files.add(f)
        data = _read(f)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        group = data['rows']
        assert len(group)==n
        launches = {r['launch'] for r in group}
        assert not ids & launches
        if i==0:
            practice = launches
        for r in group:
            assert r['launch']!=r['source'] and r['source'] in practice
        ids.update(launches)
        panels.append(group)
    train,b,c = panels
    logs = {k:[history(g,train,k) for g in (b,c)] for k in ROLES}
    scores = {k:[summary(x) for x in (h,j,h+j)] for k,(h,j) in logs.items()}
    assert scores['frozen']==scores['reset']
    x,y,z = scores['online']
    passed = min(s['gained']-s['lost'] for s in (x,y))>0 and z['margin']>0 and z['gained']>=4
    writes = all(scores['online'][i]['won']>scores['frozen'][i]['won'] for i in (0,1))
    writes &= all(z['won']>scores[k][2]['won'] for k in ('wins','faults'))
    return dict(passed=passed,writes=writes,cpu=cpu,score_cpu=process_time()-start,scores=scores,logs=logs,
          verified=sum(v['verified'] for g in panels for v in g),
          invalid=sum('invalid' in v['ready'] for g in panels for v in g),
          error=max(v['error'] for g in panels for v in g),
          practice=summary(history(train,[],'always')),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v[0]['won'],v[1]['won'],v[2])
    print({k:v for k,v in d.items() if k not in ('pins','scores','logs')})
