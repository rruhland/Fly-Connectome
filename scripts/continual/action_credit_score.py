"""CL286. Matched native alternatives with a separate feedback history for each policy."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_switch_score as old, edge_score as edge, action_credit as learner
from .wrist_switch_score import player,trial,digest,_read,_write,SHIFTS

ROOT = Path('artifacts/cl286_action_credit')


def summarize(rows):
    with patch.object(player,'ROLES',learner.ROLES):
        d = old.summarize(rows)
    for k,v in d['scores'].items():
        v['agree'] = sum(r['entries'][k]['action']==SHIFTS.index(-SHIFTS[r['slot']]) for r in rows)
    return d


def replay(priors,condition,records,states,images,index):
    rows = []
    for r in records:
        if r['i']==0:
            agents = deepcopy(priors)
        s = states[r['slot']][str(r['panel'])][r['i']]
        assert r['launch']==s['launch']
        key = images[index[r['launch']],r['slot']]
        v = s['streams'][r['mode']]['keep']
        entries = {}
        for k,w in agents.items():
            a = w.choose(key)
            y = v['award'][a]
            entries[k] = dict(action=a,award=y,stable=v['stable'][a])
            w.write(key,np.asarray(v['f']),a,y)
        if condition=='complete':
            assert entries['original']==r['entries']['online']
            assert entries['frozen']==r['entries']['frozen']
        if condition=='blank':
            assert entries['original']==r['entries']['unprepared']
        rows.append(dict(r,entries=entries))
    groups = [summarize([r for r in rows if r['panel']==p]) for p in range(3)]
    held = [r for r in rows if r['slot'] not in learner.SLOTS[condition]]
    return dict(groups=groups,combined=summarize(rows),records=rows,
                new=summarize(held),introduction=summarize([r for r in held if r['i']<6]))


def report():
    start = process_time()
    path = trial.ROOT/'results.json'
    files = {path,Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(v.__file__) for v in (old,player,trial,learner,edge.learner))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    states = []
    for slot in range(3):
        source = trial.ROOT/f'slot-{slot}.json'
        files.add(source)
        states.append(_read(source)['rows'])
    practice,_,y,f,_,_,ids,_,_,a,_,c = edge.load(files)
    index = {v:i for i,v in enumerate(ids)}
    records = [r for r in d['records'] if r['mode'] in trial.ORDERS[:2]]
    scores = {}
    passed = True
    for name,slots in learner.SLOTS.items():
        priors = {k:learner.Wrist(practice,k) for k in learner.ROLES}
        for w in priors.values():
            w.calibrate(a,f,y,slots)
        result = replay(priors,name,records,states,c,index)
        scores[name] = result
        if name=='complete':
            passed &= all(g['scores']['online']['legal']>=g['scores']['original']['legal']
                          for g in result['groups'])
        elif slots:
            passed &= all(g['scores']['online']['legal']>g['scores']['frozen']['legal']
                          for g in result['groups'])
            passed &= result['combined']['scores']['frozen']['margin']>0
    return dict(passed=passed,scores=scores,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'])
    for name,s in d['scores'].items():
        print(name)
        for k,v in s['combined']['scores'].items():
            print(k,[g['scores'][k]['legal'] for g in s['groups']],
                  [v[z] for z in ('legal','five','first','revisit','agree','saved','lost','margin')])
