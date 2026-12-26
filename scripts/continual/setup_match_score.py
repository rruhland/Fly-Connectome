"""CL1245. Select whole sessions with identical initial calibration."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import setup_match as match,body_cross as run,arm_profile as arm,cross_axis,opening_replay
from .body_cross_score import earlier,sim,count

ROOT = Path('artifacts/cl1245_setup_match')


def desk():
    profile = arm.Profile()
    tape = list(arm.logs.read(StringIO(arm.logs.recorded())))
    broad = json.loads(arm.PRIOR.read_text())['broad']
    for _,t in tape[:10]:
        profile.follow(t)
    seeds = match.choices(broad['mean'],profile.model.w)
    learners = {k:arm.Profile() for k in seeds}
    for k,m in learners.items():
        m.model.w[:] = seeds[k].ravel()
    later = {k:[] for k in seeds}
    for key,t in tape[10:]:
        u,q = [np.asarray([r[j] for r in t]) for j in (1,2)]
        if key=='51':
            choice = match.evaluate(u,q,seeds)
        else:
            for k,m in learners.items():
                later[k].append(float(match.errors(u,q,m.model.w).mean()))
        for m in learners.values():
            m.follow(t)
    return dict(choice=choice,later=later,mae={k:float(np.mean(v)) for k,v in later.items()})


def assess(data,records,candidate):
    groups,waits,traces = {},{},{}
    for g,(sample,history) in enumerate(zip(data,records,strict=True)):
        for name,k in history.items():
            rows = sample['groups'][k][8*g:8*g+8]
            assert len(rows)==8 and all(r['group']==g for r in rows)
            groups.setdefault(name,[]).extend(dict(r,role=name) for r in rows)
            waits.setdefault(name,[]).append(sample['waits'][k][g])
            for r in sample['raw'][k]:
                traces[name,r['seed']] = dict(r,role=name)
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.summarize(groups,waits,traces)
    contrasted = earlier.matched_compare(candidate,groups,waits,traces,stats)
    return dict(scores={k:dict(count(v),median=stats[k]['all']['median_run'],flags=stats[k]['sustained'])
                        for k,v in groups.items()},contrasts=contrasted)


def session(g,source):
    table = json.loads(arm.PRIOR.read_text())['broad']
    seeds = match.choices(table['mean'],run.prior.learned()['mean'])
    raw = sim.play.read(source.path(g))
    if source==run.prior:
        raw += [r for r in sim.play.read(run.prior.prior.path(g)) if r['role']=='reference']
    rows = {k:[r for r in raw if r['role']==k] for k in match.BASIC}
    start = rows['reference'][0]['warm']
    assert len(start)==110
    for v in rows.values():
        assert len(v)==9 and start==v[0]['warm']
        assert not any(t['started'] for t in v[-1]['trace'])
    u,q = [np.asarray([t[k][1:4] for t in start]) for k in ('issued','encoder')]
    result = match.evaluate(u,q,seeds)
    result['key'] = sha256(np.stack([u,q]).tobytes()).hexdigest()
    d = json.loads((source.ROOT/'results.json').read_text())
    return result,dict(groups=d['groups'],waits=d['waits'],raw=rows)


def panel(flag):
    choices,data = zip(*(session(g,run if flag==run.alternate(g) else run.prior) for g in range(4)))
    assignment = [dict(**{k:k for k in match.BASIC},selected=c['selected'],reverse=c['reverse']) for c in choices]
    return dict(choices=choices,**assess(data,assignment,'selected'))


def main():
    start = process_time()
    files = {Path(__file__),Path(match.__file__),Path(arm.__file__),Path(arm.logs.__file__),
             Path(cross_axis.__file__),Path(opening_replay.__file__),ROOT/'PROTOCOL.md',
             Path(__file__).with_name('body_cross_score.py'),run.ROOT/'results.json',arm.PRIOR}
    out = dict(desk=desk(),native=panel(False),exchanged=panel(True))
    out.update(cpu=process_time()-start,source=arm.logs.SOURCE,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['desk']['choice'],out['desk']['mae'])
    for k in ('native','exchanged'):
        print(k,len(set(c['key'] for c in out[k]['choices'])),out[k]['scores']['selected'])
    print(out['cpu'])


if __name__=='__main__':
    main()
