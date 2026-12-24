"""CL975. Count successive changes of joint direction at matched exposure."""
import json
from pathlib import Path
from statistics import median
from time import process_time
import numpy as np

from . import motion_quality as motion, scene_play as scene
from .scene_play import pilot,sim
from .body_recheck import score

ROOT = Path('artifacts/cl975_paired_turns')
AXES = (*motion.AXES,'arm')


def changes(position):
    speeds = np.diff(position)*30.
    i = np.flatnonzero(abs(speeds)>motion.THRESHOLD)
    turns = i[1:][np.diff(np.sign(speeds[i]))!=0]
    return dict(turns=len(turns),fast=int(np.sum(np.diff(turns)<=3)))


def extract(r):
    trace = r['trace']
    origin = r['prefix']['origin']
    i = next((j for j,t in enumerate(trace) if t['issued'][1:4]!=origin[1:4]),None)
    if i is None:
        return []
    assert i>0 and trace[i]['started'] and not trace[i]['stopped']
    end = next((j for j in range(i,len(trace)) if trace[j]['stopped']),len(trace))
    return trace[i-1:end]


def measure(block,key):
    pos = np.array([t[key] for t in block])
    quality = motion.score(np.arange(len(block))/30,pos,motion.AXES)
    counts = {name:changes(axis) for name,axis in zip(motion.AXES,pos.T,strict=True)}
    counts['arm'] = {k:sum(c[k] for c in counts.values()) for k in ('fast','turns')}
    assert all(counts[k]['turns']==quality[k]['reversals'] for k in AXES)
    arm = quality['arm']
    return dict(seconds=arm['seconds'],counts=counts,jerk=arm['jerk_per_speed'],
                speed=arm['speed'],path=arm['path_deg'])


def panel(a,b):
    assert list(a)==list(b)
    data = []
    skip = []
    for seed in a:
        pair = dict(learner=extract(a[seed]),reset=extract(b[seed]))
        n = min(map(len,pair.values()))
        if not n:
            skip.append(dict(seed=seed,active=[k for k,v in pair.items() if v]))
            continue
        assert n>=5
        r = dict(seed=seed,group=a[seed]['g'])
        for mode in ('matched','complete'):
            r[mode] = {k:{m:measure(block[:n] if mode=='matched' else block,m)
                          for m in ('measured','issued')} for k,block in pair.items()}
        data.append(r)
    return dict(data=data,skip=skip)


def totals(rows):
    sec = sum(r['seconds'] for r in rows)
    rates = {a:{k:sum(r['counts'][a][k] for r in rows)/sec for k in ('fast','turns')} for a in AXES}
    return dict(seconds=sec,rates=rates,jerk=median(r['jerk'] for r in rows),speed=median(r['speed'] for r in rows),
                travel=sum(r['path'] for r in rows)/sec,**rates['arm'])


def summarize(data):
    def compare(rows,mode,field):
        a,b = [[r[mode][k][field] for r in rows] for k in ('learner','reset')]
        def change(u,v,k):
            return u['counts']['arm'][k]/u['seconds']-v['counts']['arm'][k]/v['seconds']
        def count(k,sign):
            return [r['seed'] for r,u,v in zip(rows,a,b,strict=True) if change(u,v,k)*sign>0]
        return dict(n=len(rows),learner=totals(a),reset=totals(b),
                    more={k:count(k,1) for k in ('turns','fast')},less={k:count(k,-1) for k in ('turns','fast')})
    return dict(matched=compare(data,'matched','measured'),complete=compare(data,'complete','measured'),
                issued=compare(data,'matched','issued'),all_issued=compare(data,'complete','issued'),
                groups=[compare([r for r in data if r['group']==g],'matched','measured') for g in range(4)])


def grade(panels):
    results = {k:summarize(p['data']) for k,p in panels.items()}
    matched = [p['matched'] for p in results.values()]
    shared = {k:all(p['learner'][k]>1.1*p['reset'][k] for p in matched) for k in ('turns','fast','jerk')}
    return dict(results=results,shared=shared)


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(motion.__file__)}
    def read(root,roles,exclude):
        archive = root/'results.json'
        files.add(archive)
        pins = json.loads(archive.read_text())['pins']
        groups = {k:{} for k in roles}
        for g in range(4):
            path = root/f'part-{g}.json.gz'
            files.add(path)
            assert score.base.digest(path)==pins[str(path)]
            for r in sim.play.read(path):
                if r['role'] in roles and r['level'] is not None and r['offer'] not in exclude:
                    groups[r['role']][r['seed']] = dict(r,g=g)
        return groups.values()
    panels = dict(scene=panel(*read(scene.ROOT,['combined','zero'],(0,4))),
                  grip=panel(*read(pilot.ROOT,['broad'],(0,)),*read(pilot.panel.ROOT,['reset'],(0,))))
    result = grade(panels)
    result.update(panels=panels,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['shared'],result['cpu'])
    for k,p in result['results'].items():
        print(k,panels[k]['skip'])
        for mode in ('matched','complete','issued','all_issued'):
            r = p[mode]
            print(mode,r['n'],[(key,*(round(r[u][key],2) for u in ('learner','reset')))
                               for key in ('seconds','turns','fast','jerk','speed','travel')])
        for side in ('learner','reset'):
            print(side,p['matched'][side]['rates'])


if __name__=='__main__':
    main()
