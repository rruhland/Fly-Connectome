"""CL469. Reconstruct the teacher, count reachability and check losses."""
from pathlib import Path
import sys
import numpy as np
from . import effect_cloud as study
from .effect_cloud import worker,ROOT,ROLES,digest,_read,_write


def group(r):
    if not r['hit']:
        return 'miss'
    return 'face' if r['radial']<=.076 else 'rim'


def score(rows):
    result = {}
    for i,role in enumerate(ROLES):
        stats = dict(legal=0,stable=0,contacts=0,saves=[],lost=[],rescued=[],new=[],displaced_stable=[])
        for r,s in rows:
            initial,v = r['outcomes'][0],r['outcomes'][i]
            assert not v['stable'] or v['side']
            key = [r['id'],r['leg'],group(initial)]
            stats['legal'] += bool(v['side'])
            stats['stable'] += v['stable']
            stats['contacts'] += v['hit']
            if not initial['side'] and v['side']:
                stats['saves'].append(key)
                if v['stable']:
                    stats['rescued'].append(key)
                    if not any(x['stable'] for x in s['outcomes']):
                        stats['new'].append(key)
            if initial['side'] and not v['side']:
                stats['lost'].append(key)
            if initial['stable'] and not v['stable']:
                stats['displaced_stable'].append(key)
        result[role] = stats
    return result


def main():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(study.__file__),Path(worker.__file__)}
    train = worker.training(files)
    panels = [[],[]]
    cpu = 0.
    branches = 0
    player = worker.native.motor.Motor(False)
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==h for k,h in d['pins'].items())
        cpu += d['cpu']
        old,anchors = study.source(slot,files)
        items = worker.replay.cases(slot,files)
        for r,c,s,(_,p,t,j,req,h) in zip(d['rows'],d['coefficients'],old,items,strict=True):
            assert r['id']==s['id']==p['card']['id'] and j==r['leg']==s['leg']
            assert r['outcomes'][0]==s['outcomes'][0]
            assert len(r['outcomes'])==len(ROLES)
            u = worker.replay.command(train,p,t,req)
            z = study.solve(s['outcomes'],anchors,s['id'])
            np.testing.assert_array_equal(z,c)
            np.testing.assert_array_equal(study.movement(u,r['clock'],player.limits[0,:5],z),r['u'])
            branches += r['branches']
            panels[slot//2].append((r,s))
    stats = list(map(score,panels))
    passed = all(g['both']['stable']>g['original']['stable'] and len(g['both']['new']) for g in stats)
    passed &= sum(len(g['both']['rescued'])-len(g['permuted']['rescued']) for g in stats)>=2
    for panel in stats:
        for role,s in panel.items():
            print(role,s['legal'],s['stable'],len(s['saves']),len(s['lost']),len(s['rescued']),s['new'])
    print(cpu,branches,passed)
    _write(ROOT/'results.json',dict(stats=stats,passed=passed,cpu=cpu,branches=branches,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    main()
