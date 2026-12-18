"""CL468. Rebuild every action and quantify intervention support."""
from pathlib import Path
import sys
import numpy as np
from . import late_axis as study
from .late_axis import PROBES,ROOT,replay,native,digest,_read,_write


def load(files):
    train = study.training(files)
    player = native.motor.Motor(False)
    cpu = 0.
    panels = [[],[]]
    for slot in range(4):
        p = ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = _read(p)
        assert all(digest(k)==h for k,h in d['pins'].items())
        cpu += d['cpu']
        for row,(s,point,t,j,r,h) in zip(d['rows'],replay.cases(slot,files),strict=True):
            assert row['id']==point['card']['id'] and row['leg']==j
            u = replay.command(train,point,t,r)
            candidates = study.perturb(u,r['clock'],player.limits[0,:5])
            np.testing.assert_array_equal(candidates,row['u'])
            native.check(point,j,row['outcomes'][0])
            ticks = []
            for v,(when,k,sign) in zip(candidates[1:],PROBES,strict=True):
                delta = v-u
                off = np.flatnonzero(delta[:,k])
                assert not np.delete(delta,k,axis=1).any() and np.all(sign*delta[:,k]>=0.)
                first = round(r['clock'])-(14 if when=='early' else 5)
                assert not len(off) or off[0]>=first
                ticks.append(int(off[0]) if len(off) else None)
            panels[slot//2].append(dict(i=int(s['index'][0]),j=j,t=t,first=ticks,row=row,r=r,obs=point['obs']))
    for rows in panels:
        rows.sort(key=lambda x:(x['i'],x['j']))
    return panels,cpu


def support(rows):
    outcomes = [r['row']['outcomes'] for r in rows]
    valid,stable,contact = [np.array([[bool(v[k]) for v in group] for group in outcomes]) for k in ('side','stable','hit')]
    assert not (stable&~valid).any() and not (valid&~contact).any()
    def group(index):
        hit = contact[:,index].any(1)
        win = valid[:,index].any(1)
        robust = stable[:,index].any(1)
        rescued = robust&~valid[:,0]
        def ids(mask):
            return [[r['row']['id'],r['j']] for r,keep in zip(rows,mask) if keep]
        return dict(hit=int(hit.sum()),legal=int(win.sum()),stable=int(robust.sum()),
                    saves=ids(win&~valid[:,0]),lost=ids(~win&valid[:,0]),rescues=ids(rescued),
                    missed=ids(~valid[:,0]&~contact[:,0]&~hit),contacted=ids(rescued&contact[:,0]),
                    halves=[len({r['row']['id'] for r,ok in zip(rows,rescued) if ok and r['i']//12==b}) for b in (0,1)])
    result = dict(original=group([0]),early=group(range(1,11)),late=group(range(11,21)),
                  combined=group(range(21)),actions=[group([a]) for a in range(1,21)])
    result['blocked'] = sum(t is None for r in rows for t in r['first'])
    return result


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(study.__file__)}
    panels,cpu = load(files)
    stats = []
    for rows in panels:
        result = {k:support(subset) for k,subset in [('all',rows),('opening',[r for r in rows if not r['j']]),
                                                       ('later',[r for r in rows if r['j']])]}
        stats.append(result)
        for k,g in result.items():
            print(k,[(n,g[n]['legal'],g[n]['stable'],len(g[n]['rescues']),len(g[n]['lost']))
                     for n in ('original','early','late','combined')])
        print('all',result['all']['combined'])
    passed = all(len(d['all']['combined']['rescues'])>=6 for d in stats) and min(stats[0]['all']['combined']['halves'])>=2
    count = sum(r['row']['branches'] for rows in panels for r in rows)
    print(passed,cpu,count)
    _write(ROOT/'results.json',dict(stats=stats,cpu=cpu,branches=count,passed=passed,
       pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
