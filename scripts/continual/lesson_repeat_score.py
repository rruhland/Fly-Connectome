"""CL371. Test signed lesson transfer against crossed and shuffled feedback."""
from pathlib import Path
import sys
import numpy as np
from . import lesson_repeat_trials as job
from .lesson_repeat_trials import ROOT,ROLES,trial,capture,_read,_write,digest


def compare(group,role):
    def counts(rows):
        out = [g['results'][role] for r,g in rows]
        base = [g['results']['frozen'] for r,g in rows]
        v = np.array([bool(b['side']) for b in out],bool)
        prior = np.array([bool(b['side']) for b in base],bool)
        wins = [r['id'] for (r,g),b in zip(rows,v&~prior) if b]
        losses = [r['id'] for (r,g),b in zip(rows,~v&prior) if b]
        assert int(v.sum()-prior.sum())==len(wins)-len(losses)
        return dict(n=len(rows),hit=sum(b['hit'] for b in out),legal=int(v.sum()),stable=sum(b['stable'] for b in out),
                    saved=wins,lost=losses,net=len(wins)-len(losses),
                    target=sum(r['sign']==b['side'] for (r,g),b in zip(rows,out)))
    subsets = dict(win=[t for t in group if t[1]['side']],fault=[t for t in group if not t[1]['side']
                   and not t[1]['absent']],absent=[t for t in group if t[1]['absent']],
                   left=[t for t in group if t[0]['sign']==-1],right=[t for t in group if t[0]['sign']==1])
    return dict(**counts(group),by={k:counts(v) for k,v in subsets.items()})


def criteria(stats):
    def count(j,i,k,label):
        return stats[f'{j}-{i}']['scores'][k][label]
    def step(k):
        changed = (1,2)
        def pooled(role):
            return [sum(count(i,i,role,label) for i in changed) for label in ('legal','stable')]
        aligned = pooled(k)
        independent = [sum(count(j,i,k,label) for i in changed for j in range(3))/3 for label in ('legal','stable')]
        advantage = all(x>y for x,y in zip(aligned,independent))
        gains = all(count(i,i,k,'net')>=2 and count(i,i,k,'stable')>count(i,i,'frozen','stable') for i in changed)
        normal = len(count(0,0,k,'lost'))<=1
        passing = advantage and gains and normal
        better = lambda role:all(x>y for x,y in zip(aligned,pooled(role)))
        return dict(aligned=aligned,independent=independent,advantage=advantage,replicated=gains,
               preserved=normal,passed=passing,above_sign=better('direction'),
               specific=passing and k=='wrist' and better('direction') and better('yoked'))
    return {k:step(k) for k in ('wrist','largest')}


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body,tt462_streak_witness as witness
    files = {Path(__file__),Path(job.__file__),Path(witness.__file__)}
    cpu = branches = 0
    groups = {}
    arm = body.Arm()
    absent = []
    cards = capture.design(files)
    for i in range(3):
        live = trial.load(ROOT/f'live-{i}.json.gz',files)
        d = trial.load(ROOT/f'trial-{i}.json.gz',files)
        cpu += d['cpu']+live['cpu']
        for r in live['rows']:
            if r.get('absent'):
                stats = witness.native_stats(r['events'])
                assert stats==r['referee'] and witness.update_count(0,stats)['no_delivery']
                absent.append([i,r['id']])
        with job.context():
            for r,(idx,s,shot,u,meta) in zip(d['rows'],job.cases(arm,i,files),strict=True):
                assert (r['index'],r['id'],r['target'])==(idx,cards[idx][0]['id'],i)
                np.testing.assert_array_equal(np.array(r['u'])[r['ix']],u)
                assert r['original']['hit']==shot['hit'] and r['original']['side']==shot['side']
                branches += r['branches']
                outcomes = {}
                for j,(g,m) in enumerate(zip(r['groups'],meta,strict=True)):
                    assert all(g[k]==v for k,v in m.items())
                    assert g['source']==j and g['id']==cards[idx-1][0]['id']!=r['id']
                    assert g['results']['frozen']==r['original']
                    for axis,k in enumerate(ROLES):
                        ix = r['ix'][j*len(ROLES)+axis]
                        v = g['results'][k]
                        assert outcomes.setdefault(ix,v)==v
                        assert not v['stable'] or v['side']
                        if g['lesson']['error'] is None and k not in ('mean','plus','minus'):
                            assert v==r['original']
                    groups.setdefault(f'{j}-{i}',[]).append((r,g))
    assert len(groups)==9
    stats = {}
    for key,group in groups.items():
        n = len(group)
        assert n==len({g['id'] for _,g in group})==len({r['id'] for r,g in group})
        assert {g["id"] for r,g in group}=={g["yoked"] for r,g in group}
        stats[key] = dict(n=n,read=sum(g['lesson']['error'] is not None for r,g in group),
             yoked_changed=sum(g['id']!=g['yoked'] for r,g in group),
             scores={k:compare(group,k) for k in ROLES})
    return dict(cpu=cpu,branches=branches,absent=absent,stats=stats,criteria=criteria(stats),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['cpu'],d['branches'],d['absent'])
    for i in range(3):
        s = d['stats'][f'{i}-{i}']
        print(i,s['n'],s['read'],s['yoked_changed'])
        for k,v in s['scores'].items():
            print(k,v['legal'],v['stable'],len(v['saved']),len(v['lost']),*[v['by'][j]['net'] for j in ('win','fault','left','right')])
