"""Score CL370 donor and recipient outcomes without pooling repeated conditions."""
from pathlib import Path
import sys
import numpy as np
from . import single_lesson_trials as trial
from .single_lesson_trials import job,ROOT,ANGLES,ROLES,digest,_read,_write


def summarize(group):
    def counts(role,pairs):
        saved,lost,robust = [],[],[]
        n = hit = paid = target = stable = 0
        for row,g in pairs:
            base = g['results']['frozen']
            v = g['results'][role]
            n += 1
            hit += v['hit']
            paid += bool(v['side'])
            target += v['side']==row['sign']
            stable += v['stable']
            if v['side'] and not base['side']:
                saved.append(row['id'])
                if v['stable']:
                    robust.append(row['id'])
            if base['side'] and not v['side']:
                lost.append(row['id'])
        return dict(n=n,hit=hit,legal=paid,stable=stable,target=target,saved=saved,lost=lost,robust=robust)
    good = [(r,g) for r,g in group if g['side']]
    bad = [(r,g) for r,g in group if not g['side']]
    used = [g for r,g in group if g['lesson']['error'] is not None]
    return dict(n=len(group),read=len(used),read_fault=sum(not g['side'] for g in used),
             med_angle=float(np.median([abs(g['lesson']['angle']-ANGLES[g['source']]) for g in used])) if used else None,
             scores={role:dict(**counts(role,group),after_win=counts(role,good),after_fault=counts(role,bad))
                     for role in ROLES})


def criteria(stats):
    scores = [stats[f'{i}-{i}']['scores'] for i in range(3)]
    def keep(k):
        return all(s[k]['legal']>=s['frozen']['legal']+2 and s[k]['stable']>s['frozen']['stable']
                   for s in scores[1:]) and len(scores[0][k]['lost'])<=1
    return dict(learned=keep('learned') and sum(s['learned']['legal']-s['reverse']['legal']
                  for s in scores[1:])>0,other={k:keep(k) for k in ('geometry','sign','wrist','oracle')})


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(trial.__file__)}
    assert job.bank()==_read(job.BANK)
    groups = {}
    cpu = branches = 0
    arm = body.Arm()
    for slot in range(3):
        d = trial.load(ROOT/f'trial-{slot}.json.gz',files)
        cpu += d['cpu']+_read(ROOT/f'live-{slot}.json.gz')['cpu']
        for r,(i,s,shot,u,meta) in zip(d['rows'],trial.cases(arm,slot,files),strict=True):
            assert (r['index'],r['id'],r['target'])==(i,shot['id'],slot)
            assert (r['original']['hit'],r['original']['side'])==(shot['hit'],shot['side'])
            np.testing.assert_array_equal(np.array(r['u'])[r['ix']],u)
            branches += r['branches']
            outcomes = {}
            for j,(g,m) in enumerate(zip(r['groups'],meta,strict=True)):
                assert all(g[k]==v for k,v in m.items())
                assert g['results']['frozen']==r['original']
                assert g['id']!=r['id']
                for k,role in enumerate(ROLES):
                    ix = r['ix'][j*len(ROLES)+k]
                    v = g['results'][role]
                    assert outcomes.setdefault(ix,v)==v
                    assert not v['stable'] or v['side']
                    assert not v['side'] or v['hit']
                    if not g['lesson']['error'] and role not in ('mean','oracle'):
                        assert v==r['original']
                groups.setdefault(f"{g['source']}-{slot}",[]).append((r,g))
    assert len(groups)==5 and all(len(g)==23 for g in groups.values())
    stats = {k:summarize(g) for k,g in groups.items()}
    return dict(cpu=cpu,branches=branches,stats=stats,criteria=criteria(stats),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['cpu'],d['branches'])
    for key in ('0-0','1-1','2-2','1-0','2-0'):
        stats = d['stats'][key]
        print(key,stats['read'],stats['read_fault'],stats['med_angle'])
        for k,s in stats['scores'].items():
            def net(g):
                return len(g['saved'])-len(g['lost'])
            print(k,s['legal'],s['stable'],len(s['saved']),len(s['lost']),len(s['robust']),net(s['after_fault']),net(s['after_win']))
