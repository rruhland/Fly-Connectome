"""CL486–487. Match full games, outcomes, causal feedback and first changed write."""
from pathlib import Path
import sys
import numpy as np
from . import center_panel_score as checks, live_revision as job, episode_servo as motor
from .reply_value import ROOT as PRIOR, ALLOCATION, digest, _read, _write


def verify(folder, role, i, files):
    from scripts.experimental import tt1188_switch_witness as w
    paths = [folder/role/f'live-{i}.json.gz', folder/role/f'replay-{i}.json']
    files.update(paths)
    files.add(Path(w.__file__))
    data, proof = map(_read,paths)
    assert data['role']==role and len(data['games'])==24
    for v in data, proof:
        assert all(digest(k)==s for k,s in v['pins'].items())
    for g, record in zip(data['games'],proof['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['points'][-1]['closing_count']==g['returns']
        assert len(g['requests'])==g['returns']+1
        for p,check in zip(g['points'],record,strict=True):
            assert w.digest_json(p['events'])==check['events']
            assert w.digest_json(p['placements'])==check['placements']
            assert p['closing_count']==check['count']['closing']
    return data['games'], data['cpu']+proof['cpu']


def feedback(games, mode):
    updates, offers = [], []
    for i,g in enumerate(games):
        if mode=='reset':
            updates.clear()
        obs = [r for p in g['points'] for r in p['obs']]
        for j,r in enumerate(g['requests']):
            t = r['tick']
            row = r['revision']
            count = 0
            for v in reversed(obs[:t+1]):
                if v[1] is None or v[1][4]>=-.85:
                    break
                count += 1
            assert count==row['length']
            assert r['history']==len(updates)
            x,y = np.zeros(3),np.zeros(3)
            if updates:
                x,y = map(np.stack,zip(*updates))
            fitted = float(np.clip((x*y).sum()/(1.+(x*x).sum()),0.,1.5))
            np.testing.assert_allclose(fitted,row['gain'],atol=1e-12)
            delta,weight = job.revise.change(obs[t][1],obs[t+job.revise.K][1])
            np.testing.assert_array_equal(delta,row['delta'])
            assert weight==row['weight']
            if count<=4:
                offers.append(dict(i=i,j=j,t=t,won=j<g['returns'],n=count,changed=row['changed'],
                                   gain=row['gain'],weight=weight,dt=float(delta[2])))
            else:
                assert not row['changed']
            if 'later' in row:
                k = row['learned_at']
                assert k>=job.revise.K
                label = job.revise.cam.measurement([v[1] for v in obs[t:t+k+1]])
                assert k==label[0]
                np.testing.assert_array_equal(label[1],row['later'])
                if mode!='unit':
                    updates.append((weight*delta[:3]/job.revise.SCALE,
                                    (label[1][:3]-r['choice']['f'][:3])/job.revise.SCALE))
        assert g['history']==len(updates)
    return offers


def summary(games):
    s = checks.statistics(games)
    s.update(halves=[sum(s['scores'][i:i+12]) for i in (0,12)],
             third=sum(v>=3 for v in s['scores']))
    return s


def better(stats, comparison, role):
    s,old = stats[role],stats['original']
    return s['median']>old['median'] and s['zeros']<=old['zeros'] and comparison['without_best']>0


def report(servo=False):
    study = motor if servo else job
    root = study.ROOT
    files = {Path(__file__),ALLOCATION,Path(study.__file__),Path(checks.__file__),
             Path(checks.earlier.__file__),Path(checks.audit.__file__),Path(checks.audit.timing.__file__),
             Path(checks.audit.audit.__file__)}
    games = {'original':verify(PRIOR, 'frozen', 1, files)[0]}
    cpu = 0.
    cases = [(3,'online')] if servo else list(enumerate(study.ROLES))
    if servo and all((root/r/f'replay-{i}.json').exists() for i,r in enumerate(study.ROLES)):
        cases = list(enumerate(study.ROLES))
    for i,role in cases:
        games[role],cost = verify(root,role,i,files)
        cpu += cost
    stats = {k:summary(v) for k,v in games.items()}
    for k,s in stats.items():
        print(k,*(s[f] for f in ('total','median','zeros','max','third','halves','opponent_misses','scores')))
    original = {k:checks.contrast(games[k],games['original'],False) for k in games if k!='original'}
    controls = {k:checks.contrast(games['online'],games[k],False) for k in games if k not in ('original','online')}
    for k,c in list(original.items())+list(controls.items()):
        print(k,c['delta'],c['without_best'],c['saved'],c['displaced'],sum(r['first'] is not None for r in c['rows']))
    out = dict(stats=stats,original=original,controls=controls,cpu=cpu)
    if servo:
        s = stats['online']
        n = games['online'][0]['requests'][0]['choice']['examples']
        for k in original:
            learned = 0
            for g in games[k]:
                if k=='reset':
                    learned = 0
                for r in g['requests']:
                    assert r['choice']['examples']==n+learned
                    if k!='frozen':
                        learned += 1
        out.update(examples=n,screen=s['total']>=60 and s['median']>=2 and s['zeros']<=4)
        if controls:
            out['learning'] = s['median']>2 and all(c['without_best']>0 and s['zeros']<=stats[k]['zeros']
                                                    for k,c in controls.items())
    else:
        offers = {k:feedback(games[k],k) for k in original}
        for k,c in original.items():
            for i,row in enumerate(c['rows']):
                if row['first'] is not None:
                    p,t = row['first']
                    tick = t+sum(len(v['obs']) for v in games[k][i]['points'][:p])
                    assert any(o['i']==i and o['changed'] and o['t']+job.revise.K<=tick for o in offers[k])
        out.update(short=offers,screen=better(stats,original['unit'],'unit'),
                   learning=better(stats,original['online'],'online') and all(
                   c['without_best']>0 and stats['online']['median']>=stats[k]['median'] for k,c in controls.items()))
        for k,v in offers.items():
            print(k,len(v),sum(o['won'] for o in v),sum(o['changed'] for o in v))
    print(out['screen'],out.get('learning'),cpu)
    _write(root/'results.json',dict(**out,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report('--servo' in sys.argv)
