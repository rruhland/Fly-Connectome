"""Check public commands, frozen first apex, paired survival and impact depth."""
from pathlib import Path
from statistics import mean

import numpy as np

from . import tt1840_optical_drift as L
from .tt4_transfer_trial import _hash,_read,_write


def sample(p,seed,key,arm,*,cohort=None,cls=None):
    if cohort is None:
        cohort = L.R if seed in L.ARCHIVE and arm=='span_free' else L
    path = cohort.ROOT/f'{seed}-{arm}.json.gz'
    z = _read(path)
    assert z['arm']==arm and z['profile']==key and z['protocol']==_hash(cohort.PLAN)
    state = _read(L.P.S.A.END)['end']
    state['bounce']['e'] = p['priors']['span']
    assert z['state']==state and state['bounce']['trials']==0
    t,proof = z['trial'],z['proof']
    assert t['seed']==seed and t['view']=='hybrid' and t['physics']==p['physics'][key]
    assert t['ticks']==len(t['actions'])==len(z['history'])<=L.CAP
    assert t['reason'] or t['ticks']==L.CAP
    assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
    # Regenerate the policy and its within-bout memory without any trial events.
    if cls is None:
        cls = L.Drift if arm=='drift' else L.P.T.Measured
    player = cls(np.array(z['limits']),L.P.S.W.CENTER,p['target'])
    player.lower,player.e = -.38,state['bounce']['e']
    for packet,u in zip(z['history'],t['actions'],strict=True):
        assert player.step(*(None if x is None else np.array(x) for x in packet)).tolist()==u
    assert player.state()==state['bounce']
    updates = getattr(player,'updates',[])
    events = t['events']
    credits = [e for e in events if e['kind']=='bounce']
    impacts = [e for e in events if e['kind']=='contact']
    assert len(credits)==t['score']==len(proof['verified'])
    assert [e['index'] for e in impacts]==list(range(1,len(impacts)+1))
    assert [e['index'] for e in credits]==[i for i,tick in proof['verified']]
    n = next((i for i,e in enumerate(credits) if e['index']!=i+1),len(credits))
    assert events[-1].get('reason')==t['reason']
    y = [float(1000*(e['impact'][1]-e['center'][1])) for e in impacts]
    heights = [e['rise']*1000 for e in credits[:n]]
    return z,dict(source=_hash(path),count=n,score=t['score'],gap_m=proof['gap'],
                  ticks=t['ticks'],reason=t['reason'],collider=events[-1].get('collider'),
                  censored=t['reason'] is None,impact_y_mm=y,rise_mm=heights,updates=updates)


def paired(p,seed,key):
    frozen,a = sample(p,seed,key,'span_free')
    adaptive,b = sample(p,seed,key,'drift')
    u,v = frozen['trial'],adaptive['trial']
    assert u['events'][:3]==v['events'][:3]
    apex = u['events'][2]
    assert apex['kind']=='bounce' and apex['index']==1
    diff = next((i for i,(x,y) in enumerate(zip(u['actions'],v['actions'])) if x!=y),None)
    assert diff is not None and diff>=apex['step']
    assert b['updates'][0]['tick']<diff
    assert frozen['history'][:diff+1]==adaptive['history'][:diff+1]
    shared = min(a['count'],b['count'])
    for r in (a,b):
        # Compare only shared credited contacts after the initial strike.
        y = r['impact_y_mm'][1:shared]
        h = r['rise_mm'][1:shared]
        r['depth_mae_mm'] = mean(abs(x-1000*L.offset()) for x in y) if y else None
        r['height_mae_mm'] = mean(abs(x-1000*p['target']) for x in h) if h else None
    return dict(seed=seed,profile=key,prior_release=seed in L.ARCHIVE,
                first_award_step=apex['step'],first_different_action_index=diff,
                shared_credits=shared,span_free=a,drift=b)


def analyze():
    p = L.check()
    rows = [paired(p,seed,key) for seed,key in L.JOBS]
    fresh = [r for r in rows if not r['prior_release']]
    counts = {arm:sum(r[arm]['count']>=10 for r in fresh) for arm in p['arms']}
    passed = counts['drift']>counts['span_free'] and all(
        r['span_free']['count']<10 or r['drift']['count']>=10 for r in fresh)
    return dict(protocol=_hash(L.PLAN),audit=_hash(Path(__file__)),rows=rows,
                fresh_ten=counts,passed=passed,desired_offset_mm=float(L.offset()*1000))


if __name__=='__main__':
    out = analyze()
    _write(L.ROOT/'summary.json',out)
    print(out['fresh_ten'],out['passed'])
    for r in out['rows']:
        for k in ('span_free','drift'):
            a = r[k]
            print(r['seed'],r['profile'],k,a['count'],a['ticks'],a['reason'],
                  a['collider'],a['depth_mae_mm'],a['height_mae_mm'],len(a['updates']))
