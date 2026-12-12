"""Audit frozen table priors, first launches, and the next two awards."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from . import tt1750_changed_contact as P
from .tt4_transfer_trial import _hash,_read,_write


def trial(p,seed,key,arm):
    path = P.ROOT/f'{seed}-{arm}.json.gz'
    # Reuse the command reconstruction for the additional fixed-speed arm.
    with patch.multiple(P.T,PLAN=P.PLAN,ARMS=P.ARMS):
        z,r = P.C.check(path,dict(p,physics=p['physics'][key]),seed,arm)
    t = z['trial']
    assert z['profile']==key
    assert t['ticks']==len(z['history'])==len(t['actions'])
    assert t['ticks']==p['cap'][arm] or t['reason'] is not None
    b = [e for e in t['events'] if e['kind']=='bounce']
    assert len(b)==t['score']
    # A gap in the sequence ends the consecutive count even if a later
    # contact managed to lift the ball again.
    seq = []
    for i,e in enumerate(b,1):
        if e['index']!=i:
            break
        seq.append(e['rise']*1000)
    errors = [abs(v-p['target']*1000) for v in seq]
    assert bool(seq)==(r['rise_mm'] is not None)
    assert not seq or seq[0]==r['rise_mm']
    return z,dict(r,consecutive_mm=seq,errors_mm=errors,ticks=t['ticks'],
                  later_mm=mean(errors[1:3]) if len(errors)>=3 else None,
                  reason=t['reason'],gap_m=z['proof']['gap'])


def comparison(rows,field,arms):
    valid = all(r[a][field] is not None for a in arms for r in rows)
    if not valid:
        return None
    avg = {a:mean(r[a][field] for r in rows) for a in arms}
    wins = {a:sum(r['span_free'][field]<r[a][field] for r in rows)
            for a in arms if a!='span_free'}
    ties = {a:sum(r['span_free'][field]==r[a][field] for r in rows)
            for a in arms if a!='span_free'}
    return dict(mean_mm=avg,span_free_wins=wins,ties=ties)


def analyze():
    p = P.check()
    rows = []
    for seed,key in zip(p['seeds'],p['profiles'],strict=True):
        group = dict(seed=seed,profile=key)
        for arm in P.ARMS:
            sample,r = trial(p,seed,key,arm)
            if arm=='original':
                base = sample
            assert base['trial']['events'][0]==sample['trial']['events'][0]
            diff = next((i for i,(x,y) in enumerate(zip(base['trial']['actions'],
                                      sample['trial']['actions'])) if x!=y),None)
            n = min(len(base['history']),len(sample['history'])) if diff is None else diff+1
            assert base['history'][:n]==sample['history'][:n]
            group[arm] = dict(r,first_action_change=diff)
        rows.append(group)
    def stats(g):
        return dict(first=comparison(g,'error_mm',P.ARMS),
                    later=comparison(g,'later_mm',('original','span_free')))
    by_profile = {k:stats([r for r in rows if r['profile']==k]) for k in P.PROFILES}
    results = stats(rows)
    first, later = results['first'],results['later']
    primary = bool(first and first['span_free_wins']['original']>=6 and
             first['mean_mm']['span_free']<=.8*first['mean_mm']['original'] and
             all(s['first']['mean_mm']['span_free']<s['first']['mean_mm']['original']
                 for s in by_profile.values()))
    repeat = bool(later and later['mean_mm']['span_free']<=.8*later['mean_mm']['original'])
    return dict(protocol=_hash(P.PLAN),code=_hash(Path(__file__)),rows=rows,
                by_profile=by_profile,**results,primary_passed=primary,repeat_passed=repeat)


if __name__=='__main__':
    out = analyze()
    _write(P.ROOT/'summary.json',out)
    print(out['first'],out['later'],out['primary_passed'],out['repeat_passed'])
