"""Reconstruct every player action and report consecutive native credits."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from . import tt1751_changed_audit as A
from . import tt1790_sustained_transfer as R
from . import tt1792_drift_controls as X
from .tt4_transfer_trial import _hash,_read,_write


def report(z,r):
    t = z['trial']
    end = t['events'][-1]
    impacts = [e for e in t['events'] if e['kind']=='contact']
    assert [e['index'] for e in impacts]==list(range(1,len(impacts)+1))
    assert (end['kind']=='point')==(r['reason'] is not None)
    assert end.get('reason')==r['reason']
    # World horizontal offset, including any failed rim strike. The normal
    # on a rim collision is not the face normal so use the world y axis.
    offsets = [(e['impact'][1]-e['center'][1])*1000 for e in impacts]
    errors = r['errors_mm']
    return dict(r,count=len(errors),score=t['score'],cap_reached=r['reason'] is None,
                collider=end.get('collider'),impact_y_mm=offsets,
                alignment=impacts[-1]['alignment'] if impacts else None,
                mae10_mm=mean(errors[:10]) if len(errors)>=10 else None,
                missing_packets=[i for i,v in enumerate(z['history']) if v[0] is None])


def analyze(test=R):
    plan = _read(test.PLAN)
    groups = {}
    for seed,key in zip(plan['seeds'],plan['profiles'],strict=True):
        root = test.ROOT if test is R else test.ROOT/key
        with patch.multiple(R.P,ROOT=root,PLAN=root/'protocol.json',CAP=test.CAP,
                            PROFILES=test.PROFILES,ARMS=test.ARMS):
            p = R.P.check()
            assert p==dict(plan,seeds=[seed],profiles=[key]) if test is X else p==plan
            samples = {a:A.trial(p,seed,key,a) for a in test.ARMS}
        base = samples['game_free'][0]
        if test is X:
            d = _read(R.ROOT/f'{seed}-game_free.json.gz')
            assert d['trial']['events'][0]==base['trial']['events'][0]
        rows = {}
        for arm,(z,r) in samples.items():
            assert base['trial']['events'][0]==z['trial']['events'][0]
            diff = next((i for i,(u,v) in enumerate(zip(base['trial']['actions'],
                         z['trial']['actions'])) if u!=v),None)
            n = min(len(base['history']),len(z['history'])) if diff is None else diff+1
            assert base['history'][:n]==z['history'][:n]
            rows[arm] = dict(report(z,r),first_change_vs_game_free=diff)
        shared = min(v['count'] for v in rows.values())
        for row in rows.values():
            row['common_mae_mm'] = mean(row['errors_mm'][:shared]) if shared else None
        groups[key] = dict(seed=seed,common_flights=shared,rows=rows)
    return dict(protocol=_hash(test.PLAN),audit=_hash(Path(__file__)),helper=_hash(Path(A.__file__)),
                profiles=groups,all_span_reach_ten=all(
                    g['rows']['span_free']['count']>=10 for g in groups.values()))


if __name__=='__main__':
    for test in (R,X):
        out = analyze(test)
        _write(test.ROOT/'summary.json',out)
        for key,g in out['profiles'].items():
            for arm,r in g['rows'].items():
                print(key,arm,r['count'],r['ticks'],r['reason'],r['collider'],
                      r['mae10_mm'],r['common_mae_mm'],[round(y) for y in r['impact_y_mm']])
