"""Compare ordered, matched assessment records. No training or simulator imports.

Run from the repository root with python -m scripts.continual.score. Without a
file, reproduce the historical audit. See docs/reconstruction/NEXT_SESSION.md.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


def _check(values):
    if not values or any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected a nonempty sequence of nonnegative, finite scores")


def _ids(keys):
    if any(not isinstance(key, str) or not key.strip() for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("Each assignment needs a unique nonempty string ID")


def compare(rows, early, target):
    """Compare complete scores by ordered start. Trajectories may diverge."""
    _check([target])
    if target <= 0 or type(early) is not int or not 1 <= early <= len(rows):
        raise ValueError("Supply a positive target and an early window within the panel")
    _ids([r['id'] for r in rows])
    roles = sorted(rows[0]['scores'])
    if 'carry' not in roles or len(roles) < 2:
        raise ValueError("Supply carry and at least one comparator")
    for r in rows:
        if sorted(r['scores']) != roles:
            raise ValueError("Missing or extra role on a matched start")
        _check(list(r['scores'].values()))

    def window(part):
        summary = {}
        for role in roles:
            v = [r['scores'][role] for r in part]
            delta = [r['scores']['carry'] - r['scores'][role] for r in part]
            summary[role] = dict(n=len(v), first=v[0], median=median(v), total=sum(v),
                                 zeros=v.count(0), reached=sum(x >= target for x in v))
            if role != 'carry':
                summary[role].update(
                    carry_higher=sum(x > 0 for x in delta), carry_lower=sum(x < 0 for x in delta),
                    carry_tied=delta.count(0), carry_total_delta=sum(delta),
                    carry_delta_without_best_pair=sum(delta)-max(delta) if len(v)>1 else None,
                    lost_target=[r['id'] for r in part if r['scores'][role] >= target > r['scores']['carry']],
                    gained_target=[r['id'] for r in part if r['scores'][role] < target <= r['scores']['carry']])
        return summary

    return dict(target=target, early=window(rows[:early]), full=window(rows))


def retention(probes, acquired_ids):
    """Reissue one decision per fixed input. Split practiced inputs from other prior skills."""
    _ids([p['id'] for p in probes])
    _ids(acquired_ids)
    seen = set(acquired_ids)
    groups = {k:dict(n=0, retained=0, failed_both=0, gains=[], losses=[]) for k in ('rehearsed','other')}
    for p in probes:
        a,b = p['before'],p['after']
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("Use true/false for each legal outcome")
        g = groups['rehearsed' if p['id'] in seen else 'other']
        g['n'] += 1
        if a == b:
            g['retained' if a else 'failed_both'] += 1
        else:
            g['gains' if b else 'losses'].append(p['id'])
    return groups


def assess(data):
    result = compare(data['starts'], data['early'], data['target'])
    if 'probes' in data or 'acquired_ids' in data:
        result['retention'] = retention(data['probes'], data['acquired_ids'])
    return result


def historical():
    """Adapters for prior controls. Reuse results, never spend a fresh assignment."""
    import numpy as np
    root = Path('artifacts')
    reports = {}
    for key in ('tt892_fresh_adjustment','tt905_confirmation'):
        roles = json.loads((root/key/'summary.json').read_text())['results']
        ids = roles['carry']['openings']
        starts = [dict(id=k, scores={}) for k in ids]
        matched = {}
        for role in ('carry','locked','cold','reset'):
            panel = roles[role]
            if ids != panel['openings']:
                raise ValueError('Control assignments differ')
            for row, score in zip(starts,panel['scores'],strict=True):
                row['scores'][role] = score
            if role == 'carry':
                continue
            changes = [c['legal'] for c in panel['changes'] if c['matched']]
            matched[role] = dict(saves=changes.count([True,False]), losses=changes.count([False,True]),
                                 same=sum(a==b for a,b in changes))
        reports[key] = dict(compare(starts,len(ids)//2,30), first_matched_changes=matched)
    with np.load(root/'tt2371_curriculum_exam/exam.npz') as f:
        # Compare the same earlier inputs under TT2051 and the final ordered memory.
        ids = f['prefix'][f['g']==0]
        y = f['paid'][f['g']==0]
        probes = [dict(id=str(k),before=bool(r[-1]),after=bool(r[0])) for k,r in zip(ids,y,strict=True)]
        with np.load(root/'tt2370_neighbor_curriculum/input.npz') as lessons:
            reports['tt2371_earlier'] = retention(probes, lessons['prefix'].tolist())
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file',nargs='?',type=Path)
    args = cli.parse_args()
    print(json.dumps(assess(json.loads(args.file.read_text())) if args.file else historical(),indent=2))
