"""CL1789. Rebuild cue requests and compare only within matched preparation."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import joint_ceiling_wait as delay
from .joint_ceiling_wait import ROOT, study, native, score, check, trial

OUT = ROOT/'preparation.json'
MODES = ('prepared', 'wait', 'single')
ROLES = ('ordinary', 'flex')


def bank(files):
    samples = []
    for slot in range(4):
        path = ROOT.parent/f'cl908_intercept_memory/train-{slot}.npz'
        assert str(path) in files
        with np.load(path) as data:
            samples.append((data['keys'], data['coordinates']))
    return (*map(np.vstack, zip(*samples)), None)


def pair(row, rates, outcomes, step, end):
    common = min(len(a['q']) for a in outcomes)-1
    hold = score.hold_window(np.asarray(rates))
    if hold and hold.stop > common:
        hold = None
    actions = {}
    for name, u, a in zip(ROLES, rates, outcomes, strict=True):
        actions[name] = dict(legal=a['legal'], hit=a['hit'], stable=a['legal'] and all(a['shifts']),
                             **check.measure(a['q'], u, common, step, hold))
    changed = bool(np.any(rates[0][:common] != rates[1][:common]))
    gap = float(abs((rates[0][:end, 3]-rates[1][:end, 3]).sum()*step[3]))
    return dict(id=row['id'], leg=row['leg'], panel=row['panel'], actions=actions,
                gap=gap, changed=changed)


def summary(rows):
    roles = {}
    for name in ROLES:
        acts = [r['actions'][name] for r in rows]
        info = {k: sum(a[k] for a in acts) for k in ('legal', 'stable', 'hit')}
        info['motion'] = {k: score.aggregate([a[k] for a in acts]) for k in ('issued', 'measured')}
        info['hold'] = score.holds(acts)
        info['against'] = {k: score.pair(rows, name, 'ordinary', k) for k in ('legal', 'stable')}
        roles[name] = info
    large = [r for r in rows if r['gap'] > .01]
    return dict(n=len(rows), changes=sum(r['changed'] for r in rows), roles=roles,
                wrist_gap_mrad=(1000*np.percentile([r['gap'] for r in rows], [50, 90, 100])).tolist(),
                large=len(large), displaced_large=sum(r['actions']['ordinary']['legal'] and
                                                     not r['actions']['flex']['legal'] for r in large))


def main():
    data = score.read(delay.OUT)
    assert all(native.digest(k) == v for k, v in data['pins'].items())
    memories = bank(data['pins'])
    limits = np.asarray(data['limits'])
    rows = {key: [] for key in MODES}
    cases = zip(data['rows'], score.read(native.SOURCE)['rows'], score.read(study.PARTS['early'])['rows'],
                score.read(trial.PARTS['early'])['rows'])
    for r, old, crossing, plan in cases:
        assert all(r[k] == old[k] == crossing[k] == plan[k] for k in ('panel', 'id', 'leg'))
        rates = delay.tapes(memories, old, limits)
        assert list(map(native.digest_array, rates)) == r['commands']
        end = old['lead']+(plan['next_clock'] or plan['clock'])
        for key, i in (('wait', 0), ('single', 2)):
            until = end if key == 'wait' else old['lead']+plan['clock']
            rows[key].append(pair(r, rates[i:i+2], r['outcomes'][i:i+2], limits[0, :5], until))
        batch, _ = study.cross(plan)
        actions = [crossing['outcomes'][crossing['ids'][i]] for i in (0, 2)]
        rows['prepared'].append(pair(r, [batch[0], batch[2]], actions, limits[0, :5], end))
    scores = {}
    for name, records in rows.items():
        scores[name] = summary(records)
        scores[name+'_opening'] = summary([r for r in records if r['leg'] == 1])
        for panel in (914, 1102):
            group = [r for r in records if r['panel'] == panel]
            if group:
                scores[f'{name}_{panel}'] = summary(group)
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p) for p in (delay.OUT, Path(__file__))}
    result = dict(groups=scores, complete=len(rows['wait']) == 228, cpu=process_time(), pins=pins,
                  nominal=4*len(data['rows']),
                  shifted=sum(2*int(a['legal']) for r in data['rows'] for a in r['outcomes']))
    with OUT.open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(result['nominal'], result['shifted'], process_time())
    for name, g in scores.items():
        print(name, g['changes'], [(a['legal'], a['stable'], sum(a['motion']['measured']['rapid']))
                                   for a in g['roles'].values()])


if __name__ == '__main__':
    main()
