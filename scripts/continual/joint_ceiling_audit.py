"""CL1789. Before-contact and full-window coupling from verified motion."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import joint_ceiling_coupling as study
from .joint_ceiling_coupling import ROOT, ROLES, native, score, check, trial

OUT = ROOT/'coupling.json'


def analyze(data, source):
    rows, pre, offsets, lost = [], [], [], []
    flags, axes = [], []
    stride = np.asarray(source['limits'])[0, :5]
    for row, base in zip(data['rows'], source['rows']):
        assert all(row[k] == base[k] for k in ('id', 'panel', 'leg'))
        batch, start = study.cross(base)
        assert start == row['after']
        flags.append(np.any(batch[0] != batch[1], axis=0))
        actions = [row['outcomes'][i] for i in row['ids']]
        for u, a in zip(batch, actions, strict=True):
            assert native.digest_array(u) == a['command']
            if a['legal']:
                assert a['hit'] and all(isinstance(v, bool) for v in a['shifts'])
        for idx in (0, 1):
            old, new = base['outcomes'][base['ids'][idx]], actions[idx]
            assert all(old[k] == new[k] for k in ('legal', 'shifts', 'hit', 'q'))
        if start is not None and actions[0]['hit']:
            dt = start-actions[0]['touch']
            offsets.append(dt)
            if actions[0]['legal'] and not base['outcomes'][base['ids'][3]]['legal']:
                lost.append([row['id'], row['leg'], dt])
        n = min(len(a['q']) for a in actions)-1
        hold = score.hold_window(np.stack(batch))
        if hold and hold.stop > n:
            hold = None
        record = dict(id=row['id'], leg=row['leg'], actions={})
        for name, u, a in zip(ROLES, batch, actions, strict=True):
            record['actions'][name] = dict(legal=a['legal'], hit=a['hit'],
                stable=a['legal'] and all(a['shifts']), **check.measure(a['q'], u, n, stride, hold))
        rows.append(record)
        if all(a['hit'] for a in actions):
            # Last complete interval ending strictly before the earliest touch.
            limit = min(n, int(np.ceil(min(a['touch'] for a in actions)-1.e-8))-1)
            assert limit >= 3
            pre.append([score.motion(np.diff(a['q'][:limit+1], axis=0)) for a in actions])
            axes.append(np.any(batch[0][:limit] != batch[1][:limit], axis=0))
    roles = {}
    for i, name in enumerate(ROLES):
        acts = [row['actions'][name] for row in rows]
        result = {k: sum(a[k] for a in acts) for k in ('hit', 'legal', 'stable')}
        result['motion'] = {k: score.aggregate([a[k] for a in acts]) for k in ('issued', 'measured')}
        result['pre'] = score.aggregate([a[i] for a in pre])
        result['hold'] = score.holds(acts)
        result['against'] = {k: score.pair(rows, name, 'ordinary', k) for k in ('legal', 'stable')}
        roles[name] = result
    measured = roles['ordinary']['motion']['measured']['rapid'][1]
    first = roles['ordinary']['pre']['rapid'][1]
    unchanged = not np.asarray(flags)[:, 1:3].any()
    return dict(n=len(rows), common_hits=len(pre), roles=roles, fixed_changes=np.sum(flags, axis=0).tolist(),
                fixed_pre_changes=np.sum(axes, axis=0).tolist(),
                shoulder=unchanged and roles['flex']['motion']['measured']['rapid'][1] < measured
                         and roles['flex']['pre']['rapid'][1] < first,
                smooth={name: check.smooth(dict(roles=roles), name) for name in ROLES[2:]},
                after=dict(comparable=len(offsets), before=int((np.array(offsets) < -1.e-8).sum()),
                           ticks=np.percentile(offsets, [0, 50, 100]).tolist(), lost=lost),
                nominal=sum(len(r['outcomes']) for r in data['rows']),
                shifted=sum(r['shifted'] for r in data['rows']))


def main():
    groups = {}
    for part, path in study.PARTS.items():
        data = score.read(path)
        assert all(native.digest(p) == v for p, v in data['pins'].items())
        groups[part] = analyze(data, score.read(trial.PARTS[part]))
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p)
            for p in (*study.PARTS.values(), Path(__file__))}
    complete = groups['early']['n'] == 228 and groups['cue']['n'] == 93
    report = dict(groups=groups, complete=complete, pins=pins,
                  shoulder=complete and all(v['shoulder'] for v in groups.values()), cpu=process_time())
    with OUT.open('x') as f:
        json.dump(report, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(report['shoulder'], process_time())
    for key, g in groups.items():
        print(key, {k: v for k, v in g.items() if k != 'roles'})
        for name, r in g['roles'].items():
            m = r['motion']['measured']
            print(name, r['legal'], r['stable'], r['pre']['rapid'], m['rapid'], m['normalized'])


if __name__ == '__main__':
    main()
