"""CL1779. Reissue decisions and separately reconstruct wrist lesson retrieval."""
import math
import sys
from unittest.mock import patch

import numpy as np

from . import remount_response_score as base, wrist_recall_play as trial
from .remount_response_score import stable


def audit(rows, mode):
    """Evaluate every choice on its own preceding prefix, before measuring a label."""
    saved, gravity, lessons = [], [], []
    cross = norm = 1.
    last = 0.
    for row in rows:
        z = row['x']['wrist']
        cue = row['cue']
        anchor = cue['previous']
        distance = {i: float(np.linalg.norm((np.array(x)-z)/trial.scales()))
                    for i, x, _ in lessons if x is not None and z is not None}
        near = [i for i, d in distance.items() if d <= 1.]
        far = [i for i, d in distance.items() if d > 1.]
        gain = np.clip(cross/norm, .65, 1.35)

        def correction(selected):
            refs = [v for i, _, v in lessons if i in selected]
            n = min(len(refs), len(gravity))
            goal = 0.
            if n:
                delta = (anchor+np.median(refs)-np.median(gravity))/gain-anchor
                goal = delta**3/(delta**2+.04+.16/n)
            return n, float(np.clip(np.clip(goal, last-.8, last+.8), -1.5, 1.5))

        selected = [i for i, _, _ in lessons] if mode == 'pool' else near
        n, shift = correction(selected)
        wrong_n, wrong = correction(far)
        assert cue['support'] == n
        np.testing.assert_allclose([cue['shift'], cue['estimate']-anchor], shift, rtol=0, atol=1.e-12)
        saved.append(dict(selected=selected, n=n, distance=distance, shift=shift, gain=float(gain),
                          wrong=wrong, wrong_n=wrong_n))
        if mode == 'delete' and not near and z is not None:
            lessons.clear()

        # A side-camera reference plus a gravity estimate from completed optical arcs.
        side = row['leveling']
        prep = row['prefix']['prep'][-1]
        command, encoder = [sum(prep[k][1:4]) for k in ('issued', 'encoder')]
        angles = trial.model.resting_pitch
        parts = [v for marks, radius in angles.flights(row['detections'])
                 if (v := angles.component(marks, radius, False))]
        if parts:
            gravity.append(side['angle']-math.degrees(math.atan2(*np.sum(parts, axis=0))))
        if side['raw'] and (mode == 'pool' or z is not None):
            lessons.append((row['offer'], z, side['raw']['angle']-encoder-anchor))
        cross += command*encoder
        norm += command**2
        last = shift
    return saved


def first_difference(left, right):
    """Locate the earliest movement change after checking the common receipts."""
    for x, y in zip(left, right, strict=True):
        assert x['seed'] == y['seed']
        assert all(x[k] == y[k] for k in ('warm', 'idle', 'x'))
        for part, a, b in [('prep', x['prefix']['prep'], y['prefix']['prep']),
                           ('trace', x['trace'], y['trace'])]:
            for index, (l, r) in enumerate(zip(a, b, strict=True)):
                assert l['encoder'] == r['encoder']
                if part == 'trace':
                    assert l['obs'] == r['obs']
                if l['issued'] != r['issued']:
                    return dict(offer=x['offer'], part=part, index=index,
                                left=l['issued'], right=r['issued'])
                assert l['measured'] == r['measured']
        assert x['contacts'] == y['contacts']
    return None


def block(g):
    original = stable.check.compare

    def compare(group, batch, ends):
        items = original(group, batch, ends)
        for name, history in batch.items():
            delta = first_difference(history, batch['recall'])
            items[0][name]['first_difference_vs_recall'] = delta
            for row, item in zip(history, items, strict=True):
                stop = next((t['obs']['now'] for t in row['trace'] if t['stopped']), math.inf)
                eligible = [c for c in row['contacts'][1:] if c['time'] < stop]
                count = next((n for n, c in enumerate(eligible) if c['rise'] < .045), len(eligible))
                item[name].update(rises=count, encounters=len(eligible))
                assert count >= item[name]['hits']
        return items

    with (patch.object(stable.check, 'compare', compare), patch.object(stable, 'audit', audit),
          patch.object(base, 'active', trial)):
        stable.block(g, trial.Driver(), base.certify)


if __name__ == '__main__':
    block(int(sys.argv[1]))
