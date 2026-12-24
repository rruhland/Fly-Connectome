"""CL744. Evaluator-only sensitivity of CL737 to assumed response and first flight."""
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import crossing_room as room, crossing_room_score as audit

ROOT = Path('artifacts/cl744_assumed_response')
FULL = .65
KERNEL = room.kernels
SOLVE = room.solve
ROLES = ('flip', 'flip_first', 'mean', 'fixed_frequency', 'common',
         'opening_time', 'omit_position', 'level', 'elasticity')


def response(role, age, world, swap):
    """Change only the planner's linear response, leaving actual dynamics intact."""
    gain = world.rig.blade_gain
    flex = world.flex
    if role == 'flip' or (role == 'flip_first' and len(world.hits) == 1):
        gain = FULL - gain
    if role in ('mean', 'fixed_frequency', 'common'):
        gain = FULL / 2
    if role in ('fixed_frequency', 'common'):
        flex = room.play.desk.optics.Flex(*room.play.desk.optics.oscillator())
    if role == 'common':
        swap = False
    model = SimpleNamespace(flex=flex, rig=SimpleNamespace(blade_gain=gain))
    return KERNEL(age, model, swap)


def forecast(role, world, cue):
    """Alter a solve input only. Never advance the copied object."""
    model = copy(world)
    model.ball = world.ball.copy()
    model.velocity = world.velocity.copy()
    g = room.G
    incoming = np.sqrt(model.velocity[2]**2 + 2*g*(model.ball[2] - .026))
    dt = (incoming + model.velocity[2])/g
    if role == 'opening_time' and len(world.hits) == 1:
        # Express the recorded lead in the solver's coordinates without
        # changing desired incoming speed, shaft position or outgoing goal.
        lead = cue['time'] - cue['at']
        model.velocity[2] = g*lead - incoming
        model.ball[2] = .026 + (incoming**2 - model.velocity[2]**2)/(2*g)
        model.ball[1] += (dt - lead)*model.velocity[1]
    elif role == 'omit_position':
        model.ball[1] = -dt*model.velocity[1]
    elif role == 'level':
        model.velocity[1] = model.ball[1] = 0.
    elif role == 'elasticity':
        model.elasticity = .8
    return model


def trial(row, role, step):
    assert role in ROLES

    def solve(world, swap, history, available, speed_only):
        cue = row['trace'][len(history)]['opening'] if len(world.hits) == 1 else None
        model = forecast(role, world, cue)
        return SOLVE(model, swap, history, available, speed_only)

    def kernels(age, world, swap):
        return response(role, age, world, swap)

    # Scoped to this sequential replay. CL737 stays unchanged.
    with patch.object(room, 'solve', solve), patch.object(room, 'kernels', kernels):
        result = room.trial(row, 'opening', step)
    commands = np.array(result['commands'])
    delta = np.diff(commands, axis=0, prepend=0.)
    assert abs(commands).max() <= room.LIMIT and abs(delta).max() <= 8*room.TICK
    assert not np.any(commands % room.TICK)
    for i, read in enumerate(row['trace']):
        if not read['started'] or read['stopped']:
            assert not delta[i].any()
    return result


def compare(rows, refs):
    metrics = {name: audit.contrast(rows, refs, length)
               for length, name in enumerate(('second', 'pair', 'triple'), 1)}
    metrics['flexible'] = [sum(audit.streak(r, k) for r in rows if r['flex']) for k in (1,2,3)]
    metrics['ready'] = sum(r['ready'] for r in rows)
    for key in ('actual', 'target'):
        metrics[key] = {k: audit.median(r[key][k] for r in rows)
                        for k in ('reversals', 'speed', 'jerk_per_speed')}
    metrics['triple_changes'] = [[r['seed'], int(r['flex']), r['sign'], int(audit.streak(r, 3))]
                                 for r, b in zip(rows, refs, strict=True)
                                 if audit.streak(r, 3) != audit.streak(b, 3)]
    return metrics


def main():
    start = process_time()
    archived, hashes = audit.load()
    rows = [r for i in range(4) for r in room.play.read(room.old.ROOT/f'part-{i}.json.gz')
            if r['role'] == 'early']
    assert len(rows) == 48
    refs = archived['opening']
    groups = dict(early=archived['original'], matched=refs)
    with room.play.engine('crossing_room') as step:
        for i, row in enumerate(rows):
            for role in ('original', 'opening'):
                assert room.trial(row, role, step) == archived[role][i]
        for role in ROLES:
            group = [trial(row, role, step) for row in rows]
            for j, (a, b) in enumerate(zip(group, refs, strict=True)):
                assert all(a[k] == b[k] for k in ('seed','flex','sign','mode','swap','gate','stopped'))
                if role == 'opening_time':
                    np.testing.assert_allclose(a['plans'][0]['requested'], b['plans'][0]['requested'])
                if role in ('fixed_frequency', 'common') and not a['swap']:
                    assert a == groups['mean'][j]
            groups[role] = group
            print(role, compare(group, refs)['triple'], flush=True)
    # Both combinations use the original opening when the chosen assumption is true.
    for flex, name in enumerate(('rigid', 'flexible')):
        groups[name] = [r if r['flex'] == flex else f for r,f in zip(refs,groups['flip'],strict=True)]
    metrics = {role: compare(group, refs) for role, group in groups.items()}
    delta = {role: compare(groups[role], groups[other]) for role,other in
             [('fixed_frequency','mean'), ('common','fixed_frequency')]}
    digests = {role: sha256(json.dumps(group, sort_keys=True, allow_nan=False).encode()).hexdigest()
               for role, group in groups.items()}
    output = dict(verified_original=len(rows), verified_opening=len(refs), inputs=hashes,
                  vs_matched=metrics, incremental=delta, trajectory_hashes=digests)
    (ROOT/'results.json').write_text(json.dumps(output, allow_nan=False, indent=2)+'\n')
    print('Python CPU seconds', process_time()-start)


if __name__ == '__main__':
    main()
