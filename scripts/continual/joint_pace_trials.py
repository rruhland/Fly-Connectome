"""CL929. Share the CL928 replay harness without editing the pinned study."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import first_move_trials as base, joint_pace as pace
from .first_move_trials import load, vision, move, teacher, memory, prior, ROLES

ROOT = Path('artifacts/cl929_joint_pace')


def inputs(files):
    files.update((Path(__file__), Path(pace.__file__), Path(base.__file__)))
    records = load(vision.ROOT/'results.json.gz', files)['result']['0']['rows']
    labels = {(r['id'], r['leg']): r for i in range(4)
              for r in load(base.states.states.ROOT/f'case-{i}.json.gz', files)['rows']}
    index = pace.predict(records, labels)
    assert len(index) == 113
    bank, excluded, _ = prior.training(files)
    cap = np.array(load(teacher.ROOT/'results.json', files)['cap'])
    return index, bank, excluded, cap


def proposals(arm, shift, bank, limits, ref, cap, request, record):
    f = np.array(request['choice']['f'])
    clock = 60*f[2]
    rev = request['revision']
    idx, w = memory.address(bank[0], f)
    code = w@bank[1][idx]
    distance, delta = move.correction(arm, shift, ref, code, f)
    active = distance > .055 and rev['length'] > 4
    batch, displacements = [], []
    for role in ROLES:
        name = dict(original='still', join='carry', teacher='carry', late_teacher='still').get(role, role)
        early, q, velocity = pace.begin(record['pred'][name], record['lead'], ref, limits)
        if role == 'original':
            later = base.replay(bank, f, ref, limits, rev)
        elif not active or role == 'join':
            later = pace.direct(bank, f, ref, q, velocity, limits, rev)
        elif role in ('teacher', 'late_teacher'):
            options = teacher.solve(arm, shift, q, cap, f, limits[:, :5])
            choice = min(options, key=lambda x: x['cost'])
            later = pace.finish(np.array(choice['code']), clock, q, q, velocity, limits)
        else:
            t = max(7., clock+code[10])
            v = code[5:10]
            travel = np.maximum(abs(code[:5]-4.*v), cap*(t-5.5))
            center = q+4.*v+1.5*velocity
            goal = np.clip(ref+code[:5]+delta, center-travel, center+travel)
            goal = np.clip(goal, *limits[1:, :5])
            later = pace.finish(np.r_[goal-ref, code[5:]], clock, ref, q, velocity, limits)
        batch.append(np.vstack((early, later)))
        displacements.append((q-ref).tolist())
    batch = np.stack(batch)
    difference = np.diff(batch, axis=1, prepend=0., append=0.)
    energy = (np.diff(difference, axis=1, prepend=0., append=0.)**2).sum((1, 2))
    return batch, dict(offset=distance, active=active, delta=delta.tolist(), displacements=displacements,
                       peak=abs(difference).max((1, 2)).tolist(), energy=energy.tolist())


if __name__ == '__main__':
    with patch.multiple(base, ROOT=ROOT, inputs=inputs, proposals=proposals):
        base.run(int(sys.argv[1]))
