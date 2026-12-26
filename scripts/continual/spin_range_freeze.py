"""CL1499. Reconstruct the old CL1495 selected actions before changing spin."""
import json
from pathlib import Path
import numpy as np

from . import common_opening_score as pilot
from .common_opening import fork, cue

ROOT = Path('artifacts/cl1499_spin_range')
PANELS = ('table', 'cl1420', 'cl1434')
ROLES = ('original', 'common', 'active', 'late', 'separate')
MENU = ROOT / 'witnesses.json'


def inputs(panel):
    source = json.loads((pilot.ROOT / (panel + '.json')).read_text())
    return zip(pilot.inputs(panel, set()), source['rows'], strict=True)


def unlogged(p, choices, test):
    """CL1495 didn't serialize late/separate indices. Recover only from its six old cases."""
    shape = choices.shape[:2]
    actions, index = np.unique(choices.reshape(-1, *choices.shape[2:]), axis=0, return_inverse=True)
    outcome = []
    for sign in pilot.SIGNS:
        margin = np.full(len(actions), np.inf)
        for delta in pilot.VARIANTS:
            params = p.copy()
            params[-4] = sign * p[-4] + delta
            keep = margin >= 0
            if not keep.any():
                break
            lift, rise, radius = test(params, actions[keep], limit=3)[:, 1, :3].T
            v = np.where((lift > .05) & (rise >= .045), 1000 * (.076 - radius), -1.)
            margin[keep] = np.minimum(margin[keep], v)
        outcome.append(margin[index.reshape(shape)])
    return np.array(outcome)


def extract(row, answer, test):
    assert row['seed'] == answer['seed']
    split = answer['second']
    entry = dict(seed=row['seed'], offer=answer['offer'], split=split, roles={})
    if split is None:
        return entry
    scores = answer['cases']['second']['robust']
    selected = entry['roles']
    if scores['common'] >= 0:
        selected['common'] = [scores['common_index']] * 2
    if scores['active'] >= 0:
        selected['active'] = [[scores['opening'], j] for j in scores['after']]
    if scores['separate'] >= 0:
        values = unlogged(np.array(row['params']), pilot.family(row, split), test)
        assert pilot.paired(values) == scores
        selected['separate'] = [list(map(int, np.unravel_index(v.argmax(), v.shape))) for v in values]
        if scores['late'] >= 0:
            selected['late'] = [[0, int(v[0].argmax())] for v in values]
    return entry


def freeze(test):
    files = {Path(__file__), ROOT / 'PROTOCOL.md'}
    result = {}
    for panel in PANELS:
        path = pilot.ROOT / (panel + '.json')
        files.add(path)
        pins = json.loads(path.read_text())['pins']
        assert all(cue.sha256(Path(f).read_bytes()).hexdigest() == digest for f, digest in pins.items())
        result[panel] = [extract(r, answer, test) for (r, _), answer in inputs(panel)]
    return dict(pins=cue.pins(files), panels=result)


if __name__ == '__main__':
    with fork.runtime() as runtime:
        print(json.dumps(freeze(runtime), sort_keys=True, indent=1))
