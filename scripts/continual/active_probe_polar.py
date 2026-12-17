"""CL389 post hoc diagnostic. What if the interface is assumed orthogonal?"""
import gzip
import json
import numpy as np

from .active_probe_trials import ROOT, TAPES, digest
from .active_probe import delivery_score


def check():
    result = json.loads((ROOT / 'results.json').read_text())
    assert digest(TAPES) == result['pins'][str(TAPES)]
    with gzip.open(TAPES) as f:
        desired = np.array([r['issued'][1] for r in json.load(f)['rows']])
    for key, sign in [('ordinary', 0), ('positive', 1), ('negative', -1)]:
        row = result['rows'][key]
        left, _, right = np.linalg.svd(row['estimate'])
        rotation = left @ right
        actual = np.eye(5)
        for i, j, angle in ((0, 4, .32 * sign), (1, 3, -.32 * sign)):
            c, s = np.cos(angle), np.sin(angle)
            actual[np.ix_([i, j], [i, j])] = [[c, -s], [s, c]]
        score = delivery_score(desired, rotation, actual)
        delta = np.array(score['by_tape']) - row['scores']['unchanged']['by_tape']
        print(key, score['rms'], 'helped', sum(delta < -1e-10), 'hurt', sum(delta > 1e-10))


if __name__ == '__main__':
    check()
