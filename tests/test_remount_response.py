import json
from pathlib import Path

import numpy as np

from scripts.continual import remount_response as testbed
from scripts.continual.adaptive_level_score import read, src


def test_hidden_switch_restoration():
    for g in range(4):
        a, b = testbed.curves(g)
        assert (a != b) == (g in (1, 2))
        assert np.all(np.asarray([a, b])[:, :, -1] == 1.)
        for j in range(0, 6, 2):
            s = testbed.FIRST+9*g+j
            assert testbed.launch(s)[1][0]*testbed.launch(s+1)[1][0] < 0.
        assert testbed.angle(g, 0) == testbed.angle(g, 4) != testbed.angle(g, 2)


def test_remount_preserves_schedule_and_history():
    actor = testbed.Driver()
    for g in range(4):
        block = json.loads((actor.ROOT/f'check-{g}.json').read_bytes())
        assert src.pins(list(map(Path, block['pins']))) == block['pins']
        for mode in actor.MODES:
            rows = read(actor.path(g, mode))
            assert [r['angle'] for r in rows] == [testbed.angle(g, j) for j in (0,1,2,3,4,5,8)]
            assert not any(t['started'] for t in rows[-1]['trace'])
            assert rows[0]['trace'] == read(actor.path(g, 'prior'))[0]['trace']
            if mode == 'learn':
                support = [r['cue']['support'] for r in rows]
                assert support == sorted(support) and support[0] == 0 and support[-1] > 0
