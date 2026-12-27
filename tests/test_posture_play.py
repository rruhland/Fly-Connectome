import copy
import json
from pathlib import Path

import pytest

from scripts.continual import posture_play_score as audit


@pytest.mark.parametrize('name', ['earlier', 'newer'])
def test_calibration_from_public_history(name):
    actor = audit.play.Driver(name)
    for g in range(4):
        block = json.loads((actor.ROOT/f'check-{g}.json').read_bytes())
        assert audit.src.pins(list(map(Path, block['pins']))) == block['pins']
        baseline = audit.read(actor.base.path(g, 'prior'))
        for mode in ('learn', 'once'):
            rows = audit.read(actor.path(g, mode))
            assert audit.audit(rows, mode) == block['proof'][mode]['preparation']
            assert rows[0]['trace'] == baseline[0]['trace']
            assert not any(t['started'] for t in rows[-1]['trace'])
            edited = copy.deepcopy(rows)
            for r in edited:
                r['angle'], r['contacts'], r['seed'] = None, [], -1
            assert audit.audit(edited, mode) == audit.audit(rows, mode)
            edited[2]['cue']['support'] += 1
            with pytest.raises(AssertionError):
                audit.audit(edited, mode)
