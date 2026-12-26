import json
import numpy as np

from scripts.continual import early_room as trial


def test_rebuilt_initial_control_and_earlier_prefix():
    rows = json.loads((trial.source.ROOT/'cl1434.json').read_text())['rows']
    for r in (rows[0],rows[10],rows[27]):
        for event in trial.EVENTS:
            tape,at = trial.play(r,event)
            np.testing.assert_array_equal(tape[0],r['commands'][0])
            assert (tape[:,:at]==tape[:1,:at]).all()
            if at is not None:
                change = tape[:,at,1:4]-tape[0,at,1:4]
                assert np.all(change*trial.DELTA[:,None]>=0)
                assert np.all(abs(change)<=abs(trial.DELTA[:,None]))


def test_empty_revision_is_never_assumed():
    r = json.loads((trial.source.ROOT/'cl1420.json').read_text())['rows'][0]
    for event in ('revision','rollover'):
        tape,at = trial.play(dict(r,update=None),event)
        assert at is None and np.all(tape==tape[:1])
