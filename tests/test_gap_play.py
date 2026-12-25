import json
import numpy as np
from scripts.continual import gap_play as run


def test_no_prediction_without_second_post_low_frame():
    seq = [(1000*t,t,z) for t,z in [(0.,10.),(.03,5.),(.06,2.),(.09,3.),(.12,4.)]]
    assert all(run.deadline(seq[:n],50,-450.) is None for n in range(len(seq)))
    early = run.deadline(seq,40,-450.)
    late = run.deadline(seq,60,-450.)
    assert early>.12 and np.isclose(early-late,.020)
    assert run.deadline(seq+[(150.,.15,2.1)],40,-450.)==early


def test_intervention_reaches_joint_writes_on_both_arms():
    data = json.loads((run.ROOT/'results.json').read_bytes())
    for k in run.ROLES:
        writes = data['writes'][k]
        assert len(writes)==32
        assert any(r['retimed'] and r['changes'] for r in writes)
        assert not any(r['allowed'] or r['wrote'] for r in data['waits'][k])
        assert len(data['waits'][k])==4
