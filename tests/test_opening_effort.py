from copy import deepcopy
import json

import pytest

from scripts.continual import opening_effort_score as score


@pytest.mark.parametrize('mode',score.MODES)
def test_reconstruct_complete_rate_feedback(mode):
    for g in range(4):
        p = score.cap.path(g,'mixed') if mode=='base' else score.sim.path(g,mode)
        observed = score.verify(score.read(p),mode)
        check = json.loads((score.ROOT/f'check-{g}.json').read_bytes())['proof'][mode]
        assert observed=={k:check[k] for k in observed}


def test_guarded_motion_log_mismatch_rejected():
    z = deepcopy(score.read(score.sim.path(0,'approach'))[:1])
    first = next(t for t in z[0]['trace'] if t.get('effort'))
    first['effort']['rates'][2] += 1
    with pytest.raises(AssertionError):
        score.verify(z,'approach')


def test_score_on_aligned_reads():
    data = [json.loads((score.ROOT/f'check-{g}.json').read_bytes()) for g in range(4)]
    rows = [r for d in data for r in d['rows']]
    assert len(rows)==28 and len({r['seed'] for r in rows})==len(rows)
    stats = json.loads((score.ROOT/'results.json').read_bytes())['stats']
    for k in score.MODES:
        assert score.summary(rows,k)==stats[k]
        assert not stats[k]['held'] and not stats[k]['excess']
