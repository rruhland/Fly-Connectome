import pytest
from scripts.continual import roll_settling_score as study


@pytest.mark.parametrize('law',study.LAWS)
def test_step_and_regrade(law):
    d = study.load(study.ROOT/'results.json',set())[law]
    assert study.replay_step(law)==d['step']
    assert (max(d['step'])>1.1)==(law=='ringing')
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for k,v in d['groups'].items():
        assert len(v)==16 and len(d['waits'][k])==8
        assert {r['offer'] for r in v}=={7,8,11,12}
