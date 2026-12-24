import pytest

from scripts.continual import attainable_credit_score as study
from scripts.continual.flight_lessons_score import load


@pytest.mark.parametrize('sign', [-1, 1])
def test_one_sided_evidence(sign):
    v = .1*sign
    bound = study.run.LIMIT*sign-v
    for one_sided in (False, True):
        assert study.run.constrain(sign, v, sign, one_sided) == (bound, True, not one_sided)
        assert study.run.constrain(sign, v, 0, one_sided) == (bound, True, True)
        assert study.run.constrain(0, v, sign, one_sided) == (0, False, True)


def test_lesson_history_and_fresh_baselines():
    d = load(study.ROOT/'results.json', set())
    for g in range(4):
        batch, old = [study.job.sim.play.read(root/f'part-{g}.json.gz') for root in
                      (study.ROOT, study.study.ROOT)]
        before = [r for r in old if r['role']=='broad']
        for k in study.ROLES:
            reports = study.check_history([r for r in batch if r['role']==k], before, k)
            assert reports == d['reports'][k][5*g:5*g+5]
    graded = study.grade(d['groups'], d['waits'], d['holds'])
    assert graded['passed'] == d['passed']
    assert graded['subsets'] == d['subsets']
    assert graded['contrasts'] == d['contrasts']
