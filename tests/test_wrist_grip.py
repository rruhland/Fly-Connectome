from scripts.continual import wrist_grip as wrist
from scripts.continual.flight_lessons_score import load


def test_grip_feedback_takes_effect_on_next_observation():
    rows = [dict(inputs={'same':v},label=y) for v,y in [(2.,3.),(1.,None),(None,4.)]]
    applied = wrist.apply(dict(bias=0.,slope=1.),rows,'same')
    assert [r['online'] for r in applied]==[2.,2.,3.]
    assert [r['latest'] for r in applied]==[0.,3.,3.]
    assert [r['frozen'] for r in applied]==[2.,1.,0.]


def test_prior_fit_and_shifted_camera_comparisons():
    d = load(wrist.ROOT/'results.json',set())
    assert not {r['seed'] for r in d['train']}.intersection(r['seed'] for r in d['test'])
    assert wrist.fit(d['train'])==d['model']
    for r in d['test']:
        if r['j'] not in (4,5):
            assert r['inputs']['constant']==r['inputs']['reversed']
    assert wrist.grade(d['model'],d['test'])==d['results']
