from scripts.continual import wrist_clock as study


def test_stationary_or_missing_marks_preserve_prior():
    q = [[1.]*5 for _ in range(50)]
    assert study.estimate(q,[])==50
    assert study.estimate(q,[[i/30,2.,1.] for i in range(4,50)])==50


def test_background_clock_matches_public_replay():
    d = study.load(study.ROOT/'results.json',set())
    for group in d['data']:
        for r in group['rows']:
            assert study.estimate(group['q'],r['frames'])==r['estimate']
            assert study.estimate(group['q'],r['frames'],False)==r['joints']
            assert r['stationary']==50
    assert d['summary']==study.grade(d['data'])
