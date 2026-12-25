from scripts.continual import body_clock as study


def test_independent_camera_ages_and_ablations():
    d = study.load(study.ROOT/'results.json',set())
    baseline = study.load(study.prior.ROOT/'results.json',set())
    for group in d['panels'].values():
        assert study.grade(group['data'],baseline['summary']['overall']['bias'])==group['summary']
        for s in group['data']:
            points = study.coordinates(s['q'])
            for r in s['rows']:
                assert study.prior.infer(points,r['frames'])==r['estimate']
    assert not {p['seed'] for p in d['panels']['old']['data']}&{p['seed'] for p in d['panels']['new']['data']}
