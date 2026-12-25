from scripts.continual import camera_phase as study


def test_clock_rebuilt_from_public_readings_only():
    d = study.load(study.ROOT/'results.json',set())
    assert study.grade(d['data'])==d['summary']
    assert study.infer([],[])==50.
    for p in d['data']:
        for r in p['rows']:
            assert study.infer(p['q'],r['frames'])==r['estimate']
