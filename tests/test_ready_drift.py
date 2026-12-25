from scripts.continual import ready_drift as study


def test_ready_replay_uses_motion_or_preserves_age():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['data']).items())
    for r in d['data']:
        x = study.predict(r['q'],r['frames'],r['taps'],r['carry'])
        assert all(r[k]==v for k,v in x.items())
        if r['travel']<5:
            assert r['learned']==r['rigid']==r['carry']
