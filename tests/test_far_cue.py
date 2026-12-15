from scripts.continual import far_cue as f


def test_one_chance_after_award():
    # Choose a rising pre-bounce flight read from a real flagged case.
    from pathlib import Path
    r = next(v for v in f._read(f.ROOT/'results.json')['results'][0]['cases'] if v['early'])
    w = f._read(Path(r['path']))['points'][r['point']]['windows'][r['k']-1]
    x = next(v[1] for v in w['anticipation'] if v[0]==r['early'][0])
    log = [[i,x] for i in range(10)]
    assert f.detect(log,2)[0][0]==7
    assert f.detect(log,None)[0] is None
    assert f.detect(log[:4]+log[5:],0)[0] is None
    assert f.detect(log[:3]+[[3,None]]+log[4:],0)[0] is None


def test_replay_early_guard():
    r = f.report()
    saved = f._read(f.ROOT/'results.json')
    assert r['passed'] and r['results']==saved['results'] and r['pins']==saved['pins']
    assert [q['selected']['high_lost'] for q in r['results']]==[12,10,10]
