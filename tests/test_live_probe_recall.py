import numpy as np
from scripts.continual import live_probe_recall_score as score


def test_public_measurement_and_recall():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert d['passed']==score.assess(d['paired'])
    for slot in range(4):
        games = score._read(score.ROOT/f'live-{slot}.json.gz')['games']
        observer = score.run.Mapping(set(),slot<2)
        for i,g in enumerate(games):
            reads = g['points'][0]['obs'][:5 if i else 33]
            counts = np.rint(np.stack([r[2] for r in reads])/score.run.memory.source.probe.COUNT).astype(int)
            observer.measure(counts)
            assert observer.n==g['history']==1
            for req in g['requests']:
                np.testing.assert_array_equal(req['transform'],observer.read())


def test_carry_comparisons():
    d = score._read(score.ROOT/'results.json')
    for p in d['paired']:
        for v in p.values():
            assert v['gain']==sum(r['delta'] for r in v['rows'])
            assert v['net']==len(v['saved'])-len(v['lost'])==v['first'][0]-v['first'][1]
        assert p['all']['gain']==sum(p[k]['gain'] for k in ('initial','ordinary','return'))
    assert all(a==b for group in d['reserves'] for _,a,b in group)
