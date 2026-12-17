import numpy as np
from scripts.continual import probe_recall_score as score


def test_no_access_to_future_and_omitted_writes():
    models = score.job.controllers(set())
    rows = score._read(score.ROOT/'capture-0.json.gz')['rows']
    prefix = rows[1]['short']['counts'][:5]
    cold = models['short'].read(prefix,'short')
    np.testing.assert_array_equal(cold,models['soft'].read(prefix,'soft'))
    models['soft'].read(rows[0]['long']['counts'][:33],'soft')
    np.testing.assert_array_equal(cold,models['soft'].read(prefix,'omit'))
    assert not np.array_equal(cold,models['soft'].read(prefix,'soft'))
    assert len(models['soft'].memory)==1


def test_same_prefix_and_separate_starts():
    launch = set()
    for slot in (0,1):
        cap = score._read(score.ROOT/f'capture-{slot}.json.gz')
        assert all(score.digest(k)==v for k,v in cap['pins'].items())
        for r in cap['rows']:
            assert r['id'] not in launch
            launch.add(r['id'])
            assert r['long']['counts'][:5]==r['short']['counts'][:5]
            assert all(not v['violations'] and v['drift']<=2 for v in (r['short'],r['long']))
    assert len(launch)==43


def test_compare_context_returns():
    d = score._read(score.ROOT/'results.json.gz')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for panel,rows in zip(d['panels'],d['groups'],strict=True):
        assert panel=={k:score.summarize(v) for k,v in score.subsets(rows).items()}
        for r in panel.values():
            v = r['soft']
            for k in ('empty','short','near','omit'):
                assert r[k]['legal']+len(v[k]['saved'])-len(v[k]['lost'])==v['legal']
    assert all(d[k]==v for k,v in score.assess(d['panels']).items())
