import numpy as np
from scripts.continual import body_games as live,body_credit as credit,opening_sample as sample
from scripts.continual import opening_sample_score as score


def test_reader_does_not_require_lesson_order():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    bank = live.lessons(set())
    a,b = (live.Reader(limits,v) for v in (bank,bank[::-1]))
    for reader in (a,b):
        reader.begin()
        reader.start(np.zeros(5))
    rng = np.random.default_rng(229)
    for j in range(25):
        data = [rng.normal(0,.01,5),np.zeros(5),rng.normal(0,.05,5)]
        for v,w in zip(a.act(*data),b.act(*data),strict=True):
            np.testing.assert_allclose(v,w,atol=1.e-12,rtol=0.)
    before = a.likelihood.copy()
    a.store()
    a.begin()
    np.testing.assert_array_equal(a.likelihood,np.ones_like(before))
    np.testing.assert_allclose(a.history[-1],before/before.sum(0))


def test_fixed_command_audit_and_held_opportunities():
    d = live.worker._read(credit.ROOT/'results.json')
    assert all(d[k]==v for k,v in credit.grade(d['data']).items())
    assert len(d['launches'])==12
    assert all(x['prefix']==0 for x in d['common'])


def test_sample_crosses_each_apparatus_with_every_motion():
    d = live.worker._read(sample.ROOT/'results.json')
    assert score.grade(d['rows'])=={k:d[k] for k in ('errors','passed')}
    for i in range(12):
        rows = [r for r in d['rows'] if r['i']==i]
        assert [r['drive'] for r in rows]==list(range(4))
        assert [r['drive'] for r in rows if r['scheduled']]==[live.ORDER[i]]
        for j,r in enumerate(rows):
            assert r['pred']['wrong']==rows[j^2]['pred']['bank']
