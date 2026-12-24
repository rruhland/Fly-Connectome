import json
import numpy as np

from scripts.continual import table_rhythm_score as score


def test_timing_did_not_preserve_active_hits():
    d=score.audit.load(score.ROOT/'results.json',set())
    assert d['scores']['cold']['all_active']==23
    for role in score.ROLES:
        s=d['scores'][role]
        assert score.compare(s,d['scores']['cold'],d['effects'][role],d['waits'][role])==d['checks'][role]
        assert d['checks'][role]==dict(smoother=False,retained=False,permission=True)
        assert s['all_active']==17 and s['target_hits']==0
        assert len(d['changed'][role])==10
    assert [sum(r['active']) for r in d['groups']['short']]==[sum(r['active']) for r in d['groups']['table']]


def test_adjacent_timing_is_matched_with_independent_readout():
    prior=json.loads(score.motion_prior.PRIOR.read_text())
    lags=score.motion_prior.prior(np.array(prior['lags']),'temporal')
    short=np.stack([np.eye(3)*lags[1,0,0]**i for i in range(len(lags))])
    np.testing.assert_array_equal(lags[:2],short[:2])
    assert not np.allclose(lags[2:],short[2:])
    rows=score.audit.load(score.study.path(0),set())['rows']
    for r in rows:
        count=score.dense.validate(r,lags if r['role']=='table' else short)
        assert (count>0)==(r['level'] is not None)
