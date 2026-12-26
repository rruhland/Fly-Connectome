"""Active rate controller transfer and feedback, CL1639."""
import gzip
import json

import pytest

from scripts.continual import rate_feedback_score as run


@pytest.mark.parametrize('mode',run.sim.MODES)
def test_rate_actions(mode):
    for g in range(4):
        rows = json.loads(gzip.decompress(run.sim.path(g,mode).read_bytes()))
        d = json.loads((run.ROOT/f'check-{g}.json').read_bytes())
        check = run.verify(rows,mode)
        assert check['decisions']>0 and bool(check['updates'])==(mode=='instant')
        assert all(d['proof'][mode][k]==v for k,v in check.items())
        assert d['proof'][mode]['reissued']==525


def test_population():
    rows = [r for g in range(4) for r in json.loads((run.ROOT/f'check-{g}.json').read_bytes())['rows']]
    stats = json.loads((run.ROOT/'results.json').read_bytes())['stats']
    assert [stats[k]['hits'] for k in run.MODES]==[23,22,20,22]
    for mode in run.MODES:
        expected = run.prior.summary(rows,mode)
        assert all(stats[mode][k]==v for k,v in expected.items())
        assert not stats[mode]['held'] and not stats[mode]['excess']
        if mode!='base':
            assert not stats[mode]['jumps']
    assert [r['seed'] for r in rows if r['instant']['hits']>r['fixed']['hits']]==[157005]
    assert [r['seed'] for r in rows if r['instant']['hits']<r['fixed']['hits']]==[157023,157024]
