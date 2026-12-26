import numpy as np
import pytest

from scripts.continual.cl1464_deadlines import UNIT,convert


def test_anchor_body_without_losing_steps():
    u = np.zeros((6,6))
    u[0,1] = .0001
    u[2,1:3] = [8*UNIT*60/5.2,-8*UNIT*60/5.2]
    q,clips = convert(u,np.array([0,30,-8,0,0]))
    np.testing.assert_array_equal(q[:,1:3],[[30,-8],[34,-16],[34,-16]])
    assert clips==2
    u[1,0] = .01
    with pytest.raises(AssertionError):
        convert(u,np.zeros(5))


def test_historical_and_current_inputs():
    import json
    from pathlib import Path
    from scripts.continual.cl1464_forks import ROOT, digest, summary
    result = json.loads((ROOT/'results.json').read_text())
    assert all(digest(Path(path))==value for path,value in result['pins'].items())
    assert sum(r['ticks'] for r in result['old'])==1984
    for panel in result['panels'].values():
        assert summary(panel['rows'])==panel['stats']
        assert all(r['motor'][1]['updates']>0 and r['motor'][2]['updates']==0 for r in panel['rows'])
        assert all(r['motor'][4]['travel']==0 for r in panel['rows'])


def test_primary_change_is_vertical():
    import json
    from scripts.continual.cl1464_forks import ROOT
    result = json.loads((ROOT/'results.json').read_text())
    for panel in result['panels'].values():
        for row in panel['rows']:
            for name in ('actual','reverse','still'):
                signed = row[name]['first'][1]
                np.testing.assert_array_equal(signed,row[name]['first'][6])
                assert signed[0]==row['actual']['first'][1][0]
