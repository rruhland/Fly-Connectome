import numpy as np
from scripts.continual import wrist_grid_score as s


def test_grid_opportunities_and_public_coverage():
    out = s.report()
    assert s._read(s.ROOT/'results.json')==out
    assert out['passed']==dict(first=True,earned=False,camera=True)
    for group in out['panels'].values():
        for phase in ('first','earned'):
            t = group[phase]['totals']
            assert t['contact']['stock']==t['contact']['joint']
            for key in t['legal']:
                assert t['contact'][key]>=t['legal'][key]>=t['stable'][key]
        a = group['camera']
        assert a['win'][1]==a['win'][2]
        assert max(a['p90'][1])<.024


def test_grid_contains_only_declared_actions_and_matches_prefix():
    d,_,_ = s.load()
    np.testing.assert_array_equal(s.ACTIONS[0],[0,0])
    assert set(map(tuple,s.ACTIONS))=={(i,j) for i in range(-2,3) for j in range(-1,2)}
    assert np.all(d['first']<= (d['index'][:,-1]==0))
    assert d['first'].sum()==80
    assert (d['index'][:,-1]>0).sum()==103
