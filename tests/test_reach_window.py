import numpy as np
from scripts.continual import reach_window_score as score


def test_matches_reference_and_selection():
    r = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in r['pins'].items())
    assert score.decision(r['rows'])==r['decision']
    for i in range(4):
        d = score._read(score.ROOT/f'case-{i}.json.gz')
        v = iter(score._read(score.ROOT/f'verify-{i}.json.gz')['rows'])
        for case in d['rows']:
            row = score.grade(case)
            m = case['meta']
            assert row['id']==m['id']
            assert 0<m['first']<=m['cue']
            u = np.array(case['commands'])[case['index']]
            n = len(case['targets'])
            assert n==24 and u.shape==(73,72,5) and abs(u).max()<=.8
            for j,k in enumerate(('first','cue'),1):
                t = m[k]
                np.testing.assert_array_equal(u[1+j*n:1+(j+1)*n,:t],np.tile(u[0,:t],(n,1,1)))
            selected = score.proof.select(case)
            if selected is not None:
                check = next(v)
                assert check['index']==selected and check['id']==m['id']
                assert check['clean']==score.teacher.phase.clean(check['evidence'])
        assert next(v,None) is None


def test_disallow_changed_delivery():
    row = dict(targets=[dict(cost=1.)],award=[[True]*3]*4,
               same=[True,True,True,False],blocked=[[],[],['touch'],[]])
    assert score.proof.select(row)==1
    row['same'][1] = False
    assert score.proof.select(row) is None
