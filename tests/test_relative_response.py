from copy import deepcopy
import numpy as np
from scripts.continual import relative_response as run, relative_response_score as score


def test_reconstructed_trajectory_and_probe():
    d,v,x,states,_ = run.inputs()
    ids,other = run.PANELS.values()
    a,b,goals,slots,_ = run.trial(d,v,x,states[5],ids,other,3,-1,True)
    for role in ('carry','legal','illegal','frozen','reversed'):
        r = run.ROLES.index(role)
        model = deepcopy(states[5][1])
        def choose(i,offset,goal):
            valid = abs(offset+run.MOVES)<=3
            j = model.choose(tuple(z[i,valid] for z in x),goal)
            ix = np.flatnonzero(valid)[j]
            return int(offset+run.MOVES[ix]+3),ix
        def probe():
            return [choose(i,v[run.NEUTRAL,i],-1)[0] for i in other]
        np.testing.assert_array_equal(probe(),b[r,1,0])
        for t,(i,k,goal) in enumerate(zip(ids,slots,goals,strict=True)):
            act,j = choose(i,v[k,i],goal)
            assert act==a[r,1,t]
            observed = d['sides'][k,i,0,act]
            if role=='frozen' or role=='legal' and not observed or role=='illegal' and observed:
                continue
            if role=='reversed':
                j = run.REVERSE[j]
            model.observe(tuple(z[i,j] for z in x),goal,bool(observed),observed==goal)
        np.testing.assert_array_equal(probe(),b[r,1,1])


def test_pinned_choices_and_retention():
    result = score.report()
    saved = run._read(run.ROOT/'results.json')
    assert result['pins']==saved['pins'] and result['panels']==saved['panels']
    for p in result['panels'].values():
        assert not p['5']['criteria']['acquisition'] and not p['5']['criteria']['both']
        assert p['87']['criteria']['retention']
        for row in p['87']['shifted']['total'].values():
            assert row['initial']==row['survived']+row['displaced']
            assert row['target']==row['kept']+row['gained']
