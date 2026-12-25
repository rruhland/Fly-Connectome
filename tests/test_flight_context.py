import json
import numpy as np
from scripts.continual import flight_context as f


def test_read_before_update_and_ridge_scaling():
    m = f.Online()
    x = np.array([1.,3.,.5])
    np.testing.assert_array_equal(m.read(x),np.zeros(6))
    target = np.arange(6.)
    m.write(x,target*f.SCALE)
    np.testing.assert_allclose(m.read(x),np.minimum(target,4)*(x@x)/(9+x@x))


def test_extra_context_cannot_enter_inward_features():
    visible = [[0,.13-i*.08,1.3,0.,-4.,-.5] for i in range(5)]
    a = [[0.,1.1,.8,0.,2.,0.]]+visible
    b = [None]+visible
    cue = f.cam.flight(visible[0])[0]
    def pair(track,context):
        return f.key(track,[0.]*5,[0.]*5,1,cue,context)
    np.testing.assert_array_equal(pair(a,False),pair(b,False))
    assert not np.array_equal(pair(a,True),pair(b,True))


def test_followup_predictions_exclude_openings():
    d = json.loads((f.ROOT/'results.json').read_bytes())
    for seq in d['groups'].values():
        for row in seq:
            if not row['leg']:
                assert all(v==row['pred']['logged'] for v in row['pred'].values())
    assert f.screen(d['stats'],'inward','logged')['panels']==4
    assert f.screen(d['stats'],'context','inward')['panels']==0
