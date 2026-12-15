import numpy as np
from scripts.continual import phase_response as task,phase_response_score as s


def test_retained_prefix_and_clipping():
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    u = np.full((12,5),.5)
    tapes = task.alternatives(np.zeros(5),u,5,limits)
    np.testing.assert_array_equal(tapes[0],u)
    assert (tapes[:,:5]==.5).all()
    np.testing.assert_allclose(tapes[1:,5],np.where(task.SIGNS[1:]==1,.8,0.))
    assert s.distinct(tapes).all()
    assert s.distinct(np.repeat(tapes[:1],3,axis=0)).tolist()==[True,False,False]


def test_altered_action_recount():
    d = s._read(s.ROOT/'results.json')
    actual = s.report()
    for r in (d,actual):
        r.pop('analysis')
    assert d==actual
    assert not d['advance'] and d['paired']['higher']==[20]
    assert d['forecast']['clean']['actions']==960 and d['missing']==[59]
