import numpy as np
from scripts.continual.camera_recall_score import Memory,report,ROOT,_read


def test_only_update_selected_context():
    a = np.eye(8,dtype=bool)
    b = ~a
    m = Memory('context',a)
    m.observe(b,.05,None,False)
    assert len(m.keys)==1 and m.predict(b,.1)==.1
    m.observe(b,.05,.15,False)
    assert np.isclose(m.predict(b,-.05),.05)
    assert m.predict(a,.05)==.05
    m.observe(b,.05,.05,True)
    assert np.isclose(m.predict(b,-.05),0.)


def test_replay_grip_substitutions():
    r = report()
    assert r['groups']==_read(ROOT/'results.json')['groups'] and r['advance']
    assert all(g['scores']['context']['keys']==3 for g in r['groups'].values())
