import numpy as np
from scripts.continual.reply_value import Ledger


def test_failed_followup_only_debits_preceding_success():
    f = np.zeros(6)
    m = Ledger()
    for v in [True,True,False,False,True,False]:
        m.observe(f,1,v)
    assert m.scores==[1.,.5,0.,0.,.5,0.]
    assert m.link is None


def test_only_better_same_input_moves_gain_local_preference():
    m = Ledger(True)
    f = np.zeros(6)
    np.testing.assert_array_equal(m.preference(f),np.zeros(3))
    m.observe(f,-1,False)
    m.observe(f,1,True)
    m.observe(f+5,1,False)
    m.observe(f+5,-1,True)
    assert m.preference(f).argmax()==2
    assert m.preference(f+5).argmax()==0
    assert m.scores==[0.,1.,0.,1.]
