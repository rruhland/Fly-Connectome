import numpy as np
from scripts.experimental.tt471_online_body_examples import Memory, Receive


def award(side):
    return {"kind":"legal_return","side":side}


def test_one_credit_for_winning_shot_and_no_unplayed_next_label():
    labels=[]
    ledger=Receive(lambda paid,frames: labels.append((paid,len(frames))))
    ledger.events([award(1)])
    ledger.sample(np.zeros(9))
    ledger.events([award(-1),award(1)])
    ledger.sample(np.zeros(9))
    ledger.events([{"kind":"point","winner":1}])
    assert labels == [(True,1)]


def test_public_loss_and_no_feed():
    labels=[]
    ledger=Receive(lambda paid,frames:labels.append(paid))
    ledger.sample(np.zeros(9))
    ledger.events([award(1),{"kind":"point","winner":1}])
    assert labels == []
    ledger=Receive(lambda paid,frames:labels.append(paid))
    ledger.events([award(-1)])
    ledger.sample(np.zeros(9))
    ledger.events([{"kind":"point","winner":-1}])
    assert labels == [False]


def test_a_paid_state_protects_the_exact_action():
    zero=np.zeros(9)
    nearby=zero.copy()
    nearby[-1]=2.
    memory=Memory([[0,zero.tolist()],[1,nearby.tolist()]],np.ones((5,3)))
    assert np.any(memory.correction(zero))
    memory.update(True,[zero.tolist()])
    assert not np.any(memory.correction(zero))
