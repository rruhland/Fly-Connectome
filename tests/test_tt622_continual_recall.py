import numpy as np

from scripts.experimental import tt622_continual_recall as T


def test_receipts_transfer_through_shared_but_not_unrelated_demonstrations():
    bank = T.Memory("carry")
    lessons = np.array([np.ones((5,5)),np.zeros((5,5)),np.zeros((5,5))])
    baseline = lessons.mean(0)
    bank.update(["a","b","c"],True)
    assert np.array_equal(bank.read(lessons,["a","b","c"])[0],baseline)
    assert np.all(bank.read(lessons,["a","d","e"])[0]>baseline)
    state = bank.state()
    bank.update(["a","b","f"],False)
    assert np.all(bank.read(lessons,["a","d","e"])[0]<baseline)
    assert np.array_equal(bank.read(lessons,["x","y","z"])[0],baseline)
    assert T.Memory("carry",state).state()==state and state["n"]==1
    assert bank.n==2 and bank.wins==1


def test_opening_and_serve_credit_do_not_train_late_recall():
    player = T.Player.__new__(T.Player)
    player.tick = 6
    player.paid = 0
    player.waiting = False
    player.updates = []
    player.active = None
    player.memory = T.Memory("carry")
    player.hear([1,-1,1])
    assert player.paid==1 and player.memory.n==0 and len(player.updates)==1
    player.active = dict(t=7,ids=["a","b","c"])
    player.tick = 30
    player.hear([-1,1])
    assert player.paid==2 and player.memory.n==1 and player.memory.wins==1
    assert player.updates[-1]["eligibility"]==["a","b","c"]


def test_frozen_weights_ignore_both_rewards():
    m = T.Memory("frozen")
    for reward in (True,False):
        m.update(["a","b","c"],reward)
    assert m.state()==T.Memory("carry").state()
