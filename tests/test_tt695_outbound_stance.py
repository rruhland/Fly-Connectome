import numpy as np
from scripts.experimental import tt695_outbound_stance as T


class Base:
    def __init__(self):
        self.count = 0

    def command(self,*args):
        self.count += 1
        return np.full(6,-.2)


def test_stance_only_on_outbound_flight_until_reversal():
    b = Base()
    player = T.Wait(b,np.ones(5))
    def issue(y,v):
        x = None if y is None else [0.,y,1.,0.,v,0.]
        return player.command(x,None,np.zeros(6),np.ones(6),None,None)
    for y,v in ((-1.,-4.),(-1.,3.)):
        np.testing.assert_array_equal(issue(y,v),np.full(6,-.2))
    for y,v in ((-.5,3.),(None,None),(.7,2.)):
        np.testing.assert_array_equal(issue(y,v),np.r_[np.full(5,.35),-.2])
    for y,v in ((.8,-4.),(None,None),(-.3,3.)):
        np.testing.assert_array_equal(issue(y,v),np.full(6,-.2))
    assert b.count==8


def test_training_centers_all_four_reply_extrema_per_game():
    x = np.array([[[0.],[1.],[.5],[.5]],[[.5],[.2],[.6],[1.]]])
    assert T.stance(x)==dict(multi=[.55],one=[.25])
