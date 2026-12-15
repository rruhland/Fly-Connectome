import numpy as np
from scripts.continual import optical_gap as g


def test_sensor_updates_after_success():
    mem = g.Sensor('carry')
    raw = np.array([[1.,0.,0.],[0.,0.,.1]])
    ix = np.arange(2)
    before = g.measure(ix,raw,mem.translation())
    mem.learn(raw,False)
    assert before==g.measure(ix,raw,mem.translation())
    mem.learn(raw,True)
    assert g.measure(ix,raw,mem.translation())['offset']==[0.,0.,0.]
    assert g.measure([],[],mem.translation()) is None


def test_current_legal_bit_cannot_affect_current_gap():
    class Arm:
        def pose(self,q):
            return np.zeros((len(q),6))
    w = dict(ticks=[dict(x=[.1,.2,.3,0.,-2.,0.],q=[0]*6)])
    credit = [dict(legal=False),dict(legal=True)]
    games = [dict(points=[dict(windows=[w,w],credit=credit)])]
    a = g.observe(games,Arm())
    credit[0]['legal'] = True
    b = g.observe(games,Arm())
    assert a[0]==b[0]
    assert a[1]['estimates']['carry']!=b[1]['estimates']['carry']
    assert a[1]['estimates']['none']==b[1]['estimates']['none']


def test_game_boundaries():
    carry,reset,freeze,latest = [g.Sensor(k) for k in ('carry','reset','frozen','latest')]
    for mem in (carry,reset,freeze,latest):
        mem.learn(np.full((1,3),.1),True)
        mem.start()
        mem.learn(np.full((1,3),.5),True)
    for mem,value in zip((carry,reset,freeze,latest),(.3,.5,.1,.5)):
        np.testing.assert_allclose(mem.translation(),value)


def test_signed_offsets_reproduce():
    d = g.report()
    assert d==g._read(g.ROOT/'results.json')
    assert not d['useful'] and not d['continuing']
    assert d['scores']['miss']['carry']['signs']==[[7,7],[6,6],[9,9]]
