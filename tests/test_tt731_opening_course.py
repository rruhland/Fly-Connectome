import numpy as np
from scripts.experimental import tt731_opening_course as C, tt731_report as R


def test_prior_same_as_bounce_and_credit_signed():
    h = C._read(C.P.path(48))['results'][0]['history']
    j = C.B.when(h)
    args = [np.array(h[14+j][k]) for k in ('x','q','ref')]
    mem = C.Memory('carry')
    pulse = mem.pulse(*args)
    k = np.array(pulse['k'])
    z = np.array(pulse['z'])
    assert np.linalg.norm(z)>0
    np.testing.assert_array_equal(z@C.B.T.U.probes()[2:4,5,:], C.B.shift(h,C._read(C.B.MODEL),'bounce')[j])
    for role in ('reset','carry','frozen','drive'):
        for legal in (True,False):
            m = C.Memory(role)
            m.update(dict(pulse=pulse),legal)
            value = k@(m.w-mem.w)@z
            if role in ('carry','reset'):
                assert value>0 if legal else value<0
                assert m.n==1
            else:
                assert m.state()==mem.state()
            assert C.Memory(role,m.state()).state()==m.state()


def test_followups_do_not_reinforce_opening_credit():
    mem = C.Memory('carry')
    before = mem.state()
    mem.update(dict(action=1),True)
    mem.update(None,False)
    assert before==mem.state()


def test_no_promotion_for_high_total_only_or_tie():
    z = {k:dict(median=3,total=120,zeros=4) for k in ('stock',*C.ROLES)}
    z['carry'].update(total=300,zeros=1)
    assert not R.gate(z)['carry']
    z['carry']['median'] = 8
    assert R.gate(z)['carry']
    z['frozen']['median'] = 8
    assert not R.gate(z)['carry']
