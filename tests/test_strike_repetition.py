import numpy as np
from scripts.continual import strike_repetition as study


def test_rehearsal_fixed_point_and_axis_assignment():
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    ref = np.zeros(5)
    code = np.array([[.3]*5+[.014]*5+[21.7]])
    rates = study.teacher.tapes(code,3,ref,limits)
    trace = np.zeros((1,50,17))
    trace[:,1:,6:11] = np.cumsum(rates*limits[0],axis=1)
    out,e = study.revise(code,code,trace,ref,limits,False)
    np.testing.assert_allclose(out,code,atol=1.e-12)
    trace[:,:,6] -= .02
    for rotate in (True,False):
        out,e = study.revise(code,code,trace,ref,limits,rotate)
        np.testing.assert_allclose(out-code,.016*np.eye(11)[[int(rotate)]],atol=1.e-12)
    trace[:,21,6] = np.nan
    out,e = study.revise(code,code,trace,ref,limits,False)
    assert e==[None]
    np.testing.assert_array_equal(out,code)
