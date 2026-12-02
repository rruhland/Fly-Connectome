from inspect import getsource
from textwrap import dedent

import numpy as np

from scripts.experimental.tt304_high_arc import BASE, high_option, inverse_departure, revised_source


def test_source_patch_leaves_verification_and_budget_unchanged():
    source=dedent(getsource(BASE))
    edited=revised_source(source)
    assert source.split('    delta = launch - v',1)[1].replace('scores = _flight_approx','scores = mechanics._flight_approx')==edited.split('    delta = launch - v',1)[1]
    assert 'verified >= 18' in edited
    assert source.split('    length =',1)[0]==edited.split('    launch, loft_diff =',1)[0]
    assert high_option('cell:-1,25,2') and not high_option('cell:-1,24,2') and not high_option('high')


def test_inverse_has_short_and_long_arc_and_causal_finite_outputs():
    p=np.array([[ .02,1.50,1.18],[.02,1.50,1.18]])
    target=np.array([.04,-1.18,1.26,3.5])
    v,loft=inverse_departure(p,target,np.array([.20,.20]),np.array([.018,.018]),np.array([0.,.21]),False)
    assert np.isfinite(v).all() and np.all(v[:,1]<0.) and np.all(loft==0.)
    assert v[0,2] < 0. < v[1,2]
    assert v[0,1] < v[1,1]
