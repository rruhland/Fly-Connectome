from collections import deque
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt570_motor_chart as C
from scripts.experimental.tt4_transfer_trial import _hash, _read


class ToyMotor:
    def __init__(self):
        self.observed = SimpleNamespace(sensor=SimpleNamespace())
        self.prior = SimpleNamespace(samples=deque(maxlen=7))
        self.onsets = []

    def command(self,x,q,r,*cal):
        self.prior.samples.append(x.copy())
        self.onsets.append(x[0])
        return np.r_[x[:3],q[:3]]


def test_zero_is_exact_and_nonzero_changes_only_current_motor_readout():
    x=np.array([.20,-.9,1.,.1,-3.,1.]);q=np.zeros(6);a=ToyMotor();b=deepcopy(a)
    assert np.array_equal(C.command(a,x,q,q,(),np.zeros(3),advance=True),b.command(x,q,q))
    trial=C.command(a,x,q,q,(),np.array([.5,0.,0.]),advance=True)
    b.command(x,q,q)
    assert trial[0]>.20
    assert np.array_equal(x,np.array([.20,-.9,1.,.1,-3.,1.]))
    assert a.onsets==b.onsets
    assert all(np.array_equal(x,y) for x,y in zip(a.prior.samples,b.prior.samples,strict=True))


def test_chart_cannot_assert_visibility_or_switch_phase_boundary():
    q=np.array([0.,-.56,.78,0.,-2.,.1]);x=C.bounded_input(q,[0.,-1.,-1.])
    assert x[1]>-.57 and x[2]>.77
    assert np.array_equal(x[3:],q[3:])
    assert C.bounded_input(None,[1,0,0]) is None
    q[4]=1.
    assert C.bounded_input(q,[1.,0.,0.]) is q


def test_archive_gate_preserves_denominators_and_entire_release_holdout():
    plan=C.recipe(); r=_read(C.OUT)
    assert r['protocol_sha256']==_hash(C.PLAN)
    assert len(plan['cases'])==len(r['rows'])==24 and not r['advance']
    assert r['reconstructed_repaired']==7 and r['reconstructed_paid']==9
    for a in r['rows']:
        if a['measured_rms2'] is None:continue
        assert a['case']['id']==a['trained_without_release']
        assert len(a['rows'])==a['exact']
