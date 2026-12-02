from collections import Counter
from types import SimpleNamespace

import numpy as np

from scripts.experimental.tt415_student_choices import Fit, Pair


def test_withdraw_same_receipt_and_do_not_rearm_until_public_award():
    q=np.zeros(6); ref=q.copy(); lo=q-2; hi=q+2; stride=q+.1
    r=Pair.__new__(Pair);r.experts=(SimpleNamespace(command=lambda *a:(np.zeros(6),None,0)),
                                  SimpleNamespace(command=lambda *a:(np.ones(6),None,0)))
    r.role=None;r.fit=SimpleNamespace(read=lambda k:(1,.20,6.));r.home=q;r.open=False;r.option=0
    r.dropout=0;r.time=0;r.far_total=0;r.outstanding=False;r.calls=Counter();r.picks=[]
    inbound=np.array([.1,-.3,1.,0.,-2.,.1]); outward=inbound.copy();outward[4]=2.
    def choose(x):return r.command(x,q,ref,stride,lo,hi)[0]
    assert np.all(choose(inbound)==1.)
    assert np.all(choose(outward)==0.)
    assert np.all(choose(inbound)==0.)
    r.award([-1,1])
    assert np.all(choose(inbound)==1.)
    assert np.all(choose(None)==1.) and np.all(choose(None)==1.) and np.all(choose(None)==0.)


def test_comparator_is_protected_when_local_evidence_is_sparse_or_tied():
    x=np.zeros((8,16)); k=np.zeros(16)
    assert Fit(dict(features=x,delta=np.ones(8))).read(k)[0]==1
    assert Fit(dict(features=x,delta=np.zeros(8))).read(k)[0]==0
    assert Fit(dict(features=x[:3],delta=np.ones(3))).read(k)[0]==0
