import numpy as np
import pytest

from scripts.experimental import tt473_induced_receives as t


def test_shared_second_feedback_uses_local_continuous_support_and_protects_paid_nearby():
    a=np.zeros(9);p=np.ones(9)
    f=t.Field(dict(samples=[dict(key=a,theta=[1.,0.],protected=False),
                            dict(key=p,theta=[0.,0.],protected=True)]))
    assert 0.<f(a)[0]<=.86
    assert np.array_equal(f(p),[0.,0.])
    assert np.array_equal(f(4*p),[0.,0.])
    assert f(.2*p)[0]>f(.5*p)[0]>=0.


def test_opening_prefix_cannot_be_changed_in_second_comparison():
    def point(action):
        return dict(trace={"first":[]},point=dict(actions=[action, [0.]*6, [1.]*6],
            events=[dict(kind="legal_return",side=1,time=0.),
                    dict(kind="legal_return",side=-1,time=.01),
                    dict(kind="legal_return",side=1,time=.025)]))
    a=point([0.]*6)
    b=point([0.]*6)
    b["point"]["actions"][-1]=[-1.]*6
    t.through_opening(a,b)
    with pytest.raises(AssertionError):
        t.through_opening(a,point([2.]*6))


def test_resume_normalizes_only_the_summary_count(tmp_path,monkeypatch):
    from scripts.experimental import tt473_induced_run as run
    from scripts.experimental.tt4_transfer_trial import _read
    f=tmp_path/"model.json"
    monkeypatch.setattr(t,"MODEL",f)
    data=dict(learned=np.int64(1),samples=[dict(key=[.15],theta=[-.36,0.])])
    run.write(f,data)
    assert _read(f)==dict(learned=1,samples=data["samples"])
    assert isinstance(data["learned"],np.int64)
