"""A pending native choice can change the court even when it never earns feedback."""
import numpy as np

from scripts.experimental.tt597_shared_live_feedback import shadow


class Book:
    def __init__(self):
        self.theta=np.zeros(1)
        self.P=np.zeros(1)
        self.n=np.zeros(1)
        self.history=[]

    def decision(self,x,explore,draw):
        k="field" if self.n[0] else "zero"
        return k,dict(used=k,explore=explore)

    def ingest(self,event):
        self.n+=1
        self.history.append(event)


def point(pending_arm):
    def visit(t,ordinal,arm):
        return dict(t=t,ordinal=ordinal,arm=arm,x=[1.],forced_neutral=False)
    return dict(card="card",shot="serve",point_index=0,opening_count=1,
                visits=[visit(2,0,"zero")],pending=visit(6,1,pending_arm),feedback=[dict(at=4)],
                point_cpu_s=2.,reason="won",motor={})


def test_pending_disagreement_discards_even_already_observed_feedback():
    book=Book()
    q=point("zero")
    assert shadow(q,"card","serve",0,1,0,[(False,0.)]*2,book) is None
    assert book.history==[] and book.n.tolist()==[0.]


def test_pending_decision_uses_the_targets_earlier_same_point_update():
    book=Book()
    q=point("field")
    acquired=shadow(q,"card","serve",0,1,0,[(False,0.)]*2,book)
    assert acquired["pending"]["choice"]["used"]=="field"
    assert acquired["visits"][0]["choice"]["used"]=="zero"
    assert book.history==[dict(at=4)] and book.n.tolist()==[1.]
    assert "choice" not in q["pending"]
