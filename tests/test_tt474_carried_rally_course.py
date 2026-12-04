import numpy as np
from scripts.experimental import tt474_carried_rally_course as c


def test_memory_is_shared_by_observation():
    key=np.zeros(21)
    rows=c.add([], [dict(key=key.tolist(),move=2)])
    rows=c.add(rows, [dict(key=key.tolist(),move=3)])
    assert len(rows)==1
    field=c.Field.__new__(c.Field)
    field.keys=np.array([r["key"] for r in rows])
    field.labels=np.array([3])
    assert field.recall(key+.01)==3
    assert field.recall(key+10)==-1


def test_opening_is_not_a_free_paid_stroke():
    field=c.Field.__new__(c.Field)
    field.paid=field.far=field.tick=0
    field.notice([dict(kind="legal_return",side=1)])
    assert field.paid==field.far==0
    field.notice([dict(kind="legal_return",side=-1),dict(kind="legal_return",side=1)])
    assert (field.far,field.paid)==(1,1)
