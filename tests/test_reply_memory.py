import numpy as np
from scripts.continual import reply_choices as c,reply_score as s


def test_decision_before_writing():
    row = dict(packet=[0.,.4,.78,.2,2.7,-3.],ref=[0.]*5,first=[0.,.6,.95,.4,-2.,1.],
               onset=[.10386,-.55078,.78299,.35283,-3.3462,2.06],legal=False)
    mem = {k:c.brain.Memory(k!='camera') for k in c.ROLES}
    decisions,_ = c.predict(row,mem)
    assert not decisions['carry']
    c.teach(mem,row,False)
    use,_ = c.predict(row,mem)
    assert use['carry'] and use['errors'] and use['cold']
    assert not any(use[k] for k in ('wins','reset','frozen','reverse'))
    far = dict(row,ref=[1.]*5)
    use,_ = c.predict(far,mem)
    assert not use['carry'] and use['camera']
    assert not decisions['carry']


def test_prior_writes_use_current_reward_only_after_motion():
    row = dict(packet=[0.]*6,ref=[0.]*5,first=[0.]*6,onset=[0.]*6,legal=True)
    mem = {k:c.brain.Memory() for k in c.ROLES}
    c.teach(mem,row,True)
    assert all(len(m.items)==int(k!='cold') for k,m in mem.items())
    c.teach(mem,row,False)
    assert len(mem['wins'].items)==2 and len(mem['errors'].items)==1


def test_locked_choices_and_results():
    a = c.report()
    b = c._read(c.ROOT/'choices.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
    d = s.report()
    assert d==s._read(c.ROOT/'results.json')
    assert len(d['pooled']['manual']['saved'])<=d['ceiling']
