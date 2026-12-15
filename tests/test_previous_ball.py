import numpy as np
from scripts.continual import body_start as start,body_start_score as body
from scripts.continual import previous_ball as run,previous_ball_score as replay


def test_donor_is_another_launch_on_same_side():
    states = [dict(side=s,time=t,launch=k,pose=np.array([t]))
              for k,s,t in [(1,1,.3),(1,1,.31),(3,-1,.311),(4,1,.49),(5,-1,.38)]]
    ids = start.alternatives([dict(index=i) for i in range(5)],states)
    assert ids[1][2]==3 and ids[2][2]==4
    assert all(k[3]==2 for k in ids.values())


def test_original_replay_and_upper_bound():
    d = body.report()
    assert not d['passed']
    for panel in d['panels']:
        assert panel['invalid']==0
        p = panel['roles']
        assert p['oracle']['legal']['count']>=max(x['legal']['count'] for x in p.values())
        assert p['oracle']['stable']['loss']==0


def test_first_stable_alternative_and_controls():
    z,_ = run.prior.load(set())
    records = run.assign(z)
    assert len(records)==len({r['row'] for r in records})==32
    for r in records:
        y = z['outcome'][r['row']]
        assert y[0,0]
        stable = np.flatnonzero(y[1:4].all(1))
        assert r['alt']==(stable[0]+1 if len(stable) else 0)


def test_margin_omits_entire_launch_and_separate_uncovered_count():
    rows = []
    for i,(launch,old,new) in enumerate([(1,False,True),(1,False,True),(2,True,False),(3,False,True)]):
        def record(won):
            return dict(current=True,reply=True,next=won,hit=True,multi=False,repeated=False,fallback=False)
        rows.append(dict(index=[launch,0,i],launch=launch,rank=1,old=record(old),new=record(new),uncovered=i==1))
    g = replay.grade(rows)
    assert g['distinct']==2 and g['restored']==1 and g['margin']==0
    assert not g['gate']
