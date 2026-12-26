import pytest

from scripts.continual import fault_stability as job


def test_stable_requires_opposite_grades_at_every_height():
    rows = [dict(height=dz,carry=dict(legal=True),omit=dict(legal=False)) for dz in job.HEIGHTS]
    assert job.stable(rows)==dict(carry=True,omit=False)
    rows[1]['omit']['legal'] = True
    assert job.stable(rows)==dict(carry=False,omit=False)
    for row in rows:
        row['carry']['legal'] = False
        row['omit']['legal'] = True
    assert job.stable(rows)==dict(carry=False,omit=True)


def test_missing_or_repeated_comparison_is_invalid():
    rows = [dict(height=0.,carry=dict(legal=True),omit=dict(legal=False))]*3
    with pytest.raises(AssertionError):
        job.stable(rows)
    with pytest.raises(AssertionError):
        job.stable(rows[:1])


def test_perturb_after_observation_and_before_exchange():
    from types import SimpleNamespace as Obj
    import numpy as np

    seen = []
    def launch(shot,card):
        arena.ball = np.array([0.,0.,1.])
    def step(t,camera,q):
        seen.append(('read',arena.ball[2]))
        return None,None
    def exchange(u,other):
        seen.append(('exchange',arena.ball[2]))
        arena.events.append(dict(kind='legal_return',side=1))
        return None,None,False,False,None
    arena = Obj(launch=launch,exchange=exchange,joints=np.zeros(6),control_dt=1/60,
                events=[],partner=Obj(reset=lambda seed:None))
    actor = Obj(response=Obj(choose=lambda:0.))
    def command(*args):
        actor.selected = actor.response.choose()
        seen.append(('command',arena.ball[2]))
        return np.zeros(5)
    agent = Obj(player=actor,requests=[dict(tick=0)],step=command)
    roi = Obj(observer=lambda *a:Obj(step=step))
    env = Obj(S=Obj(MP=Obj(FAR_COMMAND=0)))
    rig = (None,None,np.ones(6),-np.ones(6),np.ones(6))
    p = dict(shot=None,card=dict(seed=0),obs=[[False,None,[0.]*5,[0.]*5]])
    data = job.respond(arena,rig,env,roi,[0.]*6,p,0,agent,.53,.001)
    assert data['legal'] and data['steps']==len(data['trajectory'])==1
    assert actor.response.choose()==0.
    assert seen==[('read',1.),('command',1.),('exchange',1.001)]
