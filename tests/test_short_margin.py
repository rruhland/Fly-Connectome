import json

import numpy as np
import pytest

from scripts.continual import short_margin as panel,fast_flights as fast
from scripts.continual import linked_impacts_score as link


def test_short_history_balance():
    for g in range(4):
        offers = list(panel.offers(g))
        assert len(offers)==9 and offers[-1][0][1] is None
        assert sorted(r[0][1] for r in offers[:-1])==sorted(panel.LEVEL*2)
        for a,b in zip(offers[:-1:2],offers[1:-1:2],strict=True):
            assert a[0][1:3]==b[0][1:3]
            assert panel.height(g,a[0][3])!=panel.height(g,b[0][3])
    for j in range(8):
        assert sorted(list(panel.offers(g))[j][0][1] for g in range(4))==list(panel.LEVEL)


def test_sensor_age_and_ball_height_in_each_scene():
    for g in range(4):
        with panel.setup(g):
            for (key,level,angle,j),place,wrist,offset in panel.offers(g):
                with panel.play.view(g,key,place,wrist,offset),panel.play.previous.ready.panel.mount(angle,level):
                    rig,camera = panel.play.sim.motor.prior.rig_for(key['mode'],key['flex'])
                    assert camera.age==pytest.approx(.001*panel.SIDE[g])
                    world = panel.play.sim.play.desk.World(rig,key['seed'],'drop')
                    assert world.ball[2]==panel.height(g,j)
                    if level is not None:
                        assert world.elasticity==level


def test_half_mass_includes_half_the_middle_and_retains_failures():
    assert fast.lower([.8,.4,.6])==pytest.approx(1.4/3)
    assert fast.lower([.7,.5,.4,.9])==pytest.approx(.45)
    assert fast.lower([.6])==.6
    with pytest.raises(ValueError):
        fast.lower([])
    with fast.setup(0):
        a,b,c = [fast.Memory(k) for k in fast.ROLES]
        x = a.predict()
        assert x==pytest.approx(b.predict())
        fixed = c.predict()
        for v in (a,b,c):
            v.response_law.observe(.48)
        assert a.predict()==pytest.approx((x+.48)/2)
        assert b.predict()==pytest.approx(.48)
        assert c.predict()==fixed


def test_linked_linearization_changes_speed_rows_only():
    gravity = -json.loads(open('artifacts/cl666_motion_frame/results.json').read())['symmetric'][0][3]
    def model(*args):
        n = int(np.ceil(args[-1]))
        return np.ones(5),np.ones((5,n*3))
    cue = dict(time=.5+1/30+2/gravity,rise=1.,ratio=.6)
    r = dict(opening=cue,effect=dict(n=0),obs=dict(now=0.),readout=dict(first=1.5))
    read = link.combine(model)
    v,a = read([r],None,None,6)
    assert v[0]==1 and np.allclose(v[1:],1.6)
    assert np.all(a[0]==1) and np.all(a[1:,:6]==1.6) and np.all(a[1:,6:]==1)
    r.update(effect=dict(n=1),readout=dict(first=0))
    v,a = read([r],None,None,6)
    assert np.all(v==1) and np.all(a==1)


def test_one_increment_remains_and_return_is_attainable():
    import subprocess
    from scripts.continual.mount_reserve_score import reference,STEP
    inputs = [[v,x,[0.,*[q*STEP for q in pose],0.],True]
              for v in (-10.,-4.,0.,5.,9.) for x in (-2.,0.,2.)
              for pose in ((-34,34,3),(-21,1,-7),(0,0,0),(34,31,28),(-33,-33,-34))]
    js = """
    const {target}=require('./scripts/continual/mount_reserve.cjs');
    const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(data.map(x=>target(...x))));
    """
    results = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(inputs).encode()))
    for r,(v,x,old,_) in zip(results,inputs,strict=True):
        assert r==reference(v,x,old)
        assert max(map(abs,r))<=26*STEP
        assert max(abs(np.subtract(r,old)))<=45*STEP


def test_repeated_matching_counts_distinct_seeds_and_includes_denials():
    from scripts.continual import desk_neighbors as tool
    rows = [dict(seed=1,active=[False,True,True]),dict(seed=2,active=[]),dict(seed=3,active=[False,True])]
    result = tool.grade(rows,{1,2})
    assert result['matched']==dict(n=2,second=1,pairs=1,hits=2)
    assert result['all']==dict(n=3,second=2,pairs=1,hits=3)
    with pytest.raises(ValueError):
        tool.grade(rows,{4})
    with pytest.raises(ValueError):
        tool.grade(rows+rows,{1})


def test_missing_lows_and_invalid_camera_times_are_visible():
    from scripts.continual import desk_neighbors as tool
    ref = dict(standard=dict(episodes={}))
    header = 'id,frame_ms,read_ms,gap_r,dx_r\n'
    assert tool.compare(header+'a,0,2,1,2\n',ref)['a']['matches']==[]
    with pytest.raises(ValueError):
        tool.compare(header+'a,4,1,1,2\n',ref)
    with pytest.raises(ValueError):
        tool.compare('id,x\na,1\n',ref)


def test_grip_ablation_keeps_body_learning_separate():
    from scripts.continual.grip_learning import Memory
    x = {'wrist':[0.]*6}
    label = dict(incoming=1.,adjusted=2.)
    with panel.setup(0):
        anchor,body = Memory('anchor'),Memory('startup')
        assert anchor.method=='carry' and body.method=='startup'
        for m in (anchor,body):
            m.update(x,{},label,[0.]*5)
        assert not anchor.direct.entries
        assert body.direct.entries==[(x['wrist'],2.)]
        assert anchor.shift()==body.shift()==0.
