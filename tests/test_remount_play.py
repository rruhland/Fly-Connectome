import json
import subprocess

import numpy as np
import pytest

from scripts.continual import remount_play as study,remount_play_score as verify,turn_events
from scripts.continual.remount_play_score import STEP


def test_remount_and_ages():
    for g in range(4):
        with study.setup(g):
            items = list(study.offers(g))
            assert sorted(r[0][1] for r in items[:-1])==sorted(study.LEVEL*2)
            assert items[-1][0][1] is None
            a,b = study.ANGLES[g]
            assert a*b<0
            assert [r[0][2] for r in items]==[a]*3+[b]*3+[a]*3
            for (key,level,angle,j),place,wrist,offset in items:
                with (study.play.view(g,key,place,wrist,offset),
                      study.play.previous.ready.panel.mount(angle,level)):
                    rig,camera = study.play.sim.motor.prior.rig_for(key['mode'],key['flex'])
                    scene = study.play.sim.play.desk
                    side = scene.optics.Stream(rig,camera,False,key['seed'])
                    assert side.sensor.age==pytest.approx(study.age(g,j)*.001)
                    assert side.sensor.age>side.sensor.shutter/2
                    world = scene.World(rig,key['seed'],'drop')
                    assert world.ball[2]==study.height(g,j)
        assert [j for j in range(1,9) if study.age(g,j)!=study.age(g,j-1)]==[1,5]
        assert [j for j in range(1,9) if study.bias(g,j)!=study.bias(g,j-1)]==[2,7]


def test_recovery_even_if_feedback_limits_every_step():
    rng = np.random.default_rng(1170)
    poses = [[34,-34,0],[-34]*3,[34]*3,[0]*3]+rng.integers(-34,35,(200,3)).tolist()
    cases = [[angle,[0,*[STEP*v for v in pose],0],room] for pose in poses
             for angle in (-10.,0.,6.3) for room in (False,True)]
    code = """
    const {target}=require("./scripts/continual/remount_play.cjs");
    const {update}=require("./scripts/continual/return_motion.cjs");
    const rows=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(rows.map(([a,p,w])=>{
      const goal=target(a,p,w);
      for(let i=0;i<30;i++){
        const late=p.map((v,j)=>v-Math.sign(goal[j]-v));
        p=update("coordinated",goal,p,late);
      }
      return [p,goal];
    })));
    """
    data = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(cases),text=True))
    for (p,goal),(angle,last,room) in zip(data,cases,strict=True):
        assert p==goal==verify.reference(angle,last,26 if room else 18)
        assert max(abs(x-y) for x,y in zip(p,last))<=30*STEP


def test_rapid_turn_and_time():
    x = np.array([0,1,0,0,0,1,1,1,1,0],float)
    assert turn_events.turns(x)==([2,5,9],[5])
    assert turn_events.turns(.05*x)==([],[])
    block = [dict(i=i,issued=[0,v,0,0,0],measured=[0,v,0,0,0]) for i,v in enumerate(x)]
    events,fast = turn_events.inspect(block,[dict(time=4/30),dict(time=6/30)])
    e, = events
    assert e['after']==1 and e['lag']==0 and e['axis']=='shoulder' and fast['shoulder']==1


def test_shared_pitch_minimizes_residual_and_splits_only_when_needed():
    from scripts.continual.alignment_share_score import allocation
    rng = np.random.default_rng(1172)
    poses = [[34,-34,0],[-34]*3,[34]*3,[0]*3]+rng.integers(-34,35,(100,3)).tolist()
    cases = [[angle,[0,*[STEP*v for v in pose],0]] for pose in poses
             for angle in (-5.,0.,3.,7.1)]
    code = """
    const {target}=require("./scripts/continual/alignment_share.cjs");
    const rows=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(rows.map(([a,p])=>target(a,p))));
    """
    data = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(cases),text=True))
    for goal,(angle,last) in zip(data,cases,strict=True):
        assert goal==allocation(angle,0,last)
        expected = 3*STEP*max(-18,min(18,round(-angle/(3*STEP))))
        assert abs(sum(goal)-expected)<=abs(sum(verify.reference(angle,last,18))-expected)
        assert max(map(abs,goal))<=18*STEP
        assert max(abs(x-y) for x,y in zip(goal,last))<=30*STEP


def test_defer_only_a_reversal():
    from scripts.continual.quiet_gap_score import check_gaps
    code = """
    const {defer}=require("./scripts/continual/quiet_gap.cjs");
    console.log(JSON.stringify([[3,1,2],[-3,-1,-2],[3,-1,2],[-3,0,-2]].map(r=>defer(...r))));
    """
    assert json.loads(subprocess.check_output(['node','-e',code],text=True))==[3,-3,2,-2]
    def tick(x,active):
        return dict(started=True,stopped=False,readout=active,issued=[0,x*STEP,0,0,0])
    row = dict(seed=1,prefix=dict(origin=[0]*5),trace=[tick(0,True),tick(4,True),tick(4,False),tick(3,False)])
    assert check_gaps(row)==1
    row['trace'][2] = tick(3,False)
    with pytest.raises(AssertionError):
        check_gaps(row)


def test_full_episode_camera_age_includes_all_wrappers():
    """Inspect the sensor inside the episode after inherited clock adjustments."""
    from unittest.mock import patch
    from scripts.continual import changing_clock,short_margin

    class Captured(Exception):
        pass

    def observed(module,g):
        play = module.play
        ages = []

        def inspect(engine,group,item,last,learner):
            (key,level,a,j),place,wrist,offset = item
            with play.view(group,key,place,wrist,offset),play.previous.ready.panel.mount(a,level):
                rig,camera = play.sim.motor.prior.rig_for(key['mode'],True)
                stream = play.sim.play.desk.optics.Stream(rig,camera,False,key['seed'])
                ages.append(stream.sensor.age*1000)
            raise Captured

        with module.setup(g),patch.object(changing_clock.source.base,'episode',inspect):
            for item in module.offers(g):
                with pytest.raises(Captured),play.episode(None,g,item,None,module.Memory('wide')):
                    raise AssertionError
        return ages

    for g in range(4):
        assert observed(study,g)==pytest.approx([study.age(g,j) for j in range(9)])
        assert observed(short_margin,g)==pytest.approx(
            [short_margin.SIDE[g]+(-1)**g*v for v in (0,0,15,15,15,15,-12,-12,-12)])
