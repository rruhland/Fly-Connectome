"""CL905. Play fresh complete streaks while only the simulator changes the grip."""
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import visual_prediction as learn, visual_prediction_deck as source, self_view
from .visual_prediction_deck import ROOT, DECK
from .visual_prediction import play, audit, ROLES
from .grip_play import game, live, job, engine

ANGLES=(0.,.19,-.18,0.,-.21,.17,-.17,0.)
CAMERA=self_view.c.ROOT/'protocol.json'
PRIOR=ROOT/'practice.json'


def save(file,data,files):
    job.worker._write(file,dict(data,pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


def practice():
    files={Path(learn.__file__),ROOT/'PROTOCOL.md'}
    start=process_time()
    fitted=learn.practice(files)
    print(fitted,flush=True)
    save(PRIOR,dict(fitted=fitted,cpu=process_time()-start),files)


def image(a,i):
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng([919050,i])
    mat=Rotation.from_rotvec(np.deg2rad(rng.uniform(-6.,6.,3))).as_matrix()
    delta=rng.uniform(-.004,.004,3)
    camera=a.model.camera('tt19_wrist')
    fov=float(camera.fovy[0])
    cfg=dict(job.worker._read(CAMERA)['camera'],vertical_fov_deg=124.)
    try:
        camera.fovy[0]=124.
        views=self_view.c.WristViews(mj,a,cfg,None)
        views.aperture=np.array(views.aperture)+views.axes@delta
        rgb=self_view.capture(mj,views,mat)
        assert rgb.shape==(288,384,3)
        return rgb
    finally:
        camera.fovy[0]=fov


def path(slot,index):
    return ROOT/f'play-{slot}-{index}.json.gz'


def frame_path(slot,index):
    return ROOT/f'wrist-{slot}-{index}.npz'


def block(slot,index,deck,agent,files):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed, tt19_so101 as robot
    core=sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start=process_time()
    plan=env.S.C.NEAR.source.PLAN
    ready=job.worker._read(plan)['ready']
    stand=game.cap.opening.live.base.stand
    angle=ANGLES[index]
    files.add(plan)
    files.update(Path(m.__file__) for m in (robot,stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,
                 env.S.V,feed,feed.measured()[0]))
    games,frames=[],[]
    with stand.arena_context(),patch.object(robot,'_BLADE_TWIST',robot._BLADE_TWIST+angle):
        env.S.C.worker([core])
        a,res=env.S.M.WORLD[0]
        play.blade_rotation.check_model(a.model,angle)
        a.max_steps=1000000
        launch=a.launch
        def start_game(*args,**kwargs):
            status=launch(*args,**kwargs)
            frames.append(image(a,i))
            agent.see(frames[-1])
            return status
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i in range(index*3,index*3+3):
                points,count=[],0
                agent.begin((-1,1)[i%2])
                while True:
                    card,shot=feed.serve(deck,i,len(points))
                    with patch.object(a,'launch',launch if points else start_game):
                        p=game.point(a,res,env,roi,agent,shot,card,ready,count,len(points),w.W)
                    agent.finish()
                    points.append(p)
                    count=p['closing_count']
                    if p['reason']=='arm_fault':
                        break
                lesson=agent.learn()
                games.append(dict(points=points,returns=count,requests=agent.requests,lesson=lesson))
                print(slot,i,count,lesson['prediction'],lesson['label'],flush=True)
    rgb=frame_path(slot,index)
    assert len(frames)==3
    np.savez_compressed(rgb,images=np.stack(frames))
    files.add(rgb)
    save(path(slot,index),dict(games=games,angle=angle,role=ROLES[slot],state=agent.state(),
         feeds_sha256=audit.digest(feed.motor.G.FEEDS),cpu=process_time()-start),files)


def prepare(slot,files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update((ROOT/'PROTOCOL.md',Path(__file__),game.motor.BANK,body.MODEL,engine.forecast.optics.gap.DATA,CAMERA))
    files.update(Path(m.__file__) for m in (source,play,learn,self_view,self_view.c,play.trial,play.trial.velocity_space,
            audit,play.blade_rotation,live,live.prior,live.base,live.base.fit,live.base.motor,live.revise,
            live.game.source,game,game.motor,game.credit_cue,game.motor.cam,play.tool_frame,play.tool_frame.sensor,
            play.tool_frame.sensor.optical,play.tool_frame.sensor.optical.sensor,body,engine))
    deck=audit.load(DECK,files)['deck']
    prior=audit.load(PRIOR,files)['fitted']
    train=live.base.fit.load(files)
    assert set(train[0][:,0]).isdisjoint(map(int,deck['fingerprints']))
    return deck,learn.Agent(train,body.Arm(),engine.load_shift(),prior,ROLES[slot])


def run(slot):
    files=set()
    deck,agent=prepare(slot,files)
    for index in range(len(ANGLES)):
        file=path(slot,index)
        if not file.exists():
            proc=get_context('fork').Process(target=block,args=(slot,index,deck,agent,files))
            proc.start()
            proc.join()
            if proc.exitcode:
                raise RuntimeError((index,proc.exitcode))
        state=audit.load(file,files)['state']
        agent.restore(state)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    practice() if sys.argv[1]=='practice' else run(int(sys.argv[1]))
