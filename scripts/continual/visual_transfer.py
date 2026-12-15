"""CL038. A table image memory applied to wrist-only first drops."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
import numpy as np
from scipy.spatial.transform import Rotation

from . import compact_switch as s, self_view as v
from .stand import read,digest

ROOT = Path('artifacts/cl038_visual_transfer')
PLAN = ROOT/'PROTOCOL.md'
CAP = 240
ROLES = ('nominal','carry','first','exact')
PROFILES = [
    dict(gravity=.93,mass=1.09,paddle_mass=1.21,gain=.89,drag=1.15),
    dict(gravity=1.09,mass=.94,paddle_mass=1.17,gain=.83,drag=.89),
    dict(gravity=1.06,mass=1.12,paddle_mass=.95,gain=1.07,damping=1.06),
    dict(gravity=.91,mass=.87,paddle_mass=1.29,gain=.94,stiffness=1.08)]


def setup_camera(world,rotation):
    cam = world.arena.model.camera('tt19_wrist')
    np.testing.assert_array_equal(cam.quat,[1.,0.,0.,0.])
    assert cam.fovy[0]==124.
    cam.quat[:] = np.roll(Rotation.from_matrix(v.RAYS@rotation@v.RAYS).as_quat(),1)


def registration(role,slot,table,first):
    if role=='nominal':
        return np.eye(3)
    if role=='carry':
        return np.array(table['rows'][slot]['estimate'])
    if role=='first':
        estimate,count = next(v.estimates(np.array(table['reference']),[first]))
        return estimate
    if role=='exact':
        return v.rotation(slot)
    raise ValueError(role)


def policy(study,limits,estimate):
    actor,command,_ = s.policy(study,limits,'three')
    link = actor.nominal.links[-1]
    actor.nominal = actor.nominal.remount(link.position,link.rotation@v.RAYS@estimate@v.RAYS)
    return actor,command


def reissue(study,data):
    actor,command = policy(study,data['limits'],np.array(data['estimate']))
    for (q,ref,sight),action in zip(data['history'],data['trial']['actions'],strict=True):
        np.testing.assert_array_equal(command(np.array(q),np.array(ref),sight),action)
    assert actor.bounce.state()==data['final']


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld,_sight
    from scripts.experimental.tt4_transfer_trial import _write
    table = read(v.ROOT/'results.json')
    assert table==v.report() and table['advance']
    with longer_neck():
        guard = audit.audit_cad()
        w,other = [WristWorld(physics=PROFILES[slot],view='wrist') for _ in range(2)]
    seed = 31538001+slot
    first = None
    with closing(w),closing(other):
        for world in (w,other):
            setup_camera(world,v.rotation(slot))
        for role in ROLES:
            w.reset(seed)
            frame = w.rgb()['wrist']
            if first is None:
                first = frame.copy()
                np.savez_compressed(ROOT/f'frame-{slot}.npz',rgb=first)
            np.testing.assert_array_equal(first,frame)
            estimate = registration(role,slot,table,frame)
            actor,command = policy(study,w.limits,estimate)
            # Independent evaluator check of actual vs reported orientation.
            observed = w.arena.data.camera('tt19_wrist').xmat.reshape(3,3)@v.RAYS
            estimated = actor.nominal.at(w.arena.joints).rotation.T
            error = v.radians_to_deg(estimated,observed)
            expected = v.radians_to_deg(estimate,v.rotation(slot))
            assert abs(error-expected)<.15,(error,expected)
            history,rgb = [],sha256()
            for j in range(CAP):
                image = frame if j==0 else w.rgb()['wrist']
                rgb.update(image.tobytes())
                b = _sight(image)
                sight = None if b is None else [*b.center,float(b.radius)]
                q = w.arena.joints.copy()
                ref = w.arena.data.ctrl[w._axes].copy()
                history.append([q.tolist(),ref.tolist(),sight])
                if w.step(command(q,ref,sight)):
                    break
            data = dict(role=role,trial=w.record(),history=history,rgb=rgb.hexdigest(),
                        final=actor.bounce.state(),estimate=estimate.tolist(),error_deg=error,
                        limits=np.array(w.limits).tolist(),plan=digest(PLAN))
            reissue(study,data)
            proof = s.base.verify(other,data['trial'],guard,audit)
            _write(ROOT/f'{role}-{slot}.json.gz',dict(proof=proof,**data))
            print(slot,role,error,data['trial']['score'],data['trial']['reason'],
                  round(process_time()-start,2),flush=True)
    _write(ROOT/f'time-{slot}.json',dict(cpu=process_time()-start,script=digest(Path(__file__))))


if __name__=='__main__':
    run(int(sys.argv[1]))
