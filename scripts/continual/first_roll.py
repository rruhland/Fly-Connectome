"""CL070. Use the table wrist action immediately on a wrist-only release."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import relative_action as rel, first_view as rig
from .live_score import digest,_read,_write

ROOT = Path('artifacts/cl070_first_roll')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','none','reverse','frozen')
PROFILES = [dict(zip(('gravity','mass','paddle_mass','gain','drag'),p,strict=True)) for p in (
        (.94,1.08,1.16,.90,1.12),(1.08,.93,1.23,.86,.87),
        (.90,.89,1.26,1.03,1.17),(1.06,1.10,.96,.95,.91))]
CAP = 240
s = rig.transfer.s


def memory():
    x,y,a,reward = rel.p.practice()
    ids = rel.group(x[:,0])
    preference = rel.learn(ids,a,reward)['shared'].argmax(-1)
    metric = rel.p.metric(np.vstack((x,y)))
    def choose(frame):
        q = rel.p.describe(rel.v.cap.red(frame))
        if not np.isfinite(q).all():
            return 0
        j = np.argmin(rel.p.distance(x,y,q,metric))
        return int(preference[ids[j]])
    return choose


def policy(study,limits,act,role):
    delta = np.zeros(6)
    delta[4] = .12*rel.STEP[act]*dict(carry=1,none=0,reverse=-1,frozen=1)[role]
    b_limits = np.array(limits,copy=True)
    b_limits[1:] += delta
    actor,command,_ = s.policy(study,b_limits,'three')
    b = actor.bounce
    step = b.step
    if role=='frozen':
        # Some inherited estimators fit gravity even with online=False.
        # Enforce constancy during individual command calculations as well.
        class Locked(type(b)):
            def __setattr__(self,key,val):
                if key not in ('g','gravity','bias','correction','e','trials'):
                    super().__setattr__(key,val)

            @property
            def bias(self):
                return np.zeros(2)
        b.__class__ = Locked
        b.online = False
    def aligned(x,q,ref):
        # At initialization q defines the desired level rest pose. Thereafter
        # use the corrected tool coordinate. Camera optics always use real q.
        u = step(x,q if b.start is None else q+delta,ref+delta)
        if role=='frozen':
            assert b.state()==dict(e=.8,g=9.81,bias=[0.,0.],trials=0)
        return u
    b.step = aligned
    return b,command


def state(b):
    return dict(**b.state(),drift=float(b.correction),slide=float(b.slide))


def reissue(study,data):
    b,command = policy(study,data['limits'],data['act'],data['role'])
    for (q,ref,sight),u in zip(data['history'],data['trial']['actions'],strict=True):
        np.testing.assert_array_equal(command(np.array(q),np.array(ref),sight),u)
    assert state(b)==data['final']


def play(study,w,frame,act,role):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    b,command = policy(study,w.limits,act,role)
    rgb,history = sha256(),[]
    for i in range(CAP):
        image = w.rgb()['wrist'] if i else frame
        rgb.update(image.tobytes())
        z = _sight(image)
        sight = None if z is None else [*z.center,float(z.radius)]
        q,ref = w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy()
        history.append([q.tolist(),ref.tolist(),sight])
        if w.step(command(q,ref,sight)):
            break
    return dict(act=act,role=role,history=history,trial=w.record(),rgb=rgb.hexdigest(),
                final=state(b),limits=np.array(w.limits).tolist())


def run(slot):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    choose = memory()
    files = [PLAN,Path(__file__),rel.ROOT/'results.json',rel.p.ROOT/'results.json']
    files.extend(Path(v.__file__) for v in (rig,rel,rel.p,study,audit,s,s.base))
    for twist in ([1,2,0] if slot<2 else [1,2]):
        with rig.assembly(twist):
            guard = audit.audit_cad()
            w,other = [WristWorld(physics=PROFILES[slot],view='wrist') for _ in range(2)]
        for m in (guard.model,w.arena.model,other.arena.model):
            rig.check(m,twist)
        with closing(w),closing(other):
            first = None
            for role in ROLES:
                w.reset(31570000+slot)
                frame = w.rgb()['wrist']
                if first is None:
                    first = frame.copy()
                    act = choose(frame)
                    files.append(ROOT/f'first-{slot}-{twist}.npz')
                    np.savez_compressed(files[-1],rgb=first)
                np.testing.assert_array_equal(first,frame)
                path = ROOT/f'{slot}-{twist}-{role}.json.gz'
                files.append(path)
                if role in ('reverse','none') and act==0:
                    data = dict(_read(ROOT/f'{slot}-{twist}-carry.json.gz'),role=role)
                    reissue(study,data)
                else:
                    data = play(study,w,frame,act,role)
                    reissue(study,data)
                    data['proof'] = s.base.verify(other,data['trial'],guard,audit)
                _write(path,data)
                print(slot,twist,role,act,data['trial']['score'],data['trial']['reason'],
                      round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
