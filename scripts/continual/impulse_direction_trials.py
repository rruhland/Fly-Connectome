"""CL301. Learn from public table trajectories and command an unseen first drop."""
from contextlib import closing,contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import impulse_direction as skill,color_drop as w,live_impulse as table,impact_readout as optical
from .color_drop import _read,_write,digest

ROOT = Path('artifacts/cl301_direction')
SEED = 31801000
CAP = 28


def learn(arm,slot):
    with np.load(optical.DATA) as z:
        ids = (z['a']==3)&(z['slot']==slot)
        return skill.practice(arm,zip(z['q'][ids],z['incoming'][ids],z['target'][ids,1],
                                      z['won'][ids],strict=True))


@contextmanager
def referee(a):
    # The velocity immediately after separation belongs only to the evaluator.
    departures = []
    contact = a._contacts
    def watch(incoming):
        active = a._touching
        contact(incoming)
        if active and not a._touching:
            departures.append(list(incoming))
    with patch.object(a,'_contacts',watch):
        yield departures


def direction(sign):
    return np.array([sign*np.sin(.055),0.,np.cos(.055)])


def issue(arm,offset,stride,goal,row):
    q,r = map(np.asarray,row)
    return skill.command(arm,q,r,stride,goal,offset)


def run(slot):
    sys.setrecursionlimit(5500)
    from scripts.experimental import tt1065_rotary_transfer as body,tt1063_bounce_replay as audit
    from scripts.experimental import tt1060_bounce_world as physics,tt1091_simultaneous_contact as check
    start = process_time()
    meta = optical.ROOT/'checks.json'
    assert _read(meta)['pins'][str(optical.DATA)]==digest(optical.DATA)
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,optical.DATA,meta}
    files.update(Path(m.__file__) for m in (skill,body,audit,physics,check,w,w.old,w.job,
                 w.world,w.old.fit.sim,w.drop.j.s.base,table,optical,w.venue))
    arm = body.Arm()
    angles,counts = learn(arm,slot)
    rows = []
    for profile,settings in enumerate(w.PROFILES):
        seed = SEED+slot*2+profile
        with patch.object(w.old,'ANGLES',table.ANGLES),w.old.scene(slot):
            guard = audit.audit_cad()
            worlds = [w.world.WristWorld(view='wrist',physics=settings) for _ in range(2)]
        a,b = worlds
        w.old.fit.sim.check(guard.model,table.ANGLES[slot]/.06)
        with closing(a),closing(b),patch.object(w.venue,'BALL_ORANGE',w.WHITE):
            for world in worlds:
                w.job.verify_camera(world.arena.model,guard,settings)
            stride = np.asarray(a.limits)[0,:5]
            for sign in (-1,1):
                goal = direction(sign)
                for role in skill.ROLES:
                    a.reset(seed)
                    history = []
                    with referee(a.arena) as velocity:
                        for _ in range(CAP):
                            obs = [a.arena.joints[:5].tolist(),a.arena.data.ctrl[a._axes][:5].tolist()]
                            history.append(obs)
                            cmd = issue(arm,angles[role],stride,goal,obs)
                            if a.step(np.r_[cmd,0.]):
                                break
                    trial = a.record()
                    for h,u in zip(history,trial['actions'],strict=True):
                        np.testing.assert_array_equal(issue(arm,angles[role],stride,goal,h),u[:5])
                    with referee(b.arena) as replayed:
                        proof = w.drop.j.s.base.verify(b,trial,guard,audit)
                    assert replayed==velocity
                    rows.append(dict(profile=profile,sign=sign,role=role,trial=trial,history=history,
                                    velocity=velocity,proof=proof))
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,angles=angles,
            counts=counts,stride=stride.tolist(),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
