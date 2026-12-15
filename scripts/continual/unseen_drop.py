"""CL072. Same table learner at new twists on a 12-second wrist-only drop."""
from contextlib import closing,contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import roll_scale_score as fit, first_roll as j
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl072_unseen_drop')
PLAN = ROOT/'PROTOCOL.md'
ANGLES = [.08,-.08,.16,-.16]
PROFILES = [dict(zip(('gravity','mass','paddle_mass','gain','drag'),p,strict=True)) for p in (
    (.93,1.09,1.21,.91,1.14),(1.07,.91,1.16,.87,.85),
    (1.09,.95,1.28,1.02,1.16),(.92,1.13,.97,.94,.90))]
CAP = 720
ROLES = ('scaled','frozen','nearest','none','exact')


def corrections(model,rgb):
    z = j.rel.p.describe(j.rel.v.cap.red(rgb))
    _,nearest,inv = fit.predict(model,z)
    scale = float(np.clip(.12*inv[0],-.18,.18)) if np.isfinite(z).all() else 0.
    return dict(scaled=scale,frozen=scale,nearest=float(.06*nearest),none=0.)


@contextmanager
def controller(amount):
    # CL070 multiplies the selected action by .12. Temporarily provide one
    # continuous value to this unchanged interface in this worker only.
    with patch.object(j,'CAP',CAP),patch.object(j.rel,'STEP',np.array([amount/.12])):
        yield


@contextmanager
def scene(slot):
    from scripts.experimental import tt19_so101 as body
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    with longer_neck(),patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+ANGLES[slot]):
        yield


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    model = fit.fit(*j.rel.p.practice())
    with scene(slot):
        guard = audit.audit_cad()
        w,other = [WristWorld(view='wrist',physics=PROFILES[slot]) for _ in range(2)]
    fit.sim.check(guard.model,ANGLES[slot]/.06)
    for m in (w.arena.model,other.arena.model,guard.model):
        for name in ('pos','quat','size'):
            np.testing.assert_allclose(getattr(m.geom('learner_racket'),name),
                                       getattr(guard.model.geom('learner_racket'),name))
        scale = 1. if m is guard.model else PROFILES[slot]['paddle_mass']
        np.testing.assert_allclose(m.body('learner_paddle').mass,[.115*scale])
        np.testing.assert_allclose(m.body('learner_wrist_camera').pos,[.006,.054,-.035])
        assert m.camera('tt19_wrist').fovy[0]==124.
    files = [Path(__file__),PLAN,fit.ROOT/'results.json',j.rel.ROOT/'results.json']
    files += [Path(o.__file__) for o in (fit,fit.sim,j,j.rel,j.rel.p,study,audit,j.s,j.s.base)]
    with closing(w),closing(other):
        first = None
        for role in ROLES:
            w.reset(31572000+slot)
            frame = w.rgb()['wrist']
            if first is None:
                first = frame.copy()
                moves = corrections(model,frame)
                moves['exact'] = ANGLES[slot]
                files.append(ROOT/f'first-{slot}.npz')
                np.savez_compressed(files[-1],rgb=first)
            np.testing.assert_array_equal(first,frame)
            mode = 'frozen' if role=='frozen' else 'carry'
            with controller(moves[role]):
                d = j.play(study,w,frame,0,mode)
                j.reissue(study,d)
            proof = j.s.base.verify(other,d['trial'],guard,audit)
            files.append(ROOT/f'{slot}-{role}.json.gz')
            _write(files[-1],dict(**d,amount=moves[role],method=role,proof=proof))
            print(slot,role,moves[role],d['trial']['score'],d['trial']['reason'],
                  round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
