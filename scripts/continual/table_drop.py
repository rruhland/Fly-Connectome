"""CL086. Transfer a measured table tool rotation into a new wrist-only release."""
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import table_impulse as sensor,unseen_drop as old
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl086_table_drop')
PLAN = ROOT/'PROTOCOL.md'
CAP = 360
SEED = 31586000
ROLES = ('carry','zero','direction','wins','faults','frozen','exact')
FIELDS = ('gravity','mass','paddle_mass','gain','drag','friction','damping','delay_steps')
PROFILES = [dict(zip(FIELDS,p,strict=True)) for p in (
    (.91,1.10,1.18,.94,1.17,.88,1.02,1),
    (1.06,.92,1.26,.89,.91,1.12,.98,2),
    (1.10,1.06,1.14,.92,1.09,.94,1.01,1),
    (.95,.89,1.24,1.04,.86,1.06,.99,2))]
j = old.j


def memory(events):
    evidence = dict(carry=[],wins=[],faults=[])
    for estimate,won in events:
        if estimate is not None:
            evidence['carry'].append(estimate)
            evidence['wins' if won else 'faults'].append(estimate)
    values = {k:float(np.median(v)) if v else 0. for k,v in evidence.items()}
    return dict(**values,zero=0.,direction=float(.12*np.sign(values['carry'])),frozen=values['carry'])


def prior(slot,files):
    src = _read(sensor.DATA)
    files.add(sensor.DATA)
    assert all(digest(k)==h for k,h in src['pins'].items())
    records = [r for r in src['records'] if r['role']=='stay' and r['slot']==slot]
    folder = sensor.play.folder(slot,'stay')
    events = []
    for r,(key,w,p) in zip(records,sensor.windows(folder,None,files),strict=True):
        assert list(key)==r['key']
        events.append((r['estimate'],p['credit'][key[2]]['legal']))
    return memory(events)


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1061_wrist_bounce as vision
    files = {PLAN,Path(__file__)}
    files.update(Path(o.__file__) for o in (sensor,old,old.fit.sim,j,study,audit,vision,j.s,j.s.base))
    moves = prior(slot,files)
    with old.scene(slot):
        guard = audit.audit_cad()
        w,other = [vision.WristWorld(view='wrist',physics=PROFILES[slot]) for _ in range(2)]
    old.fit.sim.check(guard.model,old.ANGLES[slot]/.06)
    moves['exact'] = old.ANGLES[slot]
    for m in (w.arena.model,other.arena.model):
        for name in ('pos','quat','size'):
            np.testing.assert_allclose(getattr(m.geom('learner_racket'),name),
                                       getattr(guard.model.geom('learner_racket'),name))
        np.testing.assert_allclose(m.body('learner_paddle').mass,[.115*PROFILES[slot]['paddle_mass']])
        np.testing.assert_allclose(m.body('learner_wrist_camera').pos,[.006,.054,-.035])
        assert m.camera('tt19_wrist').fovy[0]==124.
    with closing(w),closing(other),patch.object(old,'CAP',CAP):
        for role in ROLES:
            w.reset(SEED+slot)
            frame = w.rgb()['wrist']
            if role=='carry':
                first = frame.copy()
                path = ROOT/f'first-{slot}.npz'
                files.add(path)
                np.savez_compressed(path,rgb=first)
            np.testing.assert_array_equal(first,frame)
            mode = 'frozen' if role=='frozen' else 'carry'
            with old.controller(moves[role]):
                d = j.play(study,w,frame,0,mode)
                j.reissue(study,d)
            proof = j.s.base.verify(other,d['trial'],guard,audit)
            path = ROOT/f'{slot}-{role}.json.gz'
            files.add(path)
            _write(path,dict(**d,amount=moves[role],method=role,proof=proof))
            print(slot,role,moves[role],d['trial']['score'],d['trial']['reason'],
                  round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
