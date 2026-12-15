"""CL141. Learn how an optical blade axis maps to the observed contact response."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tool_view as source
from .tool_view import live,h,prior,_read,_write,digest

ROOT = Path('artifacts/cl141_visual_calibration')
PLAN = ROOT/'PROTOCOL.md'
drop = h.drops.job
old = drop.old
CAP = 240
SEED = 31642000
TOOLS = (.035,-.035,.195,-.195)
ROLES = ('carry','zero','signed','last','wins','faults','locked','exact')
PHYSICS = [dict(zip(drop.FIELDS,p,strict=True)) for p in (
    (.92,1.07,1.16,.93,1.15,.87,1.03,1),(1.08,.94,1.22,.91,.90,1.12,.97,2))]


def feature(rgb):
    red = prior.vision.v.cap.red(rgb)
    if not np.isfinite(prior.vision.describe(red)[0]):
        return None
    p,w = h.rays(red)
    center = w@p
    center /= np.linalg.norm(center)
    return h.angle(np.array([1.,0.,0.]),h.axis(p,w,center),center)


class Memory:
    def __init__(self):
        self.n = 0
        self.x = self.y = self.xx = self.xy = 0.

    def observe(self,x,y):
        if x is None or y is None:
            return
        self.n += 1
        dx = x-self.x
        self.x += dx/self.n
        self.y += (y-self.y)/self.n
        self.xx += dx*(x-self.x)
        self.xy += dx*(y-self.y)

    def predict(self,x):
        if x is None:
            return 0.
        slope = self.xy/self.xx if self.xx>1.e-12 else 0.
        return float(np.clip(self.y+(x-self.x)*slope,-.24,.24))


def train(files):
    models = {k:Memory() for k in ('carry','wins','faults')}
    checkpoints = []
    evidence = []
    last = 0.
    meta = live.ROOT/'results.json'
    files.add(meta)
    summary = _read(meta)
    assert all(digest(k)==v for k,v in summary['pins'].items())
    for slot,i in prior.BLOCK:
        path = live.folder(slot,'carry')
        info = path/'fixed.json'
        src = path/f'fixed-{i:02}.json.gz'
        files.update([info,src,path/f'grip-{i:02}.npz'])
        assert digest(info)==summary['pins'][str(info)] and digest(src)==_read(info)['files'][i]
        g = _read(src)
        x = feature(prior.frame(path,i,g))
        paid = [c['legal'] for *_,c in prior.s.packets(g)]
        record = dict(axis=x,before=models['carry'].predict(x),events=[])
        for n,t,event in g['impulse']['updates']:
            y = event['estimate']
            if y is None:
                continue
            models['carry'].observe(x,y)
            models['wins' if paid[n] else 'faults'].observe(x,y)
            last = y
            record['events'].append([n,t,y,paid[n]])
        evidence.append(record)
        if len(evidence) in (4,8,16):
            checkpoints.append(vars(models['carry']).copy())
    return models,last,evidence,checkpoints


def choose(frame,models,last):
    axis = feature(frame)
    values = {k:m.predict(axis) for k,m in models.items()}
    return dict(**values,zero=0.,signed=float(.12*np.sign(values['carry'])),last=last,locked=values['carry'])


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1061_wrist_bounce as world
    start = process_time()
    files = {PLAN,Path(__file__)}
    files.update(Path(o.__file__) for o in (prior,prior.vision,prior.vision.v.cap,h,live,prior.s,live.sensor,
                drop,old,drop.j,study,audit,world,drop.j.s,drop.j.s.base))
    models,last,samples,checkpoints = train(files)
    profile = PHYSICS[slot%2]
    with patch.object(old,'ANGLES',TOOLS),old.scene(slot):
        guard = audit.audit_cad()
        w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
    old.fit.sim.check(guard.model,TOOLS[slot]/.06)
    for m in (w.arena.model,other.arena.model):
        for name in ('pos','quat','size'):
            np.testing.assert_allclose(getattr(m.geom('learner_racket'),name),
                                       getattr(guard.model.geom('learner_racket'),name))
        np.testing.assert_allclose(m.body('learner_paddle').mass,[.115*profile['paddle_mass']])
        np.testing.assert_allclose(m.body('learner_wrist_camera').pos,[.006,.054,-.035])
        assert m.camera('tt19_wrist').fovy[0]==124.
    with closing(w),closing(other),patch.object(old,'CAP',CAP):
        for role in ROLES:
            w.reset(SEED+slot)
            frame = w.rgb()['wrist']
            if role=='carry':
                first = frame.copy()
                choices = choose(first,models,last)
                choices['exact'] = TOOLS[slot]
                path = ROOT/f'first-{slot}.npz'
                files.add(path)
                np.savez_compressed(path,rgb=first)
            np.testing.assert_array_equal(frame,first)
            mode = 'frozen' if role=='locked' else 'carry'
            with old.controller(choices[role]):
                d = drop.j.play(study,w,frame,0,mode)
                drop.j.reissue(study,d)
            proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
            path = ROOT/f'{slot}-{role}.json.gz'
            files.add(path)
            _write(path,dict(**d,amount=choices[role],method=role,proof=proof))
            print(slot,role,round(choices[role],4),d['trial']['score'],d['trial']['reason'],
                  round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
