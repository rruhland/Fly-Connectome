"""Local synthetic rehearsal. Never publish frames, native reference or registration."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import six_seconds as study,transfer_audit as audit
from .six_seconds import trials,sim,vision,interface

ROOT = Path('artifacts/cl466_staggered_preflight')


def lens(c):
    return dict(eye=c.eye.tolist(),rotation=c.rotation.tolist(),focal=float(c.focal))


def capture(slot,root):
    sys.setrecursionlimit(6000)
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    data,_ = audit.load(study.ROOT/f'online-{slot}.json.gz')
    assert base.digest(profile)==data['profile_sha256']
    case = (sim.design.Case,study.Changed)[slot](**data['case'])
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    records,reference = [],[]
    digest = sha256()
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile,data['rig'])
        render = a.rgb
        buffer = {}
        clock = lambda t:round(t*1.e9/60)
        def rgb():
            frames = render()
            t = len(reference)
            reference.append(np.array(a.arena.ball).tolist())
            if t%2==0:
                q = interface.pulses.sensor.encoder(a.arena.joints.copy())
                if t:
                    wrist = a._wrist.at((buffer['q']+q)*.5)
                    records.append(dict(file=f'{t-2}.npy',outside_ns=clock(t-2),wrist_ns=clock(t-1),
                        encoder_ns=clock(t-1),ready_ns=clock(t),wrist=lens(wrist),outside=buffer['lens']))
                buffer.update(q=q,outside=frames['left'].copy(),lens=lens(a._lenses['left']))
            else:
                np.save(root/f'{t-1}.npy',np.stack([buffer['outside'],frames['wrist']]))
            digest.update(frames['wrist' if t%2 else 'left'].tobytes())
            return frames
        cameras = vision.Cameras(a,'aligned')
        driver = study.snapshot.restore(slow=True)
        with patch.object(a,'rgb',rgb),patch.object(sim,'observe',cameras.observe):
            d = sim.evaluate(a,b,guard,case,cameras.wrap(interface.Limited(driver,False)),
                             study.build('online',base,None),cap=360)
        assert digest.hexdigest()==data['record']['capture_sha256']
        assert d['tape']==data['record']['tape'] and len(reference)==d['stats']['ticks']
        if len(reference)%2:
            np.save(root/'tail.npy',buffer['outside'])
        (root/'frames.json').write_text(json.dumps(records))
        (root/'truth.json').write_text(json.dumps(reference[::2][:len(records)]))
        print(slot,len(records),digest.hexdigest())


if __name__=='__main__':
    capture(int(sys.argv[1]),Path(sys.argv[2]))
