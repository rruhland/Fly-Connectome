"""CL061. Record extra passive wrist views on the CL059 onset states."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
from hashlib import sha256

import numpy as np
from . import self_view as v, blade_rotation as motor
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl061_visual_recall')
PLAN = ROOT/'PROTOCOL.md'


def red(rgb):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    return (r>36)&(r>3.*g)&(r>2.*b)


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt19_so101 as body
    angle = motor.ANGLES[slot]
    with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+angle):
        a,m,sim = t.L.setup(slot)
    source = motor.ROOT/f'rotation-{slot}.json'
    assert motor.check_model(a.model,angle)==_read(source)['settings']
    ref = v.c.ROOT/'protocol.json'
    inputs = motor.base.ROOT/'cases.json'
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    samples,masks,hashes = [],[],[]
    for i,((r,p,w,c,latch),row) in enumerate(zip(motor.payload.groups(t,s,m),_read(inputs)['rows'],strict=True)):
        assert r['prefix']==row['prefix']
        c.restore(a)
        mj.mj_forward(a.model,a.data)
        np.testing.assert_allclose(a.joints,w['ticks'][0]['q'],atol=1.e-10)
        pair = np.stack([v.capture(mj,views,R) for R in (np.eye(3),v.rotation(0))])
        assert pair.shape==(2,288,384,3) and pair.dtype==np.uint8
        hashes.append(sha256(pair.tobytes()).hexdigest())
        masks.append(np.packbits([red(x) for x in pair],axis=-1))
        if i in (0,61,148):
            samples.append(pair)
    a.close()
    t.L.P.S.M.WORLD[1].__exit__(None,None,None)
    data = ROOT/f'images-{slot}.npz'
    np.savez_compressed(data,masks=masks,samples=samples)
    files = [PLAN,data,inputs,source,ref,Path(__file__),Path(v.__file__),Path(v.c.__file__),Path(motor.__file__)]
    _write(data.with_suffix('.json'),dict(hashes=hashes,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(masks),process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
