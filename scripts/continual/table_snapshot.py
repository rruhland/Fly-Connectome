"""Export CL413 motor moments and table contact coefficients for CL448."""
from pathlib import Path
from contextlib import closing
from time import process_time
from hashlib import sha256
import json
import sys
import numpy as np

ROOT = Path('artifacts/cl448_table_snapshot')


def export():
    sys.setrecursionlimit(6000)
    start = process_time()
    from . import achieved_drop as base,reciprocal
    from scripts.experimental import tt1065_rotary_transfer as body,tt1060_bounce_world as sim
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,base.optical.DATA}
    files.update(Path(m.__file__) for m in (base,body,base.table,base.table.study,
                 base.table.study.skill,base.table.study.practice,base.optical,reciprocal))
    arm = body.Arm()
    model = base.models(arm,files)['online'][1]
    assert not model.recent and model.previous is None
    with np.load(base.optical.DATA) as z:
        effect = reciprocal.fit(z)
    # Keep the exact public action units of the deployment interface.
    # The two simulators round the nominal 5.2 rad/s at 60 Hz differently.
    with closing(base.w.world.WristWorld(view='hybrid')) as world:
        limits = np.asarray(world.limits)[:,:5].copy()
    files.update(Path(m.__file__) for m in (base.w.world,sim))
    np.testing.assert_allclose(limits[0],model.stride,atol=1.e-15,rtol=0)
    target = ROOT/'table.npz'
    np.savez_compressed(target,coef=arm.coef,sign=arm.sign,motion=arm.motion,
                        limits=limits,effect=effect,stride=model.stride,n=model.n,
                        gram=model.gram,target=model.target)
    pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
    meta = dict(pins=pins,sha256=sha256(target.read_bytes()).hexdigest(),
                pairs=model.n,bytes=target.stat().st_size,cpu=process_time()-start)
    (ROOT/'checkpoint.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['sha256'],meta['bytes'],model.n)


if __name__=='__main__':
    export()
