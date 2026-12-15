"""CL055. Record unmarked RGB evidence, never exporting the simulator camera pose."""
from contextlib import closing, nullcontext
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import live_stand as live, ready_shoulder as rd

ROOT = Path('artifacts/cl055_stereo_body')
PLAN = ROOT/'PROTOCOL.md'
PRIOR = ROOT.parent/'tt2290_live_relative/relative/online'
VIEWS = ('left','right')


def red(rgb):
    r,g,b = np.moveaxis(rgb.astype(np.int16),-1,0)
    return (r>=65)&(5*r>9*g)&(5*r>9*b)


def run(role):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    from scripts.experimental import tt54_packed_stereo as render
    assert role in ('prior','test')
    prior = role=='prior'
    folder = PRIOR if prior else rd.BASE
    summary = folder/'fixed.json'
    files = _read(summary)['files'][:6 if prior else 12]
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    meta,frames,idx,joints,masks,hashes = [],[],[],[],[],[]
    with (nullcontext() if prior else live.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        a.streams = VIEWS
        optics = {s:a.lens_intrinsics()[s] for s in VIEWS}
        orig = a.exchange
        with closing(render.PackedStereo(a)) as cam:
            def tap(*args,**kwargs):
                nonlocal t
                if t%8==0:
                    raw = cam.capture()
                    rgb = np.stack([raw[k] for k in VIEWS])
                    assert rgb.dtype==np.uint8 and rgb.shape==(2,288,384,3)
                    idx.append([i,j,t])
                    joints.append(a.joints.copy())
                    masks.append(np.packbits(red(rgb),axis=-1))
                    hashes.append(sha256(rgb.tobytes()).hexdigest())
                    if i==0 and j==0 and t in (0,72,88):
                        frames.append(rgb)
                t += 1
                return orig(*args,**kwargs)
            with patch.object(a,'exchange',tap):
                for i,h in enumerate(files):
                    f = folder/f'fixed-{i:02}.json.gz'
                    assert _hash(f)==h
                    g = _read(f)
                    count = 0
                    for j,p in enumerate(g['points']):
                        t = 0
                        rec = w.replay(a,p,count)
                        count = rec['count']['closing']
                        assert t==len(p['actions'])
                        meta.append(dict(i=i,j=j,launch=p['card']['id'],source=h,**rec))
                    assert count==g['returns'] and meta[-1]['count']['reason']=='arm_fault'
                    print(role,i,len(idx),round(process_time()-start,2),flush=True)
    data = ROOT/f'{role}.npz'
    np.savez_compressed(data,index=idx,q=joints,red=masks,rgb=frames)
    pins = [PLAN,summary,data,Path(__file__),Path(live.__file__),Path(w.__file__),Path(render.__file__)]
    _write(ROOT/f'{role}.json',dict(optics=optics,points=meta,hashes=hashes,cpu=process_time()-start,
                   pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins}))


if __name__=='__main__':
    run(sys.argv[1])
