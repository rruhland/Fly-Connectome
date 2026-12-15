"""Reissue native games without the player. Geometry is for evaluation only."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ready_shoulder as rd


def capture(role):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    assert role in ('original','prepared')
    folder = rd.BASE if role=='original' else rd.ROOT/'direct'
    source = folder/'fixed.json'
    files = _read(source)['files']
    assert len(files)==(12 if role=='original' else 4)
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    points,series = [],{}
    with (rd.live.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        assert rd.live.describe(a)['support']==['cl026_support']
        orig = a.exchange
        def tap(*args,**kwargs):
            blade = a.data.geom('learner_racket')
            sample.append(np.r_[a.data.geom('ball').xpos,blade.xpos,blade.xmat.reshape(3,3)[:,2],
                                a.joints[:5],a.data.ctrl[a._arm_ids[1][2]][:5]])
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for i,h in enumerate(files):
                f = folder/f'fixed-{i:02}.json.gz'
                assert _hash(f)==h
                g = _read(f)
                count = 0
                for j,p in enumerate(g['points']):
                    sample = []
                    record = w.replay(a,p,count)
                    count = record['count']['closing']
                    points.append(dict(i=i,j=j,source=h,**record))
                    assert len(sample)==len(p['actions'])
                    series[f'{i}_{j}'] = np.array(sample)
                assert count==g['returns'] and points[-1]['count']['reason']=='arm_fault'
                print(role,i,round(process_time()-start,2),flush=True)
    assert sum(r['stats']['near'] for r in points)==_read(source)['stats']['total']
    data = rd.ROOT/f'{role}.npz'
    np.savez_compressed(data,**series)
    out = dict(role=role,source=_hash(source),checker=_hash(Path(__file__)),replay=_hash(Path(w.__file__)),
               steps=sum(r['steps'] for r in points),contacts=sum(r['contacts'] for r in points),
               cpu=process_time()-start,data=_hash(data))
    _write(rd.ROOT/f'{role}.json',dict(out,points=points))


if __name__=='__main__':
    capture(sys.argv[1])
