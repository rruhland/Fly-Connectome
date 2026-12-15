"""Reissue CL048 and CL049 commands without the player and check physical events."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import live_stand as live, crossed_openings as cross


def check(role):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    assert role in (*live.ROLES,'clamp_all')
    new = role=='clamp_all'
    folder = cross.ROOT if new else live.ROOT/role
    source = folder/'direct/fixed.json'
    files = _read(source)['files']
    assert len(files)==12
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    stand = role in ('all','stand')
    points = []
    with (live.arena_context() if stand else nullcontext(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        assert ('cl026_support' in live.describe(a)['support'])==stand
        for i,h in enumerate(files):
            f = folder/'direct'/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            count = 0
            for p in g['points']:
                record = w.replay(a,p,count)
                count = record['count']['closing']
                points.append(dict(i=i,source=h,**record))
            assert count==g['returns'] and points[-1]['count']['reason']=='arm_fault'
    assert sum(r['stats']['near'] for r in points)==_read(source)['stats']['total']
    out = dict(role=role,source=_hash(source),checker=_hash(Path(__file__)),replay=_hash(Path(w.__file__)),
               steps=sum(r['steps'] for r in points),contacts=sum(r['contacts'] for r in points),
               cpu=process_time()-start)
    _write(folder/'witness.json',dict(out,points=points))
    print(out)


if __name__=='__main__':
    check(sys.argv[1])
