"""CL263. Repeat on new launches then restore the original table without reset."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import surface_session as session,timing_capture as test,surface_controls as comparison
from .surface_session import policy,cap,motor,_read,_write,digest,LEVELS

ROOT = Path('artifacts/cl263_surface_repeat')
MODES = ('muted','regular')


def games(files):
    seen = set()
    for i in range(2):
        f = session.ROOT/f'live-{i}.json'
        files.add(f)
        seen.update(r['launch'] for r in _read(f)['rows'])
    assert len(seen)==28
    for idx,(_,_,g) in enumerate(test.entries(files)):
        for j,p in enumerate(g['points']):
            if len(p['windows'])>=2:
                assert p['card']['id'] not in seen
                yield (idx,j,1),p
                break


def run():
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(5000)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,body.MODEL,live.S.C.NEAR.source.PLAN}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,far,live,roi,roi.ROI,live.S.C,live.S.V,body,cap,test,
                 session,policy,policy.control,policy.prior,motor,motor.prior,motor.cam,motor.path))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    player = motor.Motor(False)
    memory = policy.Memory()
    arm = body.Arm()
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for mode in MODES:
                rows = []
                path = ROOT/f'{mode}.json'
                if path.exists():
                    d = _read(path)
                    assert all(digest(p)==h for p,h in d['pins'].items())
                    for r in d['rows']:
                        label = motor.cam.measurement(r['track'])
                        if label is not None:
                            f,design = policy.forecast(player,r['h'])
                            memory.write(design,label[1]-f)
                else:
                    for _,point in games(files):
                        r = session.play(a,res,live,roi,point,player,arm,memory,LEVELS[mode],ready)
                        rows.append(r)
                        print(mode,len(rows),r['launch'],r['prior'],r['active'],r['won'],flush=True)
                    assert len(rows)==12
                    _write(path,dict(rows=rows,cpu=process_time()-start,
                          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
                files.add(path)
                start = process_time()


if __name__=='__main__':
    run()
