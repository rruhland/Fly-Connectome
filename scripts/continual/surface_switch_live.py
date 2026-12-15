"""CL264. Actual rendered first arrivals on a sequence of hidden surfaces."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
from . import surface_session as session,surface_switch as model
from .surface_session import policy,motor,_read,_write,digest,cap,capture,LEVELS

ROOT = Path('artifacts/cl264_surface_switch')


def schedule(panel):
    n = 5-panel
    return ['muted']*n+['regular']*5+['muted']*n


def entries(panel,files):
    for idx,(group,_,g) in enumerate(capture.games(files)):
        if panel!=group:
            continue
        for j,p in enumerate(g['points']):
            if len(p['windows'])>=2:
                yield (idx,j,1),p
                break


def run(panel):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as live,tt546_install as roi,tt1065_rotary_transfer as body
    sys.setrecursionlimit(5000)
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,body.MODEL,live.S.C.NEAR.source.PLAN}
    stand = cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (stand,w,far,live,roi,roi.ROI,live.S.C,live.S.V,body,cap,capture,
                 model,session,policy,policy.control,policy.prior,motor,motor.prior,motor.cam,motor.path))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    rows = []
    player = motor.Motor(False)
    memory = model.Memory()
    arm = body.Arm()
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for mode,(_,p) in zip(schedule(panel),entries(panel,files),strict=True):
                prob,count = memory.prob,memory.changed.n
                r = session.play(a,res,live,roi,p,player,arm,memory,LEVELS[mode],ready)
                r.update(prob=prob,count=count,after=memory.prob)
                rows.append(r)
                print(panel,len(rows),mode,r['launch'],round(prob,3),r['active'],r['won'],flush=True)
    _write(ROOT/f'live-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
