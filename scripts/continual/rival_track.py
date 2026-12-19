"""CL611. Replay exact awarded strokes, collect public colors at a retrospective deadline."""
from pathlib import Path
import os
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch
import numpy as np
from . import paired_rosters as roster, opponent_pixels as eye, ready_set
from .opponent_pixels_trials import cap,digest,_write

ROOT = Path('artifacts/cl611_rival_track')


def exposures(first):
    end = 2*((first-10)//2)
    return (end-4,end-2,end)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    begin = process_time()
    stand = cap.opening.live.base.stand
    files = {ROOT/'PROTOCOL.md',Path(__file__),roster.ROOT/'results.json'}
    files.update(Path(v.__file__) for v in (eye,stand,w,w.W,w.N,far,env,env.S.C,env.S.V,cap,cap.opening,roster,ready_set))
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        camera = res[0]
        exchange = a.exchange
        def tap(*args,**kwargs):
            nonlocal tick
            if tick in planned:
                before = perf_counter_ns()
                pixels = eye.read(camera.capture())
                records[tick] = dict(t=tick,pixels=pixels,ns=perf_counter_ns()-before)
            tick += 1
            return exchange(*args,**kwargs)
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]),patch.object(a,'exchange',tap):
            for g,p,saved in roster.points(slot,files):
                offers = list(ready_set.observed(p,saved))
                if not offers:
                    continue
                tick,records,planned = 0,{},set(t for r in offers for t in exposures(r['first']))
                assert min(planned)>=0
                w.replay(a,p,p['opening_count'])
                assert set(records)==planned
                for r in offers:
                    seq = [records[t] for t in exposures(r['first'])]
                    rows.append(dict(game=g,launch=r['uid'],leg=r['leg'],first=r['first'],seq=seq))
                print(slot,g,len(rows),flush=True)
    _write(ROOT/f'part-{slot}.json.gz',dict(cpu=process_time()-begin,rows=rows,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
