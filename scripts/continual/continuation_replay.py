"""CL418. Full native reissue of all four nominal successes, including both offsets."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import continuation_trials as trial
from .continuation_trials import capture,controller,ROOT,digest,_read,_write
from .continuation_capture import old,paths,study,phase


def successes(files,limits):
    results = paths.load(files,ROOT/'results.json')
    live = {capture.key(r):(r,p,start) for r,p,start in study.cases(files)}
    for slot in range(4):
        data = paths.load(files,ROOT/f'case-{slot}.json.gz')
        for row,(item,states) in zip(data['rows'],trial.inputs(slot,files),strict=True):
            r,p,start = live[tuple(row['key'])]
            record, = [v for v in results['rows'] if v['key']==row['key']]
            for k,v in row['methods'].items():
                i,j = controller.select(v['rounds'])
                a = v['rounds'][i]
                assert [i,j]==record['methods'][k]['chosen']
                if not a['legal'][j]:
                    continue
                u = controller.motions(np.array(a['weights'][j:j+1]),states[2]['ref'],limits,item)[0]
                commands = np.vstack([np.array(item['shared'])[:,:5],u])
                yield k,r,p,start,commands,a['award'][j],states[2]


def run(index):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    from scripts.experimental import tt29_arm_clearance as clearance
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[index]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    game = old.study.game
    files = {ROOT/'PROTOCOL.md',Path(__file__),plan,body.MODEL,game.motor.BANK}
    files.update(Path(m.__file__) for m in (study,capture,controller,trial,old,paths,phase,game,game.motor,
          old.stand,clearance,w,w.N,w.W,far,w.G.S.C.speed,game.cap.opening,body,w.G.S.C.NEAR.local.partner))
    limits = game.motor.Motor(False).limits[:,:5]
    options = list(successes(files,limits))
    assert len(options)==4
    k,r,p,early,commands,y,s = options[index]
    runs = []
    with (old.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        guard = clearance.ArmClearance(a.model)
        a.max_steps = 1000000
        exchange = a.exchange
        for dz in (0.,-.001,.001):
            tick = 0
            def step(*args):
                nonlocal tick
                if tick==r['first']:
                    np.testing.assert_array_equal(a.joints,s['q'])
                    a.ball[2] += dz
                tick += 1
                return exchange(*args)
            def command(q,v,remaining,ref,bounds):
                u = commands[tick-early] if tick-early<len(commands) else np.zeros(5)
                return u,np.clip(ref+limits[0]*u,*limits[1:])
            with patch.object(a,'exchange',step),patch.object(old,'command',command):
                result = old.branch(a,w,guard,limits,p,r,early,'early')
            for point in result['track']:
                point.pop('error')
            # The vertical intervention may change the incoming bounce.
            rival = old.event(a.events,'contact',-1,r['leg'])
            assert w.digest_json(rival)==w.digest_json(old.event(p['events'],'contact',-1,r['leg'])), (dz,rival)
            valid = bool(result['paid']) and not result['blocked'] and (bool(dz) or result['same'])
            runs.append(dict(dz=dz,valid=valid,**result))
    print(k,capture.key(r),y,[v['valid'] for v in runs],flush=True)
    _write(ROOT/f'replay-{index}.json.gz',dict(cpu=process_time()-start,key=capture.key(r),role=k,
          expected=y,runs=runs,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
