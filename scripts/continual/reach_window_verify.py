"""CL402. Reissue the latest stable target in a separate live court."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import reach_window_trials as job
from .reach_window_trials import teacher,source,ROOT,digest,_read,_write


def select(row):
    n = len(row['targets'])
    valid = [i for i in range(1,len(row['award'])) if row['same'][i] and all(row['award'][i]) and not row['blocked'][i]]
    if not valid:
        return None
    return min(valid,key=lambda i:(-((i-1)//n),row['targets'][(i-1)%n]['cost']))


def validate(a,w,guard,limits,row,p,idx):
    m = row['meta']
    n = len(row['targets'])
    q = row['targets'][(idx-1)%n]
    r = dict(launch=m['id'],leg=m['leg'],cue=m['paid']+m['cue'],fits=dict(free=dict(q,clock=q['clock']-m['cue'])))
    course = np.array(row['commands'][row['index'][idx]])
    def execute(joints,v,remaining,ref,bounds):
        i = int(round(q['clock']-remaining))
        u = course[i] if i<len(course) else np.zeros(5)
        return u,np.clip(ref+limits[0]*u,*limits[1:])
    with patch.object(teacher.phase.old,'command',execute):
        evidence = teacher.phase.replay(a,w,guard,limits,p,r,m['paid'],'early')
    for expected,sent in zip(course,evidence['actions']):
        np.testing.assert_array_equal(expected,sent[:5])
    return dict(id=m['id'],index=idx,role=teacher.ROLES[(idx-1)//n],
                clean=teacher.phase.clean(evidence),evidence=evidence)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    from scripts.experimental import tt29_arm_clearance as clearance
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    old = teacher.phase.old
    game = old.study.game
    path = ROOT/f'case-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),path,plan,body.MODEL,game.motor.BANK}
    files.update(Path(m.__file__) for m in (job,source,teacher,teacher.phase,old,game,game.motor,old.stand,
             clearance,w,w.N,w.W,far,w.G.S.C.speed,game.cap.opening,body,w.G.S.C.NEAR.local.partner))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    requests = [(r,p,select(r)) for r,(_,p,save) in zip(d['rows'],source.points(slot,files),strict=True)
                if select(r) is not None]
    records = []
    if requests:
        limits = game.motor.Motor(False).limits[:,:5]
        with (old.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
              patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
            game.cap.opening.geometry(a.model,'stock')
            guard = clearance.ArmClearance(a.model)
            a.max_steps = 1000000
            for row,p,i in requests:
                report = validate(a,w,guard,limits,row,p,i)
                records.append(report)
                print(slot,report['id'],report['role'],report['clean'],flush=True)
    _write(ROOT/f'verify-{slot}.json.gz',dict(rows=records,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
