"""CL642. Recover camera evidence of different movements on the same approach."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import observed_effect_capture as capture,action_sense as archive
from .observed_effect_capture import public,job,digest,_read,_write

ROOT = Path('artifacts/cl642_paired_vision')


def branches(row):
    t = round(row['key'][2]*60)
    u = np.array(row['u'])[:6,:t]
    d = np.cumsum(u[:5]-u[5],axis=1)
    return 5,int(np.argmax(np.sum(d*d,axis=(1,2))))


def cases(slot,files):
    path = archive.ROOT/f'case-{slot}.json.gz'
    files.add(path)
    record = _read(path)
    assert all(digest(k)==v for k,v in record['pins'].items())
    for row,case in zip(record['rows'],archive.source.cases(slot,files),strict=True):
        _,p,t,j,_,_ = case
        assert (row['id'],row['leg'])==(p['card']['id'],j)
        yield row,p,t


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    begin = process_time()
    plan = env.S.C.NEAR.source.PLAN
    ready = _read(plan)['ready']
    stand = capture.cuts.base.game.cap.opening.live.base.stand
    files = {plan,ROOT/'PROTOCOL.md',body.MODEL,job.forecast.optics.gap.DATA,Path(__file__)}
    files.update(Path(m.__file__) for m in (archive,archive.source,capture,public,public.optical,
        public.optical.sensor,job,stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,
        capture.cuts.base.game.cap.opening))
    arm,shift = body.Arm(),job.load_shift()
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        capture.cuts.base.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for r,p,t in cases(slot,files):
                samples = []
                for i in branches(r):
                    cmd = dict(commands=[r['u'][i]])
                    obs,won,ticks = capture.replay(a,res,env,roi,p,t,cmd,ready)
                    assert won==bool(r['side'][i]),(r['id'],r['leg'],i,won,r['side'][i])
                    n = min(r['steps'][i],len(obs))
                    np.testing.assert_allclose([v[2] for v in obs[:n]],r['q'][i][:n],rtol=0.,atol=1.e-10)
                    velocity = public.measure(arm,shift,obs)
                    samples.append(dict(branch=i,obs=obs,won=won,ticks=ticks,checked=n,
                                    velocity=velocity.tolist() if velocity is not None else None))
                    print(slot,len(rows),i,n,won,velocity is not None,flush=True)
                rows.append(dict(id=r['id'],leg=r['leg'],samples=samples))
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
