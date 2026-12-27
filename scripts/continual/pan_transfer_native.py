"""CL1650. Three matched preparations at fixed incoming heights."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import pan_transfer as motor, pan_transfer_capture as capture, late_meeting_drive as drive
from .pan_transfer_capture import ROOT, cpu, digest, pins, pan
from .late_meeting_native import HEIGHTS, cuts


def grade(job,env,t,cut,after):
    tests = []
    for dz in HEIGHTS:
        state = t.A.shifted(env[2],cut,dz) if dz else cut
        result,q,n = drive.proof(job,env,state,after[None])
        assert n[0]>4
        tests.append(dict(height=dz,steps=n[0],hit=bool(result['approach'][0,18]==1),
             legal=bool(result['legal'][0]),**{k:drive.finite(result[k][0]) for k in ('approach','exit','landing')}))
        if not dz:
            measured = q[0,:n[0]].tolist()
    return dict(tests=tests,q=measured,rates=after.tolist())


def main():
    dest = ROOT/'trials.json.gz'
    assert not dest.exists()
    manifest = ROOT/'capture.json'
    data = json.loads(manifest.read_bytes())
    assert all(digest(k)==v for k,v in data['pins'].items())
    from . import braking_credit as job, late_meeting_native as earlier, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    modules = (pan,pan.meeting,pan.meeting.motor,capture,drive,earlier,motor,direct,direct.practice,
               job,job.fork,job.engine,job.engine.access,job.engine.access.stand,
               job.engine.native,job.engine.native.advance,job.engine.native.advance.a,
               long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),manifest,*map(Path,data['pins']),long.C.L.F.CPP,
             *(Path(m.__file__) for m in modules)}
    bank,excluded,_ = direct.training(files)
    with np.load(ROOT/'cuts.npz') as archive:
        saved = dict(archive)
    core, = os.sched_getaffinity(0)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    limits = hand.limits[:,:5]
    env = (long,sim,arena)
    results = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for panel,i,p,r,award in capture.cases():
                uid = p['card']['id']
                assert uid not in excluded
                cue = r['tick']
                for d in pan.OFFSETS:
                    j = len(results)
                    assert [saved[k][j] for k in ('id','game','panel','start','cue','offset')]==[uid,i,panel,award,cue,d]
                    before,ref,after = motor.commands(bank,p,r,award,d,limits)
                    np.testing.assert_allclose(saved['ref'][j,:5],ref,rtol=0.,atol=1.e-10)
                    if not d:
                        n = min(46,len(p['actions'])-cue,r.get('recovery',cue+46)-cue)
                        np.testing.assert_array_equal(after[:n],np.array(p['actions'][cue:cue+n])[:,:5])
                    proof = grade(job,env,t,cuts(hand,long,saved,j),after)
                    if not d:
                        original = p['placements']['delivered'][1]
                        nominal = proof['tests'][0]
                        assert nominal['legal']==original['near_landed']
                        assert nominal['hit']==(original['near_contact'] is not None)
                    results.append(dict(id=uid,panel=panel,game=i,start=award,cue=cue,offset=d,**proof))
                print(panel,i,[a['tests'][0]['legal'] for a in results[-3:]],round(cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(results)==126
    result = dict(rows=results,heights=HEIGHTS,limits=limits.tolist(),pins=pins(files),cpu=cpu())
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with dest.open('xb') as stream:
        stream.write(gzip.compress(raw,mtime=0))
    print('complete',cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
