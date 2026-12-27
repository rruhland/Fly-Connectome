"""CL1645. Two fixed destinations from each new arm state, all three heights."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import award_pan as pan, award_pan_capture as capture, late_meeting_drive as drive
from .award_pan_capture import ROOT, cpu, digest, pins
from .late_meeting_native import HEIGHTS, cuts


def grade(job, env, t, cut, batch):
    assert batch.shape==(2,pan.meeting.HORIZON,5) and np.max(abs(batch))<=.8
    np.testing.assert_array_equal(batch[0,:4],batch[1,:4])
    tests = []
    for dz in HEIGHTS:
        state = t.A.shifted(env[2],cut,dz) if dz else cut
        result,q,n = drive.proof(job,env,state,batch)
        # feedback_forks.evaluate checks the independent tape engine against
        # the callback engine on approach, departure, landing and legal status.
        assert min(n)>4
        np.testing.assert_array_equal(q[0,:5],q[1,:5])
        tests.append(dict(height=dz,steps=n,hit=(result['approach'][:,18]==1).tolist(),
            legal=result['legal'].astype(bool).tolist(),
            **{k:[drive.finite(x) for x in result[k]] for k in ('approach','exit','landing')}))
        if not dz:
            measured = [x[:m].tolist() for x,m in zip(q,n,strict=True)]
    return dict(tests=tests,q=measured,rates=batch.tolist())


def main():
    dest = ROOT/'trials.json.gz'
    assert not dest.exists()
    records,source = capture.archives()
    manifest = ROOT/'capture.json'
    evidence = json.loads(manifest.read_bytes())
    assert all(digest(k)==v for k,v in evidence['pins'].items())
    from . import braking_credit as job, late_meeting_native as earlier
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    modules = (pan,pan.meeting,pan.meeting.motor,capture,drive,earlier,
               job,job.fork,job.engine,job.engine.access,job.engine.access.stand,
               job.engine.native,job.engine.native.advance,job.engine.native.advance.a,
               long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E)
    files = {Path(__file__),manifest,*map(Path,evidence['pins']),long.C.L.F.CPP,
             *(Path(m.__file__) for m in modules)}
    with np.load(ROOT/'cuts.npz') as saved:
        data = dict(saved)
    assert len(data['id'])==len(records)*len(pan.OFFSETS)
    core, = os.sched_getaffinity(0)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    env = (long,sim,arena)
    limits = hand.limits[:,:5]
    np.testing.assert_array_equal(limits,source['limits'])
    output = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for i,offset in enumerate(data['offset']):
                j = i//len(pan.OFFSETS)
                r,old = records[j],source['rows'][j]
                assert data['id'][i]==old['id']==r['card']['id']
                assert data['tick'][i]==old['tick']==r['requests'][1]['tick']
                assert data['shift'][i]==old['offset']==r['shift']
                assert offset==pan.OFFSETS[i%len(pan.OFFSETS)]
                cut = cuts(hand,long,data,i)
                # Use the controller's public reference. Native ctrl can differ by roundoff.
                ref = np.array(old['ref'])+[offset,0.,0.,0.,0.]
                np.testing.assert_allclose(data['ref'][i,:5],ref,rtol=0.,atol=1.e-10)
                batch = pan.endings(old,ref,limits)
                report = grade(job,env,t,cut,batch)
                if offset==0:
                    for k,b in enumerate((0,old['best'])):
                        np.testing.assert_array_equal(batch[k],old['rates'][b])
                        np.testing.assert_array_equal(report['q'][k],old['q'][b])
                        for h,test in enumerate(report['tests']):
                            assert test['legal'][k]==old['wins'][h][b]
                            assert test['hit'][k]==old['hits'][h][b]
                output.append(dict(id=old['id'],shift=r['shift'],offset=float(offset),
                                   start=int(data['start'][i]),cue=old['tick'],**report))
                print(i,old['id'],r['shift'],offset,report['tests'][0]['hit'],
                      report['tests'][0]['legal'],round(cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    result = dict(rows=output,heights=HEIGHTS,limits=limits.tolist(),pins=pins(files),cpu=cpu())
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with dest.open('xb') as stream:
        stream.write(gzip.compress(raw,mtime=0))
    print(len(output),cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
