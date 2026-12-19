"""CL626. Reissue using only the observed prefix and compare native awards."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import visual_reuse as job
from .visual_reuse import ROOT,ROLES,worker,digest,prior,engine,body


def score(rows):
    paid = np.array([r['legal'] for r in rows],bool)
    uid = np.array([r['id'] for r in rows])
    shifts = np.array([r['dz'] for r in rows])
    both = abs(shifts)==.0005
    y = paid[:,0]
    assert len(y)==25 and y[~both].all() and y.sum()==18
    hits = np.array([r['hit'] for r in rows])
    norms = np.asarray([r['normal'] for r in rows])
    delta = np.abs((norms*norms[shifts==0].repeat(5,axis=0)).sum(2))
    tilt = np.degrees(np.arccos(np.clip(delta,0.,1.)))
    summary = {}
    for i,k in enumerate(ROLES):
        win = paid[:,i]
        changes = (win.astype(int)-y)
        successful = [n for n in prior.IDS if win[uid==n].all()]
        summary[k] = dict(legal=int(win.sum()),touch=int(hits[:,i].sum()),perfect=successful,
                          middle=int(win[both].sum()),saved=int((changes>0).sum()),lost=int((changes<0).sum()),
                          tilt=float(np.median(tilt[hits[:,i]&(shifts!=0),i])))
    r = summary['translated']
    passed = (r['saved']>=3 and not r['lost'] and len(r['perfect'])>=2 and
              r['legal']>max(summary[k]['legal'] for k in ('reverse','scramble')))
    return summary,passed


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    arm = body.Arm()
    limits = engine.motor.Motor(False).limits
    cpu,rows,times = 0.,[],[]
    for slot in range(3):
        p = ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = worker._read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for (case,u,base,item),r in zip(job.sources(slot,files),d['rows'],strict=True):
            _,point,_,_,_,h = case
            t = r['tick']
            assert r['id']==point['card']['id'] and item['dz']==r['dz'] and item['paid']==r['legal'][0]
            batch,signal,_ = job.commands(arm,limits,h['ref'],u,base,item['seq'][:t+1])
            np.testing.assert_array_equal(batch,r.pop('u'))
            np.testing.assert_array_equal(batch[0],u)
            if r['dz']==0:
                assert not r['shift'] and np.all(batch==u)
            assert t==signal['read'] and signal['height']-base==r['shift']
            times.extend(r.pop('elapsed'))
            rows.append(r)
    assert sorted({r['id'] for r in rows})==sorted(prior.IDS)
    assert all([r['dz'] for r in rows if r['id']==uid]==list(job.teacher.CHECKS) for uid in prior.IDS)
    stats,passed = score(rows)
    timing = dict(n=len(times),ms=(np.percentile(times,[50,99,100])/1.e6).tolist(),
                  late=int(np.sum(np.array(times)>1.e9/60)))
    print(stats,passed,timing)
    worker._write(ROOT/'results.json',dict(rows=rows,stats=stats,passed=passed,timing=timing,
        cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
