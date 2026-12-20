"""CL664. Recheck the shifted packet schedule and replay every masked request."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import middle_wrist as job
from .middle_wrist import ROOT,warm,panel,worker,digest,prior
from .interleaved_play import audit


def inspect(d,score,stride):
    # Replace the CL460 clock-specific earliest read check for the new geometry.
    r = d['record']
    n,peak,censored = score
    t = len(r['history'])
    assert t==r['stats']['ticks']<=360
    assert r['captures']==[[i,('left','wrist')[i%2]] for i in range(t)]
    for i,(x,*_) in enumerate(r['history']):
        paired = i>=4 and not i%2 and r['views'][(i-2)//2]=='both'
        assert (x is not None)==paired
    u = np.asarray(r['tape']['actions'])[:,:5]*stride
    assert not u[1::2].any() and u.any()
    assert abs(u).max()<=8*2*np.pi/4096+1.e-10
    timing = np.array([row[2:] for row in r['history']])/1.e6
    late = int(sum(timing[:,0]>1000/60))
    assert late==r['stats']['late']
    return dict(flights=n,peak=peak,censored=censored,ticks=t,drift=audit.check.audit.drift(r),late=late,
                first=r['stats']['first_action'],motor_p99=float(np.percentile(timing[::2,1],99)),
                loop_p99=float(np.percentile(timing[:,0],99)),reason=r['tape']['reason'])


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),prior.ROOT/'results.json',
             Path(audit.margin.__file__),Path(audit.clock.__file__)}
    baseline = worker._read(prior.ROOT/'results.json')
    assert all(digest(k)==v for k,v in baseline['pins'].items())
    bank = warm.warm(files)
    result,cpu = {},0.
    for mode in ('normal','missing'):
        rows = []
        for i,ref in enumerate(baseline[mode]['rows']):
            path = panel.ROOT/mode/f'aligned-{i}.json.gz'
            files.add(path)
            aligned,_ = audit.check.audit.load(path)
            with patch.object(audit,'ROOT',ROOT/mode),patch.object(audit.job,'build',job.build),patch.object(
                    audit.check,'inspect',inspect):
                _,v,d = audit.replay(i,'carry',bank,files)
            assert all(d[k]==aligned[k] for k in ('profile_sha256','case','release_index','twist','survey',
                                                 'condition','release','rig'))
            assert v['read']==(4 if mode=='normal' else 6)
            a,b = audit.readings(d),audit.readings(aligned)
            n = min(len(a),len(b))
            contact = min(v['first_contact_s'],ref['aligned']['first_contact_s'])
            timing = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(contact*1.e9))
            shift = ref['ballistic']['motion']-v['motion']
            v.update(timing=timing,shift=shift,prior=ref['ballistic']['flights'],stationary=ref['aligned']['flights'])
            rows.append(v)
            print(mode,i,v['flights'],v['motion'],v['early'],timing,flush=True)
            cpu += d['cpu']
        total = sum(r['flights'] for r in rows)
        speed = all(r['shift']>=2 and r['early']['early_stereo'] and r['timing']['detected'] for r in rows)
        quality = total>=.8*sum(r['prior'] for r in rows) and total>sum(r['stationary'] for r in rows)
        result[mode] = dict(rows=rows,total=total,speed=speed,quality=quality,passed=speed and quality)
    passed = all(v['passed'] for v in result.values())
    print(passed)
    worker._write(ROOT/'results.json',dict(**result,passed=passed,cpu=cpu+process_time()-begin,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
