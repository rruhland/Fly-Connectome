"""CL460. Check writes, captures, timing and awards on matched releases."""
from pathlib import Path
import json
import numpy as np
from . import six_seconds as trial,transfer_audit as audit

ROOT = trial.ROOT


def inspect(d,score,stride):
    r = d['record']
    n,peak,censored = score
    t = len(r['history'])
    assert t==r['stats']['ticks']<=360
    assert r['captures']==[[i,('left','wrist')[i%2]] for i in range(t)]
    assert all(x is None for x,*_ in r['history'][:5])
    u = np.asarray(r['tape']['actions'])[:,:5]*stride
    assert not u[1::2].any()
    assert abs(u).max()<=trial.interface.STEPS*trial.interface.pulses.PERIOD+1.e-10
    assert (d['role']=='hold')==bool(not u.any())
    timing = np.array([row[2:] for row in r['history']])/1.e6
    # On odd ticks the simulator captures the wrist during the controller call.
    motor = timing[::2,1]
    late = int(sum(timing[:,0]>1000/60))
    assert late==r['stats']['late']
    return dict(flights=n,peak=peak,censored=censored,ticks=t,drift=audit.drift(r),late=late,
                first=r['stats']['first_action'],motor_p99=float(np.percentile(motor,99)),
                loop_p99=float(np.percentile(timing[:,0],99)),reason=r['tape']['reason'])


def main():
    cpu = 0.
    files = [Path(__file__),Path(audit.__file__)]
    stride = trial.snapshot.restore().stride
    results = []
    for slot in range(2):
        row = {}
        for role in trial.ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.append(path)
            d,score = audit.load(path)
            cpu += d['cpu']
            assert d['role']==role
            if not row:
                ref = d
            else:
                assert all(ref[k]==d[k] for k in ('release','condition','case','rig'))
                audit.inputs(ref,d)
            row[role] = inspect(d,score,stride)
            print(slot,role,*row[role].values())
        results.append(row)
    def beats(role):
        return all(r['online']['flights']>r[role]['flights'] for r in results)
    check = beats('hold') and all(r['online']['flights']>=3 for r in results)
    report = dict(rows=results,screen=check,adapt=beats('frozen') and beats('cold'),cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):trial.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(check,report['adapt'],cpu)


if __name__=='__main__':
    main()
