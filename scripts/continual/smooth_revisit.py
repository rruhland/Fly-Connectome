"""CL1243. Transfer a learned actuator response to scaled table movements."""
import gzip
import json
from pathlib import Path
import resource
import subprocess
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1243_smooth_revisit')
BOUNCE = Path('artifacts/cl1241_personal_start')
REFERENCE = Path('artifacts/cl1238_compact_transfer')


def smooth(w):
    # Output of each coefficient on a unit step. Tap 7 means no preview.
    matrix = np.stack([np.pad(w,(j,14-j)) for j in range(15)],axis=1).cumsum(axis=0)
    y = (np.arange(len(matrix))>=7).astype(float)
    # Third difference of a step response = second difference of the filter.
    jerk = np.diff(np.pad(np.eye(15),((2,2),(0,0))),n=2,axis=0)
    h = matrix.T@matrix + .1*jerk.T@jerk
    desired = 1/np.clip(np.sum(w),.5,1.5)
    system = np.block([[h,np.ones((15,1))],[np.ones((1,15)),np.zeros((1,1))]])
    return np.linalg.solve(system,np.r_[matrix.T@y,desired])[:15]


def records(folder,g,key):
    samples = json.load(gzip.open(folder/f'part-{g}.json.gz'))
    r = [s for s in samples if s['role']==key and s['offer']<8]
    assert [t['offer'] for t in r]==list(range(8))
    history = []
    for item in r:
        history.extend(item['warm']+item['idle']+item['prefix']['prep'])
        if not item['offer']:
            stop = len(history)
        history.extend(item['trace'])
    return history,stop,r[0]['sign']


def setup(g,initial,physical):
    from . import inverse_response as old
    from .table_reach import study,play
    history,stop,sign = records(BOUNCE,g,'mean')
    baseline,_,direction = records(REFERENCE,g,'reference')
    assert sign==direction and history[:stop]==baseline[:stop]
    def fit(tape,prior):
        return old.posterior([dict(u=t['issued'],q=study.readout(t)['q']) for t in tape],prior)
    last = max(i for i,t in enumerate(history) if t.get('readout'))
    fitted = fit(history[:last+1],physical)
    np.testing.assert_allclose(np.reshape(fitted['mean'],(3,8)),history[last]['readout']['weights'],atol=1e-9,rtol=0.)
    carry = fit(history,physical)
    def filters(memory,method=smooth):
        return [method(w).tolist() for w in np.reshape(memory['mean'],(3,8))]
    bank = dict(carry=filters(carry),impulse=filters(carry,old.inverse),
                prepared=filters(fit(history[:stop],physical)),personal=filters(physical),
                table=filters(initial),reference=filters(fit(baseline,initial)))
    bank['other'] = [bank['carry'][i] for i in (1,0,2)]
    return dict(filters=bank,posterior=carry,sign=sign,alternate=play.play.job.run.alternate(g))


def main():
    start = process_time()
    from . import inverse_response as old
    from .inverse_response import study,digest
    monitor = old.old
    previous = monitor.ROOT/'results.json'
    targets = json.loads(previous.read_text())['goals']
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(old.__file__),old.SCRIPT,previous,study.corrected.STATE,
             Path(monitor.__file__),Path(monitor.motion_quality.__file__),Path(study.__file__),BOUNCE/'source.json'}
    for folder in (BOUNCE,REFERENCE):
        files.update(folder.glob('part-*.json.gz'))
        files.add(folder/'results.json')
    initial = json.loads(study.corrected.STATE.read_text())['broad']
    physical = dict(initial,mean=json.loads((BOUNCE/'source.json').read_text())['mean'])
    arms = [setup(g,initial,physical) for g in range(4)]
    data = json.loads(subprocess.check_output(['node',old.SCRIPT],input=json.dumps(dict(arms=arms,targets=targets)),
                                              text=True))
    files.update(map(Path,data['files']))
    rows = [[{k:monitor.measure(goal,r) for k,r in result.items()}
             for goal,result in zip(targets,group,strict=True)] for group in data['trials']]
    result = monitor.grade(rows,arms)
    a,b = [result['scores'][k] for k in ('carry','center')]
    checks = dict(gain=result['passed'],mean=a['all']<b['all'],turn=a['reversal']<b['reversal'])
    for key in ('actual_jerk_per_speed','issued_jerk_per_speed','actual_path_deg','actual_reversals'):
        checks[key] = a[key]<=1.1*b[key]
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(rows=rows,arms=arms,node=data['node'],checks=checks,passed=all(checks.values()),
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},
                  cpu=process_time()-start+usage.ru_utime+usage.ru_stime)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,s in result['scores'].items():
        print(k,*[round(x,4) for x in s.values()])
    print(checks,result['cpu'])


if __name__=='__main__':
    main()
