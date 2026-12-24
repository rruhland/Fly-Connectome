"""CL838. Table reference changes at the 30 Hz read clock."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import phase_transfer as table, desk_intervention as desk

ROOT=Path('artifacts/cl838_action_statistics')
SCRIPT='action_statistics'
ROLE='markov'


def fit():
    games=json.load(gzip.open(table.DONOR))['games']
    XX=np.zeros((6,6))
    n=0
    for g in games:
        for p in g['points']:
            ref=np.array([o[3][1:4] for o in p['obs']])
            z=np.diff(ref[::2],axis=0)
            pairs=np.column_stack((z[:-1],z[1:]))
            XX+=pairs.T@pairs
            n+=len(pairs)
    A=np.linalg.solve(XX[:3,:3],XX[:3,3:]).T
    Q=XX[3:,3:]-A@XX[:3,3:]
    Q=(Q+Q.T)*1.5/np.trace(Q)
    assert np.linalg.eigvalsh(Q).min()>0 and abs(np.linalg.eigvals(A)).max()<1.
    return dict(A=A.tolist(),Q=Q.tolist(),n=n,XX=XX.tolist(),games=len(games),
                donor=sha256(table.DONOR.read_bytes()).hexdigest())


def grade(d):
    s,b=d['scores'][ROLE],d['scores']['body']
    e=d['effects']['body']
    a,m=s['motion']['actual'],b['motion']['actual']
    return dict(hits=e['net']>=0 and e['triple']>=0 and e['pair_losses']<=1 and e['triple_losses']<=1,
                band=s['target_hits']>=b['target_hits'],permission=not e['new_misses'] and not s['early'] and
                not any(x['allowed'] or x['wrote'] for x in d['waits'][ROLE]),
                speed=a['speed']>=.9*m['speed'],jerk=a['jerk_per_speed']<=.9*m['jerk_per_speed'],
                turns=s['reversals_per_s']<=.9*b['reversals_per_s'],
                hold=s['median_post_stop_deg']<=b['median_post_stop_deg'])


if __name__=='__main__':
    start=process_time()
    (ROOT/'prior.json').write_text(json.dumps(fit(),indent=2,allow_nan=False)+'\n')
    with ProcessPoolExecutor(2) as pool:
        cpu=sum(pool.map(desk.generate,[(ROOT,SCRIPT,ROLE,g) for g in range(6)]))
    d=desk.audit(ROOT,SCRIPT,ROLE)
    tests=grade(d)
    (ROOT/'results.json').write_text(json.dumps(dict(d,tests=tests,passed=all(tests.values())),indent=2,allow_nan=False)+'\n')
    print(tests,'CPU',cpu+process_time()-start)
