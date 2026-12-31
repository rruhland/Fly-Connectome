"""CL2091. Historical hand speed and endpoint debt. No deployed code."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import numpy as np

from . import rally_shift82_transfer as old
from .rally_shift82_transfer import trial, K, history
from . import rival_random_witness as witness

ROOT = Path('artifacts/cl2091_rally_action')
FIELD = ROOT.parent/'cl2077_rival_field'
AUDIT = ROOT/'audit.json'
ROLES = ('carry', 'frozen', 'reference')


def speed(windows):
    delta = np.vstack([np.diff(q, axis=0) for q in windows])
    return np.array([np.quantile(s * delta, .985, axis=0) for s in (-1,1)])


def debt(code, clock, q, cap):
    pose = np.array(code[:5]) - 4.*np.array(code[5:10])
    gap = pose - q
    extent = np.where(gap > 0., cap[1], cap[0]) * max(1., clock-K-4.)
    return abs(gap) / extent


def audit(rows):
    cap = speed([r['sample']['q'] for r in rows if r['panel']=='training'])
    data = []
    for row in rows:
        if row['panel']=='training':
            continue
        s = row['sample']
        r = row['values']['measured_carry']
        code = row['codes']['measured_carry']
        clock = s['predicted'][2]*60.+code[10]
        q = np.array(r['q'])
        lag_at = max(1, min(len(q)-1, round(clock)))
        target = np.array(code[:5]) + (lag_at-clock)*np.array(code[5:10])
        lag = np.linalg.norm(q[lag_at]-target)
        d = debt(code, clock, q[K], cap)
        g = r['grades'][0]
        data.append(dict(index=[s['panel'],*s['index']], branch=s['branch'],
                         measured=d, old=s['won'], new=g['win'], hit=g['hit'],
                         speed=g['exit'][3] if g['hit'] else None, lag=lag))
    report = {}
    for b in ('wide','rejoin'):
        for i in (True,False):
            for j in (True,False):
                part = [r for r in data if r['old']==i and r['new']==j and r['branch']==b]
                if not part:
                    continue
                take = lambda key: np.array([x[key] for x in part if x[key] is not None])
                y = take('speed')
                ratio = take('measured').max(1)
                report[b+str(int(i))+str(int(j))] = dict(
                    n=len(part), over=int((ratio>1.).sum()), debt=np.median(ratio),
                    lag=np.median(take('lag')), hits=len(y), speed=np.median(y) if len(y) else None)
    return dict(cap=cap, report=report, movements=data)


def census(files):
    rows = []
    for role in ROLES:
        for i in range(24):
            path = FIELD/f'{role}-{i}.json.gz'
            files.add(path)
            g = history.read(path)['game']
            for p,k,j,r,offset,trial,_ in witness.windows(g):
                if j:
                    at = r['tick']-offset
                    prefix = p['obs'][:at+K+1]
                    signature = sha256(json.dumps(prefix).encode()).hexdigest()
                    issued = p['placements']['delivered'][j]
                    rows.append(dict(role=role, index=[i,k,j], branch=trial.get('branch','wait'),
                                     early=k==0 and j<=2, prefix=signature,
                                     hit=bool(issued['near_contact']), won=issued['near_landed']))
    return rows


def report():
    files = {ROOT/'PROTOCOL.md', old.TRANSFER, Path(__file__), Path(old.__file__),
             Path(history.__file__), Path(trial.__file__), Path(witness.__file__), FIELD/'summary.json'}
    result = audit(old.verify(old.TRANSFER)['rows'])
    print(result['cap'], result['report'])
    rows = census(files)
    counts = {}
    for k, subset in [('all',rows),('distinct',list({r['prefix']:r for r in rows}.values()))]:
        counts[k] = {key:Counter(r['branch'] for r in subset if select(r))
                     for key,select in [('attempts',lambda r:True),('faults',lambda r:not r['won']),
                                        ('miss',lambda r:not r['hit']),
                                        ('early_fault',lambda r:not r['won'] and r['early'])]}
    print(counts)
    trial.save(AUDIT, files, field=rows, census=counts, **result)


if __name__ == '__main__':
    report()
