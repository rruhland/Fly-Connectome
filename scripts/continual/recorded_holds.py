"""CL888. Matched observed, quiet and recurrent holds from the public Desk 65 CSV."""
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import stop_forecast_score as estimator
from .stop_forecast_score import prior, ROLES, digest, peak

ROOT = Path('artifacts/cl888_recorded_holds')
DATA = estimator.motion.DESK+'readings.csv'
PLANT = Path('scripts/continual/recall_plant.cjs')
STEP = prior.donor.STEP
SOURCES = ('recorded','quiet','plus','minus')


def quantize(a):
    return np.floor(np.asarray(a)/STEP+.5)*STEP


def records(data):
    for uid, seq in groupby(csv.DictReader(data.decode().splitlines()),key=lambda r:int(r['id'])):
        if uid < 51:
            continue
        rows = list(seq)
        def angles(prefix):
            return quantize([[float(t[prefix+'_'+k+'_deg']) for k in ('shoulder','elbow','wrist')] for t in rows])
        ts = np.asarray([float(t['read_ms']) for t in rows])
        assert np.all(np.diff(ts)>0) and not angles('enc')[0].any()
        yield uid,ts,angles('cmd'),angles('enc')


def windows(sent):
    # Evaluation mask only. Each read precedes the decision and its effects.
    for i in range(1, len(sent)-1):
        j = i
        while j<min(i+15,len(sent)-1) and np.array_equal(sent[j],sent[i-1]):
            j += 1
        if j>i:
            yield i,j


def analyze(data):
    state = json.loads(prior.donor.STATE.read_text())
    banks = {k:estimator.blank() for k in SOURCES}
    results = []
    with subprocess.Popen(['node',str(PLANT),'original'], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as plant:
        for uid,t,sent,recorded in records(data):
            plant.stdin.write(json.dumps(np.pad(sent,((0,0),(1,1))).tolist())+'\n')
            plant.stdin.flush()
            q = {'recorded':recorded}
            for k,v in json.loads(plant.stdout.readline()).items():
                q[k] = quantize(np.asarray(v)[:,1:4])
            forecasts = {}
            for k in SOURCES:
                forecasts[k],banks[k] = estimator.predict(q[k], sent, state, banks[k], lambda a:a)
            cases = []
            for i,j in windows(sent):
                for mask,end in [('held',j),('one',i+1),('three',i+3)]:
                    if end>j:
                        continue
                    values = {}
                    for k in SOURCES:
                        observed = q[k][i+1:end+1]-q[k][i]
                        pred = forecasts[k][i][0]
                        true = recorded[i+1:end+1]-recorded[i]
                        at = int(np.argmax(np.linalg.norm(observed-true,axis=1)))
                        values[k] = dict(peak=peak(observed),error=peak(observed-true),
                                         actual=observed[at].tolist(),recorded=true[at].tolist(),
                                         when=float(t[i+at+1]),
                                         forecast={a:peak(pred[a][:end-i]) for a in ROLES})
                    cases.append(dict(mask=mask,i=i,end=end,start=float(t[i]),ms=float(t[end]-t[i]),values=values))
            results.append(dict(uid=uid,intervals=len(t)-1,cases=cases))
        plant.stdin.close()
    assert plant.returncode==0 and [x['uid'] for x in results]==list(range(51,59))
    return results


def summarize(rows, mask, source):
    blocks = []
    for row in rows:
        cases = [c['values'][source] for c in row['cases'] if c['mask']==mask]
        if cases:
            blocks.append(cases)
    if not blocks:
        return None
    def mean(fn):
        return float(np.mean([np.mean([fn(c) for c in cases]) for cases in blocks]))
    mae = {k:mean(lambda c:abs(c['peak']-c['forecast'][k])) for k in ROLES}
    worst = {k:max(max(0.,c['peak']-c['forecast'][k]) for group in blocks for c in group) for k in ROLES}
    return dict(activations=len(blocks),windows=sum(map(len,blocks)),mae=mae,worst=worst,
                observed=mean(lambda c:c['peak']),discrepancy=mean(lambda c:c['error']))


def discrepancy(rows):
    # Exploratory only. Use one example per uninterrupted hold.
    result = {}
    for k in SOURCES[1:]:
        worst, comparable, opposite = [], [], []
        for r in rows:
            held = [c for c in r['cases'] if c['mask']=='held']
            if not held:
                continue
            worst.append(max(held, key=lambda c:c['values'][k]['error']) | {'uid':r['uid']})
            for i,c in enumerate(held):
                if i and c['i']==held[i-1]['i']+1:
                    continue
                v = c['values'][k]
                if min(np.linalg.norm(v['actual']),np.linalg.norm(v['recorded'])) >= 2*STEP:
                    comparable.append((r['uid'],c['i']))
                    if np.dot(v['actual'],v['recorded'])<0:
                        opposite.append((r['uid'],c['i']))
        result[k] = dict(worst=[dict(uid=c['uid'],start=c['start'],**c['values'][k]) for c in worst],
                         comparable=comparable, opposite=opposite)
    return result


def score(rows):
    panels = {'later':rows[1:],'all':rows,'without56':[x for x in rows[1:] if x['uid']!=56]}
    results = {p:{m:{k:summarize(r,m,k) for k in SOURCES} for m in ('held','one','three')}
               for p,r in panels.items()}
    real = results['later']['held']['recorded']
    e = real['mae']
    passed = (all(e['carry'] <= .9*e[k] for k in ('reset','cold','frozen')) and e['carry']<e['rotated']
              and real['worst']['carry'] <= real['worst']['reset'])
    return dict(panels=results,passed=passed,diagnostic=discrepancy(rows[1:]))


def main():
    start = process_time()
    data = subprocess.check_output(['git','show',DATA])
    rows = analyze(data)
    result = score(rows)
    files = [Path(__file__),PLANT,ROOT/'PROTOCOL.md',Path(estimator.__file__),
             Path(prior.__file__),Path(prior.donor.__file__),prior.donor.STATE,estimator.ROOT/'results.json']
    result.update(rows=rows,reference=DATA,source=sha256(data).hexdigest(),
                  hashes={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(result['panels']['later']['held']['recorded'],result['passed'])
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
