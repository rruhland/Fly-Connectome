"""CL889. Distinguish starting state disagreement from motion following a held command."""
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import recorded_holds as old
from .recorded_holds import peak, digest

ROOT = Path('artifacts/cl889_hold_state')
ROLES = ('quiet','absolute','zero','position','velocity','both','frozen','cold','swapped')


class Fit:
    def __init__(self):
        self.gram = np.tile(.25*np.eye(2), (15,1,1))
        self.rhs = np.zeros((15,2))

    def update(self, x, y):
        # At read i, labels for starts i-1, i-2, ... have just arrived.
        n = len(x)
        self.gram[:n] += np.einsum('hja,hjb->hab', x, x)
        self.rhs[:n] += np.einsum('hja,hj->ha', x, y)

    def read(self, x, mode='both'):
        if mode == 'both':
            weights = np.linalg.solve(self.gram,self.rhs[...,None])[...,0]
            return weights @ x.T
        j = ('position','velocity').index(mode)
        return np.outer(self.rhs[:,j]/self.gram[:,j,j], x[:,j])


def corrections(error, online, cold, frozen):
    features = np.stack((error,np.diff(error,axis=0,prepend=0.)),axis=-1)
    for i, x in enumerate(features):
        if i:
            stop = max(i-15,0)
            label = error[i]-error[stop:i][::-1]
            for fit in (online,cold):
                if fit is not None:
                    fit.update(features[stop:i][::-1],label)
        if frozen is not None:
            correction = {k:online.read(x,k) for k in ('position','velocity','both')}
            correction.update(frozen=frozen.read(x),cold=cold.read(x),
                              swapped=np.roll(correction['both'],-1,axis=1))
            yield i,correction


def grade(uid,t,u,q,quiet,online,cold,frozen):
    error = q-quiet
    windows = dict(old.windows(u))
    rows = []
    for i, adjust in corrections(error,online,cold,frozen):
        if i not in windows:
            continue
        j = windows[i]
        # On the scored prefix all future targets are identical to the previous one.
        recorded = q[i+1:j+1]-q[i]
        expected = quiet[i+1:j+1]-quiet[i]
        idx = int(np.argmax(np.linalg.norm(expected-recorded,axis=1)))
        pred = dict(quiet=expected,absolute=expected-error[i],zero=np.zeros_like(expected))
        pred.update({k:expected+v[:j-i] for k,v in adjust.items()})
        rows.append(dict(uid=uid, i=i, j=j, start=t[i], at=t[i+1+idx], start_error=error[i].tolist(),
                         end_error=error[i+1+idx].tolist(),truth=recorded[idx].tolist(),
                         estimate={k:v[idx].tolist() for k,v in pred.items()},
                         vector={k:peak(v-recorded) for k,v in pred.items()},
                         magnitude={k:abs(peak(v)-peak(recorded)) for k,v in pred.items()}))
    return rows


def replay(data):
    from copy import deepcopy
    online, cold, frozen = Fit(), None, None
    results = []
    with subprocess.Popen(['node',str(old.PLANT),'original'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as p:
        for uid,group in groupby(csv.DictReader(data.decode().splitlines()),key=lambda r:int(r['id'])):
            rows = list(group)
            def angles(prefix):
                return old.quantize([[float(t[prefix+'_'+k+'_deg']) for k in ('shoulder','elbow','wrist')]
                                     for t in rows])
            u,q = angles('cmd'), angles('enc')
            t = np.array([float(row['read_ms']) for row in rows])
            p.stdin.write(json.dumps(np.pad(u,((0,0),(1,1))).tolist())+'\n')
            p.stdin.flush()
            sim = np.asarray(json.loads(p.stdout.readline())['quiet'])
            quiet = old.quantize(sim[:,1:4])
            if uid == 51:
                cold,frozen = Fit(),deepcopy(online)
            results.extend(grade(uid,t,u,q,quiet,online,cold,frozen))
        p.stdin.close()
    assert p.returncode == 0
    previous = json.loads((old.ROOT/'results.json').read_text())
    assert sha256(data).hexdigest()==previous['source']
    for row,(uid,c) in zip(results,[(r['uid'],c) for r in previous['rows'] for c in r['cases']
                                    if c['mask']=='held'],strict=True):
        assert (row['uid'],row['i'],row['vector']['quiet'])==(uid,c['i'],c['values']['quiet']['error'])
    return results


def score(rows):
    def panel(ids):
        groups = [[r for r in rows if r['uid']==uid] for uid in ids]
        return {field:{k:float(np.mean([np.mean([r[field][k] for r in group]) for group in groups]))
                       for k in ROLES} for field in ('vector','magnitude')}
    d = dict(first=panel([51]), later=panel(range(52,59)),
             without56=panel([k for k in range(52,59) if k!=56]))
    values = d['later']['vector']
    d['passed'] = (values['both']<=.9*min(values['zero'],values['quiet'])
                   and all(values['both']<values[k] for k in ('position','velocity','swapped','frozen')))
    return d


def main():
    start = process_time()
    data = subprocess.check_output(['git','show',old.DATA])
    rows = replay(data)
    d = score(rows)
    print(d)
    files = [Path(__file__),Path(old.__file__),old.PLANT,old.ROOT/'results.json',ROOT/'PROTOCOL.md']
    d.update(rows=rows,source=sha256(data).hexdigest(),
             hashes={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
