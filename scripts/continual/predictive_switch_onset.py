"""CL1711 follow-up. Learn the initial memory preference from issued command size."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import predictive_switch as model, predictive_switch_trials as trial
from .predictive_switch_trials import ROOT,source,STEP,data

PLAN = ROOT/'ONSET.md'
LOCK = '07ff80bedfdcfe32e852314fe56ae3c6cd21db114e5176436da9264068ad6752'
OUT = ROOT/'onset.json.gz'
ROLES = ('recent_winner','size','rotated','rounded')


class Onset(model.Router):
    def __init__(self,prior,mode):
        super().__init__(prior)
        if mode not in ROLES:
            raise ValueError(mode)
        self.mode = mode
        self.pairs = []

    def key(self,du):
        counts = float(np.max(abs(du))/STEP)
        return float(np.rint(counts)) if self.mode=='rounded' else counts

    def prefer(self,key):
        pairs = [(x,j) for x,j in self.pairs if j in self.stored]
        if not pairs:
            return None
        if self.mode=='recent_winner':
            return pairs[-1][1]
        idx = min(reversed(range(len(pairs))),key=lambda i:abs(pairs[i][0]-key))
        if self.mode=='rotated':
            idx = (idx+len(pairs)//2)%len(pairs)
        return pairs[idx][1]

    def forecast(self,du,q):
        x = self.key(du[0])
        preferred = self.prefer(x)
        # Assign the prior by placing the preferred clone last. Restore true
        # last-use order after observing the movement for any future eviction.
        original = self.stored.copy()
        if preferred is not None:
            self.stored[preferred] = self.stored.pop(preferred)
        out = self.movement(du,q)
        chosen = out['selected']
        updated = self.stored[chosen]
        self.stored = original
        self.stored.pop(chosen,None)
        if len(self.stored)==self.capacity:
            self.stored.pop(next(iter(self.stored)))
        self.stored[chosen] = updated
        self.pairs.append((x,chosen))
        return dict(key=x,preferred=preferred,selected=chosen,error=out['error'])


def interleave(seq):
    order = []
    for g in range(4):
        block = [i for i,(row,*_) in enumerate(seq) if row['group']==g]
        b,t = block[:6],block[6:]
        for i,indices in enumerate(np.array_split(t,6)):
            order.extend([b[i],*map(int,indices)])
    assert sorted(order)==list(range(len(seq)))
    return order


def summary(rows):
    out = {}
    for k in ROLES:
        modes = {}
        for name,sample in (('switch',[r for r in rows if r['switch']]),
                            ('bounce',[r for r in rows if r['task']=='bounce']),
                            ('table',[r for r in rows if r['task']=='table'])):
            v = [r[k]['error'] for r in sample]
            modes[name] = dict(n=len(sample),first=float(np.mean([x[0] for x in v])),
                               all=float(np.mean([np.mean(x) for x in v])))
        out[k] = modes
    ok = (all(out['size']['switch']['first']<out[k]['switch']['first']
              for k in ('recent_winner','rotated')) and
          all(out['size'][k]['all']<=out['recent_winner'][k]['all'] for k in ('bounce','table')))
    return dict(stats=out,passes=ok,rows=rows)


def run(seq,order):
    players = {k:Onset(source.initial(),k) for k in ROLES}
    rows = []
    previous = None
    for i in order:
        r,du,q,_,_ = seq[i]
        moves = {k:m.forecast(du,q) for k,m in players.items()}
        rows.append(dict(index=i,task=r['task'],switch=previous is not None and previous!=r['task'],
                         **moves))
        previous = r['task']
    return summary(rows)


def main():
    assert data.digest(PLAN)==LOCK
    assert data.digest(trial.TRIAL)=='29e41181f18ad0de8c7e536b011b059b2cc09a572215ddf82bda71cb44b0a235'
    primary = data.read(trial.TRIAL)
    assert all(data.digest(k)==v for k,v in primary['pins'].items())
    seq = list(trial.stream())
    normal = run(seq,list(range(len(seq))))
    for r,y in zip(primary['rows'],normal['rows'],strict=True):
        assert y['recent_winner']['error']==r['errors']['router']
    mixed = run(seq,interleave(seq))
    for x in (normal,mixed):
        print(x['passes'],x['stats'])
    pins = {str(p.resolve().relative_to(Path.cwd())):data.digest(p)
            for p in (PLAN,Path(__file__),trial.TRIAL)}
    payload = dict(normal=normal,mixed=mixed,cpu=process_time(),pins=pins)
    with OUT.open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,allow_nan=False,separators=(',',':')).encode(),
                              mtime=0,compresslevel=4))
    print(process_time())


if __name__=='__main__':
    main()
