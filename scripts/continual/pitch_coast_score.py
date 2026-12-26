"""CL1448. Recover both the projected departure and the bounded pitch step."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import pitch_coast as candidate, renew_motion_score as base
from .pitch_coast import ROOT
from .renew_motion_score import prior,screen,PANELS,MODES


def outside(obs):
    return any(mark is not None and abs(mark['y'])>.076 for mark in obs['samples'])


def slow(v):
    return np.clip(0.,v-4,v+4)


def audit(panel,mode):
    raw = base.follow
    class Departure(screen.Clock):
        def __init__(self):
            super().__init__()
            self.past = False

        def read(self,t):
            nonlocal depart
            self.past |= outside(t['obs'])
            depart = self.past
            return super().read(t)
    depart = False
    def follow(model,clock,body,u,v,ratio,speed):
        return slow(v) if depart else raw(model,clock,body,u,v,ratio,speed)
    with (candidate.setting(),patch.object(screen,'Clock',Departure),
          patch.multiple(base,ROOT=ROOT,follow=follow)):
        base.audit(panel,mode)


def compare(rows):
    out = {}
    for seed,r in rows.items():
        tr = r['trace']
        i = next((j for j,t in enumerate(tr) if outside(t['obs'])),None)
        if i is None:
            continue
        n = next((j for j in range(i,len(tr)) if tr[j].get('renewed')),None)
        later = [c['time'] for c in r['contacts'] if c['time']>tr[i]['obs']['now']+1e-9]
        out[seed] = dict(alert=i,first=n,later=later,early=not tr[i]['started'])
    return out


def judge(paired):
    return (not paired['loss'] and
            all(paired[k]['learner']['fast']<paired[k]['reset']['fast'] for k in ('issued','measured')))


def main(modes):
    t = process_time()
    src = base.ROOT/'results.json'
    files = {src,Path(candidate.__file__),Path(__file__),Path(candidate.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    data,cpu = {},0.
    for panel in PANELS:
        scores,traces = {},{}
        for m in modes:
            a,x,c = prior.fixed.load(ROOT/panel/m,files)
            cpu += c
            b,y,_ = prior.fixed.load(base.ROOT/panel/m,files)
            d,z,_ = prior.fixed.load(screen.PANELS[panel]/m,files)
            a.update(base.behavior(a,x))
            assert (a['profiles']==[1]*4)==(m=='frozen')
            changes = {i:base.first_change(r,y[i]) for i,r in x.items() if not r['offer']}
            events = compare(x)
            for i,j in changes.items():
                if j is not None:
                    assert events[i]['first']<=j
                if m=='frozen':
                    assert x[i]==traces['vision'][i]
            paired = prior.fixed.contrast(a,b,x,y)
            control = prior.fixed.contrast(a,d,x,z)
            scores[m] = dict(active=a,first_change=changes,versus_reuse=paired,versus_original=control,
                             alerts=events,passes=judge(paired))
            traces[m] = x
            print(panel,m,a['hits'],a['reached'],a['room'],a['opening'],a['triples'],judge(paired))
        learning = prior.fixed.contrast(*(scores[m]['active'] for m in MODES),
                                         *(traces[m] for m in MODES)) if 'frozen' in modes else None
        data[panel] = dict(scores=scores,learning=learning)
    d = dict(results=data,cpu=cpu+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)>2:
        audit(*sys.argv[1:])
    else:
        main(MODES if len(sys.argv)==1 else ('vision',))
