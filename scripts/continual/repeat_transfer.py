"""CL962. Learn movement statistics from optically sustained play."""
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np

from . import low_rebound as sim, motion_prior as prior

ROOT = Path('artifacts/cl962_repeat_transfer')
SCRIPT = 'repeat_transfer'
PRIOR = ROOT/'prior.json'
ROLES = ('broad','unscaled','temporal')


def train():
    examples, periods, seeds = [], [], []
    for g in range(4):
        for r in sim.job.sim.play.read(sim.trial.ROOT/f'part-{g}.json.gz'):
            if r['role']!='broad':
                continue
            tape = r['trace']
            seen = {}
            for j,t in enumerate(tape):
                if t.get('started') and not t.get('stopped') and t['effect']['n']:
                    seen.setdefault(t['effect']['n'], j)
            if len(seen)<8:
                continue
            assert list(seen)==list(range(1,len(seen)+1))
            periods.extend(np.diff(list(seen.values())).tolist())
            first = next(j for j,t in enumerate(tape) if t.get('readout'))
            last = max(j for j,t in enumerate(tape) if t.get('readout'))
            examples.append(np.diff([t['issued'][1:4] for t in tape[first-1:last+1]],axis=0))
            seeds.append(r['seed'])
    lags = prior.moments(examples,64)
    return dict(seeds=seeds, steps=sum(map(len,examples)), periods=periods,
                scale=median(periods), lags=lags.tolist())


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        state = train()
        PRIOR.write_text(json.dumps(state,allow_nan=False)+'\n')
        print(state['seeds'],state['steps'],state['scale'])
    else:
        sim.run(ROOT,SCRIPT,ROLES)
