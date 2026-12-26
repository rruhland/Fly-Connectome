"""CL1231. Study a fourth approach after a pair of learned responses."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import movement_field as prior,motion_lessons_score as training
from .movement_field import play,desk,camera_carry,player,changing_clock,HEIGHTS
import numpy as np

ROOT = Path('artifacts/cl1231_after_motion')
BANK = ROOT/'examples.json'
ROLES = ('follow','coast','repeat')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def point(t,old,origin,delta,prior):
    e = t['effect']
    if e['n']+1+int(bool(e['cue']))!=4:
        return
    # Change only the class for the original normalization.
    f = training.point(dict(t,effect=dict(e,n=e['n']-1)),old,origin,delta,prior)
    if f:
        return [4.,*f[1:]]


def extract():
    rows = []
    step = training.linear.STEP
    for g in range(4):
        raw = training.sim.play.read(training.run.path(g))
        for k in training.ROLES:
            history = [r for r in raw if r['role']==k]
            for r,report in zip(history,training.last.replay(history),strict=True):
                hits = [h['speed']>.05 and h['rise']>=.045 for h in r['contacts']]
                triple = hits[1:4]==[True]*3
                weight = 1. if triple else .2 if hits[1:3]==[True]*2 else .025
                old = origin = np.array(r['prefix']['origin'][1:4])/step
                delta = np.zeros(3)
                cut = None
                for j,t in enumerate(r['trace']):
                    if t['readout'] and cut is None:
                        cut = j
                    now = np.array(t['issued'][1:4])/step
                    if cut is not None and j-cut<30:
                        x = point(t,old,origin,delta,report['prior'])
                        if x:
                            rows.append((x,(now-old).tolist(),weight))
                    delta,old = now-old,now
    return sorted(rows)


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('recent')
        self.after = role


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,after=learner.after)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='after_motion',episode=episode):
            yield


if __name__=='__main__':
    if sys.argv[1]=='extract':
        rows = extract()
        data = json.dumps(rows,allow_nan=False)+'\n'
        if BANK.exists():
            assert BANK.read_text()==data
        else:
            BANK.write_text(data)
        print(len(rows),sum(any(y) for x,y,w in rows),sum(w==1 for x,y,w in rows))
    else:
        g = int(sys.argv[1])
        with setup(g):
            play.generate(g)
