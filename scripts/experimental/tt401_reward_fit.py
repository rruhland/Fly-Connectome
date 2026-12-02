"""Fine-tune a direct controller by physical rewards from paired full training games."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt302_original_stereo_replay as camera, tt386_direct_rehearsal as direct
from . import tt388_direct_transfer as study, tt391_residual_direct as raw
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt401_reward_fit')
MODEL = ROOT/'policy.npz'
G, LAW = study.law.G, study.law
N_GENERATIONS = 8
DIRECTIONS = 4
SEED = 401021226


class Adjust:
    """A direct visual feedback correction to the original motor field's joint target."""
    def __init__(self, base, home, weights):
        self.base = base
        self.home = np.array(home)
        self.weights = weights
        self.policy_hash = _hash(MODEL) if MODEL.exists() else 'training'
        self.calls = Counter()
        self.dist = []
        self.begin()

    def begin(self):
        self.raw = raw.Ordinary(self.base, self.home)
        self.calls.clear()
        self.incoming = False
        self.forward_progress = 0.

    def command(self, x, q, ref, stride, lo, hi):
        goal = self.raw.get(x, q).copy()
        seen = x is not None
        if seen:
            x = np.array(x)
            if x[4] < -.9 and x[1] < -.55:
                if not self.incoming:
                    self.forward_progress = 0.
                self.incoming = True
                activation = np.clip((-.52-x[1])/.75, 0., 1.)
                state = np.r_[1., np.clip(x[0]/.42,-1.,1.), np.clip((x[2]-1.12)/.25,-1.,1.),
                              np.clip(x[5]/3.,-1.,1.)]
                goal[:5] += activation*(self.weights @ state)
            elif self.incoming and x[4] > .9:
                # A public outbound flight gives weak progress credit before a legal score.
                self.forward_progress = max(self.forward_progress, float(np.clip((x[1]+1.5)/2.,0.,1.)))
                if x[1] > .1:
                    self.incoming = False
        self.calls['ticks'] += 1
        return raw.wire(goal, ref, stride, lo, hi), x, 0


def train():
    ROOT.mkdir(exist_ok=True, parents=True)
    design = study.assign()['decks']['practice']
    ready = np.asarray(_read(LAW.SOURCE)['ready'])
    rng = np.random.default_rng(SEED)
    weights = np.zeros((5,4))
    trace_path = ROOT/'course.json.gz'
    trace = _read(trace_path) if trace_path.exists() else []
    if len(trace) > N_GENERATIONS:
        raise ValueError('Wrong generation count')
    with np.load(G.MP.BANK) as data:
        base = G.MP.DeepField(data, 'local')
    with (LAW.coach(LAW.draw, Counter()), LAW.h.old.base.native.driver.enabled(),
          camera.stock.centered(ready), closing(LAW.OP.arena()) as arena):
        cam, rig, stride, lo, hi = camera.stock.resources(arena)
        dummy = SimpleNamespace(priors=SimpleNamespace(digest=lambda: {}),serial=0)
        with closing(cam):
            for g in range(N_GENERATIONS):
                noises = rng.normal(size=(DIRECTIONS,5,4))
                noises /= np.sqrt((noises**2).mean(axis=(1,2)))[:,None,None]
                ids = rng.choice(len(design['assessment']),size=DIRECTIONS,replace=False)
                reply_seeds = rng.integers(1,2**30,size=DIRECTIONS)
                if g < len(trace):
                    weights = np.array(trace[g]['endpoint'])
                    continue
                results = []
                balances = []
                for direction, index, seed in zip(noises,ids,reply_seeds,strict=True):
                    card = dict(design['assessment'][index],reply_seed=int(seed))
                    shot = design['shots'][str(card['id'])]
                    scores = []
                    for sign in (-1,1):
                        actor = Adjust(base,ready,weights+.065*sign*direction)
                        row = direct.play(actor)(arena,cam,rig,stride,lo,hi,ready,card,shot,None,dummy,
                                                G.COURSE.OPTIC,'frozen',design['cap'])
                        physical = row['score']['learner']
                        fitness = np.log1p(physical)+.10*actor.forward_progress
                        scores.append(fitness)
                        results.append(dict(card=card,sign=sign,fitness=float(fitness),visual=actor.forward_progress,
                                            score=row['score'],events=row['events'],placements=row['placements'],
                                            commands=row['actions']))
                    balances.append(scores[1]-scores[0])
                reward_delta = np.array(balances)
                # Paired updates are bounded to one small physical angular adjustment per generation.
                gradient = np.mean(noises * reward_delta[:,None,None],axis=0)
                weights = np.clip(weights+.025*gradient/max(np.max(np.abs(gradient)),.10),-.18,.18)
                trace.append(dict(generation=g,endpoint=weights.tolist(),games=results))
                _write(trace_path,trace)
                print('generation',g+1,[r['score']['learner'] for r in results],flush=True)
    np.savez_compressed(MODEL,weights=weights)


def evaluate(role):
    blank = role.startswith('blank-')
    cohort = role.removeprefix('blank-')
    weights = np.zeros((5,4))
    if not blank:
        with np.load(MODEL) as f:
            weights = f['weights']
    with np.load(G.MP.BANK) as data:
        actor = Adjust(G.MP.DeepField(data,'local'),_read(LAW.SOURCE)['ready'],weights)
    if blank:
        actor.policy_hash = 'zero-correction'

    with (study.assignment('held') if cohort == 'held' else nullcontext(),
          patch.object(G,'ContinuePlayer',direct.Checkpoint),
          patch.object(G.MP,'DeepField',lambda *args,**kw: None),
          patch.object(G.MP,'play',direct.play(actor))):
        study.benchmark.play(LAW.SOURCE,ROOT/f'{role}.json.gz','mixed')


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('train','tt381','held','blank-tt381','blank-held'))
    a=p.parse_args()
    train() if a.role=='train' else evaluate(a.role)
