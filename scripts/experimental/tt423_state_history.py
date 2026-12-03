"""Distill successful direct joint corrections with a fixed recurrent sensory memory."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt421_joint_trim as assay
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt423_state_history')
MODEL = ROOT / 'readout.npz'
PLAN = ROOT / 'protocol.json'
SOURCE = assay.ROOT / 'assessment-plan.json'
WIDTH = 144
DT = 1/60


class Memory:
    """Fixed leaky nonlinear features of the current and recent camera and body states."""
    def __init__(self, home):
        self.home = np.asarray(home)[:5]
        rng = np.random.default_rng(4231203)
        self.input = rng.normal(size=(23, WIDTH)) / np.sqrt(8)
        self.offset = rng.uniform(-.5, .5, WIDTH)
        self.mix = np.repeat([.20,.45,.80], WIDTH//3)
        self.perm = rng.permutation(WIDTH)
        self.gains = rng.choice([-1.,1.], size=WIDTH) * .65
        self.reset()

    def reset(self):
        self.h = np.zeros(WIDTH)
        self.prev = None

    def observe(self, x, q, ref):
        if x is None:
            sight = np.zeros(6)
        else:
            sight = (np.asarray(x) - [0.,-1.,1.,0.,0.,0.]) / [.32,.55,.23,1.6,4.,2.8]
        dq = np.zeros(5) if self.prev is None else (q[:5]-self.prev)/.065
        raw = np.r_[sight, (q[:5]-self.home)/.8, (ref[:5]-q[:5])/.22, dq, x is None, 1.]
        self.prev = q[:5].copy()
        raw = np.clip(raw, -4., 4.)
        self.h += self.mix * (np.tanh(raw@self.input + self.offset + self.gains*self.h[self.perm])-self.h)
        return np.r_[raw,self.h]


def sources():
    p = Path('artifacts')
    return sorted([*p.glob('tt408_central_accrual/practice-*.json.gz'),
                   *p.glob('tt411_central_course/practice-*.json.gz'),
                   *p.glob('tt409_lateral_course/*/practice.json.gz'),
                   p/'tt412_combined_course/practice/practice.json.gz'])


def examples(tapes):
    X, Y, weights, ids = [], [], [], set()
    for tape in tapes:
        memory = Memory(tape['ready'])
        for row in tape['rows']:
            release = row['shot']['id']
            if release in ids:
                raise ValueError(f'Duplicate practice release {release}')
            ids.add(release)
            memory.reset()
            actions = np.asarray(row['actions'])
            logs = row['tt408']['sensor']
            features = [memory.observe(v['camera'], np.asarray(v['q']), np.asarray(v['ref'])) for v in logs]
            offers = {o['leg']:o for o in row['placements']['delivered']}
            for j,o in offers.items():
                if not o['near_landed'] or not o['near_contact'] or j+1 not in offers:
                    continue
                # Native outcomes choose already earned training windows only. All features and outputs are causal.
                start = max(0, int(o['far_contact']['time']/DT))
                end = min(len(logs)-1,int(o['near_contact']['time']/DT))
                select = [t for t in range(start,end+1) if logs[t]['phase']==-1 and logs[t]['camera'] is not None]
                if not select:
                    continue
                for t in select:
                    X.append(features[t])
                    Y.append(actions[t,:5] - np.asarray(logs[t]['plain'])[:5])
                    weights.append((1. if logs[t]['owner'] is not None else .45) / np.sqrt(len(select)/20))
    return np.asarray(X), np.asarray(Y), np.asarray(weights), ids


def fit():
    ROOT.mkdir(exist_ok=True, parents=True)
    paths = sources()
    design = dict(source={str(p):_hash(p) for p in paths}, assessment=_hash(SOURCE),
                  incumbent=_hash(assay.wider.MODEL), seed=4231203, width=WIDTH, ridge=3., authority=.55,
                  comparison='Use the already seen TT421 16-start wider evaluation as a development panel. '
                             'Fit only earlier practice files. Seek more exact opening returns and fuller points; '
                             'a gain requires fresh verification before promotion.')
    if PLAN.exists() and design != _read(PLAN):
        raise ValueError('Changed sources or design')
    _write(PLAN, design)
    x, y, w, ids = examples(_read(path) for path in paths)
    if ids & {v['id'] for v in _read(SOURCE)['assessment']}:
        raise ValueError('Practice overlaps the evaluation deck')
    gram = x.T @ (w[:,None]*x) + design['ridge'] * np.eye(x.shape[1])
    coef = np.linalg.solve(gram, x.T @ (w[:,None]*y))
    np.savez_compressed(MODEL, coef=coef)
    _write(ROOT/'fit.json',dict(model=_hash(MODEL), stages=len(paths), releases=len(ids), labels=len(x), features=x.shape[1]))


class Pupil(assay.lesson.Carried):
    def __init__(self, model_path=MODEL):
        super().__init__(assay.wider.MODEL)
        self.plain = assay.center.PhaseField()
        self.memory = Memory(self.home)
        self.policy_hash = _hash(model_path)
        with np.load(model_path) as z:
            self.coef = z['coef']

    def begin(self):
        super().begin()
        if hasattr(self, 'memory'):
            self.memory.reset()
            self.plain.begin()

    def command(self, x, q, ref, stride, lo, hi):
        u, key, phase = super().command(x,q,ref,stride,lo,hi)
        base, _, _ = self.plain.command(x,q,ref,stride,lo,hi)
        h = self.memory.observe(x,q,ref)
        if x is not None and phase == -1:
            suggestion = np.clip(base[:5] + np.clip(h@self.coef,-.75,.75), -.8,.8)
            u[:5] += .55 * (suggestion-u[:5])
            u = np.clip((np.clip(ref+stride*u,lo,hi)-ref)/stride,-.8,.8)
            self.calls['history_readout'] += 1
        return u, key, phase


if __name__ == '__main__':
    fit()
    # Use the exact opponent and starts of the reference; keep all generated files in this experiment.
    _write(ROOT/'assessment-plan.json', _read(SOURCE))
    pinned = dict(source=_hash(assay.wider.MODEL),decks={'assessment':_hash(SOURCE)})
    with patch.object(assay,'ROOT',ROOT), patch.object(assay,'enroll',lambda:pinned), patch.object(assay,'Trim',lambda _:Pupil()):
        assay.run('assessment','history',None)
