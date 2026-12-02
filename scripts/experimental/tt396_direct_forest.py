"""Predict one five-joint position reference from camera history and measured motion."""
from argparse import ArgumentParser
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt386_direct_rehearsal as direct, tt388_direct_transfer as study
from . import tt391_residual_direct as source, tt392_mixed_demonstrations as mixed
from . import tt394_wide_motor_corpus as wide
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt396_direct_forest')
MODEL = ROOT / 'policy.npz'


class History:
    def __init__(self):
        self.sights = deque(maxlen=5)
        self.angles = deque(maxlen=5)

    def observe(self, x, q):
        sight = np.r_[x, 1.] if x is not None and np.isfinite(x).all() else np.zeros(7)
        self.sights.append(sight)
        self.angles.append(np.asarray(q[:5], dtype=float).copy())
        current = self.angles[-1]
        return np.concatenate((sight, self.sights[0], current, current-self.angles[0]))


def samples():
    runs, _, excluded = source.public_runs()
    mixed_tape = _read(mixed.OUT)
    for card, row in zip(mixed_tape['cards'], mixed_tape['rows'], strict=True):
        trace = row['tt392']
        runs.append((card['id'], 'mixed', row, mixed_tape['ready'],
                     trace['x'], trace['q'], trace['ref']))
    manifest = _read(wide.ROOT / 'corpus.json')
    archived = _read(wide.SOURCE)
    for item, row in zip(manifest['points'], archived['rows'], strict=True):
        if item['max_camera_disagreement'] > 1e-8 or item['unresolved_camera_clocks']:
            continue
        with np.load(item['path']) as data:
            runs.append((item['id'], 'long-course', row, archived['ready'], data['x'], data['q'], data['ref']))
    stride, lo, hi = source.rails()
    features, errors, weights = [], [], []
    for ident, _, row, home, vision, qs, recorded_refs in runs:
        if ident in excluded or len(vision) != len(row['actions']):
            raise ValueError('Held launch in training or missing physical observation')
        history = History()
        ref = np.array(home)
        paid = np.array([s['landing'] for s in row['score']['shots'] if s['side'] == 1])
        for t, (x, q, u) in enumerate(zip(vision, qs, row['actions'], strict=True)):
            q = np.asarray(q)
            if recorded_refs is not None:
                ref = np.array(recorded_refs[t])
            next_ref = np.clip(ref+stride*np.array(u), lo, hi)
            features.append(history.observe(x, q))
            errors.append((next_ref[:5]-q[:5])/stride[:5])
            # Ordinary legal landings mark the demonstration around each successful shot.
            i = np.searchsorted(paid, t/60.)
            upcoming = i < len(paid) and paid[i] - t/60. < 1.4
            moving = np.max(np.abs(u[:5])) > .08
            weights.append((1. if upcoming else .45) * (1. if moving else .20))
            ref = next_ref
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez('/tmp/tt396-training.npz', x=features, y=errors, weights=weights)
    _write(ROOT / 'sources.json', dict(releases=sorted({i for i,*_ in runs}),
                                       points=len(runs), controls=len(weights), features=len(features[0]),
                                       older=manifest['source_sha256'], mixed=_hash(mixed.OUT)))


class Policy:
    def __init__(self):
        self.policy_hash = _hash(MODEL)
        self.calls = Counter()
        self.dist = []
        with np.load(MODEL) as f:
            for name in ('roots','left','right','feature','threshold','values'):
                setattr(self, name, f[name])
        self.begin()

    def begin(self):
        self.history = History()
        self.calls.clear()

    def command(self, x, q, ref, stride, lower, upper):
        features = self.history.observe(x, q)
        nodes = self.roots.copy()
        for _ in range(32):
            active = self.left[nodes] >= 0
            if not active.any():
                break
            n = nodes[active]
            nodes[active] = np.where(features[self.feature[n]] <= self.threshold[n], self.left[n], self.right[n])
        if np.any(self.left[nodes] >= 0):
            raise ValueError('Unexpected non-terminal tree node')
        proposals = self.values[nodes]
        # Average the most mutually consistent joint vectors. Each vector belongs
        # to one training neighborhood and keeps all five joint targets together.
        center = np.median(proposals, axis=0)
        near = np.argsort(((proposals-center)**2).sum(1))[:len(nodes)//2]
        target = ref.copy()
        target[:5] = q[:5]+stride[:5]*proposals[near].mean(0)
        u = np.clip((np.clip(target, lower, upper)-ref)/stride, -.8, .8)
        self.calls['inference'] += 1
        return u, features, 0


def play(cohort):
    law = study.law
    reader = Policy()
    from contextlib import nullcontext
    with (study.assignment('held') if cohort == 'held' else nullcontext(),
          patch.object(law.G.MP, 'DeepField', lambda *a, **kw: None),
          patch.object(law.G, 'ContinuePlayer', direct.Checkpoint),
          patch.object(law.G.MP, 'play', direct.play(reader))):
        study.benchmark.play(law.SOURCE, ROOT / f'{cohort}.json.gz', 'mixed')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('samples','held','tt381'))
    action = parser.parse_args().action
    samples() if action == 'samples' else play(action)
