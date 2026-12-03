"""Learn a bounded direct joint-rate correction from paired whole-game returns."""
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import hadamard

from . import tt418_wider_recovery as wider
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt421_joint_trim')
PLAN = ROOT / 'protocol.json'
MODEL = ROOT / 'trim.json'
lesson = wider.recovery.lesson
center = lesson.center
G, MP = lesson.G, lesson.MP
RADIUS = .105


def enroll():
    if PLAN.exists():
        return _read(PLAN)
    pool = center.mixed.h.old.base.low.pool
    raw = pool.measured_launches(G.FEEDS)
    _, _, seeds, denied, limits, _ = pool.reference.candidate_pool()
    for path in {*G.manifests(before=421), wider.PLAN}:
        for row in G.fresh.records(_read(path)):
            idx = row.get('id', row.get('release'))
            if isinstance(idx, int):
                denied.add(idx)
            seeds.update(row[k] for k in ('seed', 'reply_seed') if isinstance(row.get(k), int))
    rng = np.random.default_rng(4211203)
    ids = sorted((i for i in pool.eligible(raw, denied, limits) if i % 16 == 7),
                 key=lambda i: pool.rotate(raw[i])['pos_x'])
    quartiles = [rng.permutation(g)[:12] for g in np.array_split(ids, 4)]
    if any(len(g) != 12 for g in quartiles):
        raise ValueError('Insufficient independent releases')
    def seed():
        while (s := int(rng.integers(1, 2**30))) in seeds:
            pass
        seeds.add(s)
        return s
    sets = {f'practice-{j}': [int(q[j]) for q in quartiles] for j in range(8)}
    sets['assessment'] = [int(i) for q in quartiles for i in q[8:]]
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, releases in sets.items():
        rng.shuffle(releases)
        cards = [dict(pool.card(i, 'full', j, seed()), opening='random', profile='reach', reply_seed=seed())
                 for j, i in enumerate(releases)]
        _write(ROOT / (name + '-plan.json'), dict(assessment=cards, shots={str(i):pool.rotate(raw[i]) for i in releases}, cap=G.CAP))
    # Nonconstant orthogonal columns ensure balanced, independent signed perturbations.
    directions = hadamard(8)[:, 1:6] * rng.choice([-1, 1], size=5)
    rng.shuffle(directions)
    plan = dict(source=_hash(wider.MODEL), directions=directions.tolist(), radius=RADIUS, seed=4211203,
                decks={k:_hash(ROOT / (k+'-plan.json')) for k in sets},
                decision='One mirrored whole-point reward contrast per direction over four common launches. '
                         'Fit one bounded five-lane joint-rate trim. Fixed direct policy under the stock wider opponent. '
                         'Assess on all 16 separate starts against unmodified TT412. Include all misses and far faults.')
    _write(PLAN, plan)
    return plan


class Trim(lesson.Carried):
    def __init__(self, beta):
        super().__init__(wider.MODEL)
        self.beta = np.asarray(beta, dtype=float)
        self.policy_hash = digest_json([self.policy_hash, self.beta.tolist()])

    def command(self, x, q, ref, stride, lo, hi):
        u, key, phase = super().command(x, q, ref, stride, lo, hi)
        if x is not None and phase == -1 and np.any(self.beta):
            # Ramp the signed feedback in as the visible ball reaches the near side.
            gain = np.clip((-1.03 - x[1]) / .37, 0., 1.)
            if gain:
                u = u.copy()
                u[:5] += gain * self.beta
                u = np.clip((np.clip(ref + np.clip(u, -.8, .8) * stride, lo, hi) - ref) / stride, -.8, .8)
                self.calls['trim'] += 1
        return u, key, phase


def run(stage, tag, beta):
    plan = enroll()
    deckfile = ROOT / (stage+'-plan.json')
    if _hash(deckfile) != plan['decks'][stage] or _hash(wider.MODEL) != plan['source']:
        raise ValueError('Changed assignment or starting controller')
    deck = _read(deckfile)
    dest = ROOT / (stage+'-'+tag+'.json.gz')
    player = Trim(beta)
    if dest.exists():
        result = _read(dest)
        if result['cards'] != deck['assessment'] or any(row['tt386']['policy_sha256'] != player.policy_hash for row in result['rows']):
            raise ValueError('Incompatible checkpoint')
        if len(result['rows']) == len(deck['assessment']):
            return result
    judge = center.teacher.game
    args = Namespace(n=len(deck['assessment']), mode='frozen', deck='assessment', cap=deck['cap'], feeds=G.FEEDS, resume=dest.exists())
    with (center.speed.enabled(), patch.object(center.core, 'draw', wider.wider.STOCK_DRAW),
          patch.object(judge, 'full', center.core), patch.object(MP, 'measured_launches', lambda _: {int(k):v for k,v in deck['shots'].items()}),
          patch.object(MP, 'play', center.direct.play(player)), patch.object(MP, 'DeepField', lambda *a, **kw: None)):
        judge.evaluate(args, lesson.SOURCE, deckfile, dest, 'full', center.direct.Checkpoint)
    return center.mixed.h.finished(dest, args.n)


def points(tape):
    return np.array([r['score']['learner'] for r in tape['rows']])


def train():
    plan = enroll()
    differences = []
    for j, v in enumerate(np.asarray(plan['directions'])):
        sides = [run(f'practice-{j}', tag, sign * RADIUS * v) for tag, sign in [('plus',1),('minus',-1)]]
        # First five earned returns still count individually. Limit domination by a single long practice point.
        differences.append(float(np.mean(np.minimum(points(sides[0]),5) - np.minimum(points(sides[1]),5))))
    direction = np.asarray(differences) @ np.asarray(plan['directions']) / 8
    beta = .08 * direction / max(.5, np.max(np.abs(direction)))
    _write(MODEL, dict(protocol=_hash(PLAN), contrast=differences, beta=beta.tolist()))
    return beta


if __name__ == '__main__':
    import sys
    mode = sys.argv[1]
    if mode == 'train':
        train()
    elif mode == 'entry':
        run('assessment','entry',np.zeros(5))
    elif mode == 'trained':
        m = _read(MODEL)
        if m['protocol'] != _hash(PLAN):
            raise ValueError('Changed practice protocol')
        run('assessment','trained',m['beta'])
    elif mode == 'enroll':
        enroll()
