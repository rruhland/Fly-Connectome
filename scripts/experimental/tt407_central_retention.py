"""Estimate typical central rally length after the single TT404 coaching packet."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt404_center_handoff as teaching
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt407_central_retention')
PLAN = ROOT / 'central-plan.json'
N = 24


def assign():
    if PLAN.exists():
        return _read(PLAN)
    pool = teaching.center.mixed.h.old.base.low.pool
    raw = pool.measured_launches(teaching.G.FEEDS)
    _, _, used, denied, limits, _ = pool.reference.candidate_pool()
    for path in teaching.G.manifests(before=407):
        for row in teaching.G.fresh.records(_read(path)):
            index = row.get('id', row.get('release'))
            if isinstance(index, int):
                denied.add(index)
            used.update(row[k] for k in ('seed', 'reply_seed') if isinstance(row.get(k), int))
    rng = np.random.default_rng(4071202)
    remaining = sorted((i for i in pool.eligible(raw, denied, limits) if i % 16 == 12),
                       key=lambda i: pool.rotate(raw[i])['pos_x'])
    indices = [int(i) for group in np.array_split(remaining, 4)
               for i in rng.choice(group, N // 4, replace=False)]
    rng.shuffle(indices)

    def seed():
        while True:
            number = int(rng.integers(1, 2**30))
            if number not in used:
                used.add(number)
                return number

    cards = [dict(pool.card(i, 'full', j, seed()), opening='random', profile='reach', reply_seed=seed())
             for j, i in enumerate(indices)]
    deck = dict(assessment=cards, shots={str(i): pool.rotate(raw[i]) for i in indices},
                cap=teaching.G.CAP, checkpoint_sha256=_hash(teaching.MODEL),
                parent_sha256=_hash(teaching.center.MODEL), launch_pool_size=len(remaining))
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, deck)
    return deck


def run(role):
    deck = assign()
    if deck['checkpoint_sha256'] != _hash(teaching.MODEL) or deck['parent_sha256'] != _hash(teaching.center.MODEL):
        raise ValueError('The enrolled policies changed')
    # The pre-curriculum TT386 policy is an extra historical reference on these same cards.
    original = patch.object(teaching.center, 'PhaseField', lambda: teaching.center.direct.Direct(teaching.center.OLD))
    with (patch.object(teaching, 'seal', lambda: {'decks': {'central': deck}}),
          patch.object(teaching, 'ROOT', ROOT), patch.object(teaching, 'N', N),
          original if role == 'original' else nullcontext()):
        teaching.play('central', role)


def report():
    deck = assign()
    panels = {}
    for role in ('original', 'base', 'corrected'):
        source = ROOT / f'central-{role}.json.gz'
        rows = teaching.center.mixed.h.finished(source, N)
        if rows['cards'] != deck['assessment'] or rows['plan_sha256'] != _hash(PLAN):
            raise ValueError('Unexpected held cards')
        expected = deck['parent_sha256' if role == 'base' else 'checkpoint_sha256']
        if role == 'original':
            expected = _hash(teaching.center.OLD)
        ledgers = []
        for row in rows['rows']:
            if row['searches'] or row['tt386']['candidate_rollouts'] or row['tt386']['policy_sha256'] != expected:
                raise ValueError('Assessment had a different controller')
            game = teaching.physical.tally(row, 'central')
            del game['exact_inputs']
            ledgers.append(game)
        values = np.array([g['return_count'] for g in ledgers])
        counts = Counter()
        for game in ledgers:
            counts.update(game['counts'])
        positions = [v for g in ledgers for v in g['receive_lines']]
        panels[role] = dict(sha256=_hash(source), tally=counts, scores=values.tolist(), total=values.sum(axis=0).tolist(),
                            median=float(np.median(values[:, 0])), at_least_five=int(sum(values[:, 0] >= 5)),
                            at_least_ten=int(sum(values[:, 0] >= 10)), stopped=dict(Counter(g['outcome'] for g in ledgers)),
                            line_min=np.min(positions, axis=0).tolist(), line_max=np.max(positions, axis=0).tolist(),
                            games=ledgers)
    delta = np.array(panels['corrected']['scores'])[:, 0] - np.array(panels['base']['scores'])[:, 0]
    result = dict(plan_sha256=_hash(PLAN), panels=panels, better=int(sum(delta>0)),
                  tied=int(sum(delta==0)), worse=int(sum(delta<0)))
    _write(ROOT / 'results.json', result)
    for k, d in panels.items():
        print(k, d['total'], d['median'], d['at_least_five'], d['at_least_ten'], d['tally'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['assign', 'original', 'base', 'corrected', 'report'])
    role = parser.parse_args().role
    if role == 'assign':
        assign()
    elif role == 'report':
        report()
    else:
        run(role)
