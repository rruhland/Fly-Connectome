"""Independent practice and held launches for comparing search-free arm controllers."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as law
from . import tt381_play as benchmark
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt388_direct_transfer')
PLAN = ROOT / 'protocol.json'
SEED = 388021226
N = 8


def assign():
    """Draw without using scores. Block earlier physical launches and reply seeds."""
    if PLAN.exists():
        return _read(PLAN)
    source = law.h.old.base.low.pool
    raw = source.measured_launches(law.G.FEEDS)
    _, _, used_seeds, denied, bounds, _ = source.reference.candidate_pool()
    for file in law.G.manifests(before=388):
        for row in law.G.fresh.records(_read(file)):
            ident = row.get('id', row.get('release'))
            if isinstance(ident, int):
                denied.add(ident)
            used_seeds.update(row[k] for k in ('seed', 'reply_seed') if isinstance(row.get(k), int))

    rng = np.random.default_rng(SEED)
    pool = sorted(source.eligible(raw, denied, bounds), key=lambda i: source.rotate(raw[i])['pos_x'])
    groups = {key: [] for key in ('practice', 'held')}
    for quartile in np.array_split(pool, 4):
        selection = rng.choice(quartile, size=4, replace=False).tolist()
        groups['practice'].extend(selection[:2])
        groups['held'].extend(selection[2:])

    def next_seed():
        while True:
            seed = int(rng.integers(1, 2**30))
            if seed not in used_seeds:
                used_seeds.add(seed)
                return seed

    decks = {}
    for role, ids in groups.items():
        rng.shuffle(ids)
        cards = [dict(source.card(ident, 'full', j, next_seed()),
                      opening='random', profile='reach', reply_seed=next_seed())
                 for j, ident in enumerate(ids)]
        decks[role] = dict(assessment=cards, shots={str(i): source.rotate(raw[i]) for i in ids},
                           cap=law.G.CAP)
    plan = dict(seed=SEED, law_sha256=_hash(law.PLAN), feed_sha256=_hash(law.G.FEEDS),
                eligible_count=len(pool), decks=decks)
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, plan)
    return plan


@contextmanager
def assignment(role):
    plan = assign()
    deck = plan['decks'][role]
    folder = ROOT / role
    folder.mkdir(parents=True, exist_ok=True)
    active = folder / 'active-plan.json'
    if active.exists() and _read(active) != deck:
        raise ValueError('Saved assignment differs from the reserved launch set')
    if not active.exists():
        _write(active, deck)
    with (patch.object(law, 'seal', lambda: {'full_active': deck}),
          patch.object(law, 'ROOT', folder)):
        yield deck


@contextmanager
def use_raw_field():
    """Expose the already fitted one-step motor field through the original arm rails."""
    original_play = law.G.MP.play

    def play(*args, **kwargs):
        actor = args[10]
        calls = 0

        def act(tick, eye, optical, joints, reference, desired):
            nonlocal calls
            calls += 1
            return desired

        def forbidden(*args, **kwargs):
            raise AssertionError('Search-free receiver tried a simulator rollout')

        with (patch.object(actor, 'step', act),
              patch.object(actor, 'search', forbidden),
              patch.object(actor.engine, 'trajectories', forbidden)):
            result = original_play(*args, **kwargs)
        if calls != len(result['actions']) or result['searches']:
            raise ValueError('Every physical command must come from the one-step policy')
        result['tt388'] = dict(mode='original-raw-field', commands=calls)
        return result

    with patch.object(law.G.MP, 'play', play):
        yield


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('assign', 'baseline', 'raw'))
    parser.add_argument('--cohort', choices=('tt381', 'held'), default='held')
    args = parser.parse_args()
    plan = assign()
    if args.action == 'assign':
        print('Eligible', plan['eligible_count'], {k: [c['id'] for c in d['assessment']]
                                                  for k, d in plan['decks'].items()})
    else:
        context = assignment('held') if args.cohort == 'held' else nullcontext()
        with context, (use_raw_field() if args.action == 'raw' else nullcontext()):
            out = ROOT / f'{args.cohort}-{args.action}-mixed.json.gz'
            benchmark.play(law.SOURCE, out, 'mixed')
