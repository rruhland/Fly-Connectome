"""Test search-free and assisted policies under an unannounced physical actuator delay."""
from argparse import ArgumentParser
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt386_direct_rehearsal as pupil, tt388_direct_transfer as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read

ROOT = Path('artifacts/tt389_actuator_delay')
LAG = 2


@contextmanager
def actuator_delay(steps):
    mp = study.law.G.MP
    original = mp.play

    def play(*args, **kwargs):
        arena = args[0]
        exchange = arena.exchange
        queue = deque(np.zeros_like(args[6]) for _ in range(steps))
        issued, applied = [], []

        def tick(near, far):
            queue.append(np.array(near, copy=True))
            send = queue.popleft()
            issued.append(np.asarray(near).tolist())
            applied.append(send.tolist())
            return exchange(send, far)

        with patch.object(arena, 'exchange', tick):
            result = original(*args, **kwargs)
        if result['actions'] != issued:
            raise ValueError('Actuator intercepted a different issued command path')
        expected = ([np.zeros_like(args[6]).tolist()] * steps + issued)[:len(applied)]
        if expected != applied:
            raise ValueError('Wrong physical delay or an extra command was executed')
        result['tt389'] = dict(delay_s=steps*arena.control_dt, changed=sum(a != b for a,b in zip(issued, applied)),
                               applied_sha256=digest_json(applied))
        return result

    with patch.object(mp, 'play', play):
        yield


def run(role, cohort, steps):
    ROOT.mkdir(exist_ok=True, parents=True)
    out = ROOT / f'{cohort}-{role}-lag{steps}.json.gz'
    g = study.law.G
    direct = role in ('pupil', 'corrected')
    if direct:
        pupil.checked()
        path = pupil.POLICY
        if role == 'corrected':
            from . import tt387_on_policy_direct as correction
            path = correction.AGGREGATE
            if _hash(path) != _read(correction.ROOT / 'dataset.json')['policy_sha256']:
                raise ValueError('Stale corrected policy')
        reader = pupil.Direct(path)
    existing = _read(out) if out.exists() else None
    if existing and any(abs(r['tt389']['delay_s'] - steps/60.) > 1e-8 or
                        (direct and r['tt386']['policy_sha256'] != reader.policy_hash)
                        for r in existing['rows']):
        raise ValueError('The earlier physical condition or pupil differs')
    with (study.assignment('held') if cohort == 'held' else nullcontext(),
          patch.object(g.MP, 'DeepField', lambda *a, **kw: None) if direct else nullcontext(),
          patch.object(g, 'ContinuePlayer', pupil.Checkpoint) if direct else nullcontext(),
          patch.object(g.MP, 'play', pupil.play(reader)) if direct else nullcontext(),
          actuator_delay(steps)):
        return study.benchmark.play(study.law.SOURCE, out, 'mixed')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('pupil','corrected','assisted'))
    parser.add_argument('--cohort', choices=('tt381','held'), default='held')
    parser.add_argument('--lag', choices=(0,LAG), type=int, default=LAG)
    args = parser.parse_args()
    run(args.role, args.cohort, args.lag)
