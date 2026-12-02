"""Record the public observations and issued commands of a varied-practice teacher."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt360_high_vs_ordinary as banks, tt388_direct_transfer as study
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt392_mixed_demonstrations')
OUT = ROOT / 'teacher.json.gz'
PLAN = ROOT / 'teacher-plan.json'
BANK = banks.HIGH


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    decks = study.assign()['decks']
    train = decks['practice']['assessment']
    prohibited = {c['id'] for c in decks['held']['assessment'] + study.law.seal()['full_active']['assessment']}
    if any(c['id'] in prohibited for c in train):
        raise ValueError('A student test case appears in the teacher course')
    description = dict(
        cards=train, bank_sha256=_hash(BANK), weights_sha256=_hash(study.law.G.weights(BANK)),
        opponent_sha256=_hash(study.law.PLAN), source='Frozen TT352 high-practiced teacher under TT381 mixed law',
        observed='Every near control tick: public stereo ball fit, measured joint angles, issued reference, raw controller target. '
                 'The original game records the commands actually issued and all scores and misses.')
    if PLAN.exists() and _read(PLAN) != description:
        raise ValueError('Existing course was recorded with a different teacher or assignment')
    if not PLAN.exists():
        _write(PLAN, description)
    return description


def acquire():
    plan = seal()
    mp = study.law.G.MP
    original_play = mp.play

    def play(*args, **kwargs):
        actor = args[10]
        original_step = actor.step
        trace = {k: [] for k in ('x', 'q', 'ref', 'base')}

        def step(tick, eye, x, q, ref, base):
            if tick != len(trace['x']):
                raise ValueError('Missing camera or encoder control clock')
            for k, value in zip(trace, (x, q, ref, base), strict=True):
                trace[k].append(None if value is None else np.asarray(value).tolist())
            return original_step(tick, eye, x, q, ref, base)

        with patch.object(actor, 'step', step):
            row = original_play(*args, **kwargs)
        if len(row['actions']) != len(trace['x']):
            raise ValueError('Public observations and actual commands do not line up')
        row['tt392'] = trace
        row['tt392_plan_sha256'] = _hash(PLAN)
        return row

    if OUT.exists() and any(r.get('tt392_plan_sha256') != _hash(PLAN) for r in _read(OUT)['rows']):
        raise ValueError('Existing samples belong to another course')
    with study.assignment('practice'), patch.object(mp, 'play', play):
        study.benchmark.play(BANK, OUT, 'mixed')
    tape = _read(OUT)
    if tape['cards'] != plan['cards'] or len(tape['rows']) != len(plan['cards']):
        raise ValueError('Incomplete teacher course')


if __name__ == '__main__':
    acquire()
