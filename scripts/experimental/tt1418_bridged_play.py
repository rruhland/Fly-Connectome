"""Match all four TT1374 two-return games after reviewing their optical histories."""
from pathlib import Path
from unittest.mock import patch

from . import tt1417_tail_review as review
from .tt4_transfer_trial import _hash, _read, _write

pairs = review.source.pairs
rig, panel = pairs.rig, pairs.panel
ROOT = Path('artifacts/tt1418_bridged_play')
PLAN = ROOT/'protocol.json'


def run():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(review.candidate.__file__), review.ROOT/'summary.json',
             pairs.PLAN, pairs.ROOT/'summary.json']
    _write(PLAN, dict(indices=pairs.INDICES, cap=pairs.CAP,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Development after TT1417. Repeat TT1374 with the same practiced pose '
        'and initial memory on all four starts, substituting only TT1416 for TT1371. '
        'Stop after two paid legal returns or real arm fault.'))
    deck = pairs.checked()
    with rig.setup(3, 'common134') as (env, fit):
        player = pairs.trial.practice.Look(_read(pairs.trial.practice.FIT)['pose'])
        hardware = rig.hardware(env[0])
        for i in pairs.INDICES:
            with patch.object(panel.phase.L, 'WristOnly', review.candidate.OccludedArc):
                game = panel.play(env, fit, player, _read(pairs.START), deck, 'bridge', i,
                                  pairs.CAP, 40.)
            _write(ROOT/f'bridge-{i:02}.json.gz', dict(game, protocol=_hash(PLAN), hardware=hardware))
            print(i, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
