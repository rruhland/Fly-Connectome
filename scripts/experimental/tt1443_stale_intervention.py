"""A retrospective 2³ intervention on the motor observations for TT1054 start 6910."""
from itertools import product
from pathlib import Path
from unittest.mock import patch

from . import tt1441_retained_play as study
from .tt4_transfer_trial import _hash, _read, _write

panel, pairs, rig = study.panel, study.pairs, study.rig
ROOT = Path('artifacts/tt1443_stale_intervention')
PLAN = ROOT/'protocol.json'
INDEX = 6
TICKS = (81, 82, 83)
MASKS = tuple(''.join(m) for m in product('01', repeat=3))


def path(mask):
    return ROOT/f'suppress-{mask}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = [Path(__file__), study.PLAN, study.path(INDEX),
            study.play.ROOT/'bridge-06.json.gz', pairs.path('planes', INDEX)]
    _write(PLAN, dict(ticks=TICKS, masks=MASKS, index=INDEX,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
        method='Historical causal check after TT1441. Same TT1416 tracker and initial '
        'motor on 6910. Remove only the motor observation on selected ticks 81, 82, 83, '
        'with 1 meaning suppressed. Recompute all arm motions and subsequent RGB. '
        'All eight masks, including unmodified control. No adjustment elsewhere. '
        'Continue to real arm fault or two paid returns.'))


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    assert p['masks'] == list(MASKS) and p['index'] == INDEX and p['ticks'] == list(TICKS)
    deck = study.checked()
    assert deck['assessment'][INDEX]['id'] == 6910
    return deck


def gated(mask, readings):
    class Intervention(study.sensor.arc.OccludedArc):
        def step(self, tick, image, q):
            x = super().step(tick, image, q)
            if tick in TICKS:
                # Keep the optical update, and change only what the motor receives.
                assert self.readout.turn is not None and x is not None
                age = tick - round(60*self.readout.turn[2])
                assert age/60 > study.sensor.OUTPUT_LIMIT
                readings.append(dict(tick=tick, age=age, estimate=x.tolist()))
                if mask[TICKS.index(tick)] == '1':
                    return None
            return x
    return Intervention


def run():
    design()
    deck = checked()
    with rig.setup(3, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        player = pairs.trial.practice.Look(_read(pairs.trial.practice.FIT)['pose'])
        for mask in MASKS:
            raw = []
            with patch.object(panel.phase.L, 'WristOnly', gated(mask, raw)):
                game = panel.play(env, fit, player, _read(pairs.START), deck, 'intervention',
                                  INDEX, pairs.CAP, 48.)
            _write(path(mask), dict(game, mask=mask, raw=raw, protocol=_hash(PLAN), hardware=hardware))
            print(mask, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
