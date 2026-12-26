"""CL1551. Continual projection of the observed flight onto an acceptable interval."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import desk_span as baseline
from .desk_span import job

ROOT = Path('artifacts/cl1551_flight_band')
LIMIT = 2.8/.300


def learn(prior, initial, issued, drift, slope):
    """Smallest angular edit in a linear observation model. Angles are in degrees."""
    if not np.isfinite([prior, initial, slope, *issued]).all() or slope<=0 or len(issued)!=5:
        raise ValueError('Invalid response or reference')
    if drift is None:
        return prior
    if not np.isfinite(drift):
        raise ValueError('Invalid observed flight')
    if abs(drift) <= LIMIT:
        return prior
    applied = -sum(issued[1:4])-initial
    excess = drift-float(np.clip(drift, -LIMIT, LIMIT))
    return float(np.clip(applied+excess/slope, -3., 3.))


def memory(parent, slope, sign):
    """Route the extra dynamic estimate separately from the current wrist observation."""
    class Band(parent):
        flight_shift = 0.

        def read(self, x):
            raw = super().read(x)
            return dict(raw, estimate=raw['estimate']+self.flight_shift, flight=dict(
                initial=raw['estimate'], correction=self.flight_shift))

        def update(self, x, cue, lesson, origin):
            visual = dict(cue)
            visual['estimate'] = visual.pop('flight')['initial']
            super().update(x, visual, lesson, origin)
            d = lesson['drift']
            self.flight_shift = learn(self.flight_shift, visual['estimate'], origin,
                                    None if d is None else sign*d, slope)
    return Band


def path(g, clock, player):
    return ROOT/f'{clock}-{player}-{g}.json.gz'


@contextmanager
def condition(g, clock, player, receipts):
    assert player in ('plus', 'minus', 'zero')
    with baseline.config('instant'), job.condition(g, clock, 'instant', receipts) as run:
        policy = run.play.Calibration
        slope = json.loads(run.play.PRIOR.read_bytes())['slope']
        use = policy if player=='zero' else memory(policy, slope, 1 if player=='plus' else -1)
        with patch.multiple(run.play, Calibration=use, path=lambda k:path(k,clock,player)):
            yield run


def generate(g):
    files = [Path(__file__), ROOT/'PROTOCOL.md', job.JS,
             *(Path(x.__file__) for x in (baseline,job,job.base,job.camera,job.host))]
    receipts = {}
    for clock in job.CLOCKS:
        tape = receipts[clock] = []
        p = path(g,clock,'plus')
        assert not p.exists()
        with condition(g,clock,'plus',tape) as run:
            files.extend([run.play.PRIOR,Path(run.play.throw.__file__),Path(run.play.throw.arc.__file__)])
            run.play.generate(g)
        assert len(tape)==len(job.OFFERS)
        files.append(p)
        print(clock, g, job.base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=job.law.source.pins(files),receipts=receipts),f)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
