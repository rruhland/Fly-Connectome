"""CL1498. Isolate terminal-rate scaling in CL1493's offline practice."""
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import interactive_credit_practice as old
from .interactive_credit_practice import prior

ROOT = Path('artifacts/cl1498_impact_speed')
PLAN = ROOT/'PROTOCOL.md'
COORDS = ROOT/'expanded.npz'
LOG = ROOT/'practice.json'
INTERFACE = ROOT.parent/'cl242_recall_games/motor.npz'


def endpoints(z, initial, cap, clock, *, terminal):
    """Change only v's normalization. Leave cap available to the original objective."""
    t = clock+6.*z[:, 10:11]
    u = z[:, :5]*cap
    v = z[:, 5:10]*terminal
    q = initial+(t-4.5)*u+4.*v
    return t, q, u, v


def main():
    assert prior.digest(PLAN) == 'cecf95059c671996d1d28e385fd4ec95fdbc5da28e211e1a53ddcb2aaf55d9dc'
    assert prior.digest(old.LOG) == '214dd21dae15c0e242916cb3e89ce6ecc9bf5c1d6b7913fe139d301563404d4a'
    metadata = json.loads(old.LOG.read_text())
    assert all(prior.digest(p) == h for p,h in metadata['pins'].items())
    with np.load(INTERFACE) as data:
        terminal = .8*data['limits'][0, :5]
    assert (terminal > metadata['speed']).all()
    pin = old.pins
    extra = {Path(__file__), PLAN, INTERFACE, old.LOG, old.COORDS}

    def record(files):
        return pin(files | extra)

    # Local to this practice process. CL1493 still checks its original protocol,
    # keys, launch exclusion, speed observations, solver and output dimensions.
    with (patch.multiple(old, COORDS=COORDS, LOG=LOG, pins=record),
          patch.object(old.fit, 'endpoints', partial(endpoints, terminal=terminal))):
        old.run()


if __name__ == '__main__':
    main()
