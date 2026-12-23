"""CL709. Preflight only the public simulated board and registered camera fixtures."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

ROOT = Path('artifacts/cl709_native_labels')
SCREEN = ROOT/'screen.json'
PROFILE = ROOT/'stock.json'


@contextmanager
def stock():
    """Use the native stock path. Never open a machine-specific profile."""
    from . import first_drop_sim as sim
    if json.loads(PROFILE.read_text()) != {'simulation': 'stock'}:
        raise ValueError('Expected the simulator stock board')
    install = sim.install

    def setup(world, profile):
        if profile != PROFILE:
            raise ValueError('Unknown lens')
        install(world, None)

    with patch.dict(os.environ, WRIST_PROFILE=str(PROFILE)), patch.object(sim, 'install', setup):
        yield


def screen():
    from . import encounter_repeat as panel, wrist_pitch as fit, background_memory as bg
    from scripts.experimental import tt20_fixture
    old = panel.trial.old
    files = {Path(__file__), ROOT/'PROTOCOL.md', PROFILE, bg.SCREEN, old.left.panel.SCREEN,
             Path(tt20_fixture.__file__), Path(fit.__file__), Path(fit.detect.fast_white.__file__).with_suffix('.cpp')}
    rows = []
    start = process_time()
    memory = json.loads(bg.SCREEN.read_text())['memory']
    for i in range(4):
        rigs = old.right.source.RIGS if i % 2 else old.left.panel.RIGS
        raw = fit.detect.sight
        images = []

        def detect(image):
            ball = raw(image)
            original = bg.observe(ball)
            if i % 2 and len(images) % 2 == 0:
                ball = bg.reject(memory, ball)
            images.append((original, bg.observe(ball)))
            return ball

        delta = json.loads((bg.SCREEN if i % 2 else old.left.panel.SCREEN).read_text())['delta']
        with (patch.multiple(fit.prior, RIGS=rigs, condition=lambda _: panel.condition(i)),
              patch.object(fit.detect, 'sight', detect)):
            check = fit.inspect(0, delta, None, ((0., 0.), *fit.OFFSETS))
        assert len(images) == 32
        rows.append(dict(slot=i, pitch=delta, **check, initial_four=images[:4]))
        print(i, check, flush=True)
    passed = all(not r['blank'] and None not in r['held'][1:4] for r in rows)
    old.worker._write(SCREEN, dict(rows=rows, passed=passed, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): old.digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    screen()
