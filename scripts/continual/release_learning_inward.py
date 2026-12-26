"""CL1508. Reuse CL1343 inward launches under CL1502 optics and arm response."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from . import release_learning as base

ROOT = Path('artifacts/cl1508_release_learning')
OFFERS = (0, 1, 2, 8)


def level(g, j):
    return None if j == 8 else .62


def launch(seed):
    from . import hand_release
    g, j = divmod(seed - base.FIRST, 9)
    assert g in range(4) and j in OFFERS
    drift, omega = hand_release.launch(hand_release.FIRST + 9*g + j)
    assert -.106 <= drift <= -.036 and -36 <= omega[0] <= -23
    return drift, omega


@contextmanager
def inward():
    def style(g, j):
        return 'held' if j == 8 else 'inward'
    with patch.multiple(base, ROOT=ROOT, OFFERS=OFFERS, style=style, level=level, launch=launch):
        yield


def generate():
    from . import hand_release
    paths = [Path(__file__), Path(base.__file__), Path(hand_release.__file__), ROOT / 'PROTOCOL.md']
    with inward():
        for g in range(4):
            if base.cpu() >= 180:
                break
            for mode in base.MODES:
                target = base.path(g, mode)
                assert not target.exists()
                with base.condition(g, mode) as run:
                    run.play.generate(g)
                paths.append(target)
                print(g, mode, base.cpu(), flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())): base.digest(p) for p in paths}
    with (ROOT / 'cost.json').open('x') as f:
        json.dump(dict(cpu=base.cpu(), pins=pins), f)
        f.write('\n')


if __name__ == '__main__':
    generate()
