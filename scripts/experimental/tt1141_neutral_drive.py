"""No learner. Reissue neutral references with fresh physics and CAD."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1140_drive_air as D
from .tt4_transfer_trial import _write, _hash, _read

J, B = D.J, D.B
ROOT = Path('artifacts/tt1141_neutral_drive')
SMOKE = 1140999999


def neutral(w):
    w.reset(SMOKE)
    start = w.arena.data.ctrl.copy()
    for i in range(120):
        done = w.step(np.zeros(6))
        np.testing.assert_array_equal(w.arena.data.ctrl, start)
        if done:
            break
    tape = w.record()
    assert not any(tape['motor']['max_reference_error_rad'])
    assert not tape['observed']
    return tape


def run():
    assert all(SMOKE not in group for group in D.SEEDS.values())
    rows = {}
    with J.G.longer_neck(), patch.object(B.board, 'drawing', J.H.B.drawing), B.board.builder(B.SPEC):
        guard = J.audit.drops.audit_cad()
        for profile, view in [('geared', 'hybrid'), ('draft', 'wrist')]:
            w = D.make_world(profile, view=view)
            try:
                tape = neutral(w)
                assert neutral(w) == tape
            finally:
                w.close()
            proof = D.check_drop(tape, guard)
            assert proof['verified']
            rows[profile] = dict(tape=tape, proof=proof)
    assert rows['geared']['tape']['events'][0] == rows['draft']['tape']['events'][0]
    assert rows['geared']['tape']['events'][1] != rows['draft']['tape']['events'][1]
    ROOT.mkdir(exist_ok=True)
    tape_file = ROOT/'neutral.json.gz'
    _write(tape_file, rows)
    files = [Path(m.__file__) for m in (D, J.G, J.H.B, B, D.W, D.V, J.audit.drops, J.contact)]
    files += [Path(__file__), J.G.ROOT/'summary.json', J.H.pilot.ROOT/'summary.json']
    _write(ROOT/'summary.json', dict(
        pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        profiles={name: asdict(p) for name, p in D.PROFILES.items()},
        reserved=dict(D.SEEDS), neutral_seed=SMOKE, tape=_hash(tape_file),
        checks={name: row['proof'] for name, row in _read(tape_file).items()}))
    print(_read(ROOT/'summary.json')['checks'])


if __name__ == '__main__':
    run()
