"""CL710. Compare table returns after the same physical drop and motor history."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import native_labels as drop

ROOT = Path('artifacts/cl710_return_labels')
STATE = ROOT/'state.json.gz'
N = 8
ROLES = ('baseline', 'full', 'rotated', 'confidence')


def memories(prior, joint, rotated):
    c, g, b = prior
    assert joint.n == rotated.n > 0
    np.testing.assert_array_equal(joint.gram, rotated.gram)
    # X @ (X.T @ c) = (X @ X.T) @ c at every horizon.
    confidence = b + ((joint.gram-g) @ c[..., None])[..., 0]
    np.testing.assert_allclose(np.linalg.solve(joint.gram, confidence[..., None])[..., 0],
                               c, atol=1.e-10, rtol=1.e-10)
    return dict(baseline=(g, b), full=(joint.gram, joint.rhs),
                rotated=(rotated.gram, rotated.rhs), confidence=(joint.gram, confidence))


def acquire():
    from . import second_encounter as trial, shared_moments as body
    from .second_encounter import audit, proof, worker, digest, old
    roster = body.active.panel.ALLOCATION
    files = {ROOT/'PROTOCOL.md', Path(__file__), Path(drop.__file__), Path(trial.__file__),
             Path(proof.__file__), Path(proof.proof.__file__), Path(audit.clock.__file__),
             Path(audit.margin.__file__), roster}
    bank = drop.donor('cl694', files)
    games = worker._read(old.repeat.CONTROL)['games'][:8]
    ids = sorted({p['card']['id'] for g in games for p in g['points']})
    assert set(ids).isdisjoint(map(int, worker._read(roster)['deck']['fingerprints']))
    shadow = body.Joint(bank, 'rotated')

    def build(*args):
        step = drop.build(*args)
        joint = step.__self__.player.model
        observe, record = joint.observe, joint.record

        def pair(q, ref, learn):
            observe(q, ref, learn)
            shadow.observe(q, ref, learn)

        def label(u):
            record(u)
            shadow.record(u)

        joint.observe, joint.record = pair, label
        return step

    with (patch.object(audit, 'ROOT', drop.ROOT/'cl694'), patch.object(audit.job, 'build', build),
          patch.object(audit.check, 'inspect', proof.inspect)):
        joint, stats, _ = audit.replay(0, 'reset', bank, files)
    assert stats['flights'] == 7
    arms = memories(bank.prior, joint, shadow)
    return dict(roles={k: [x.tolist() for x in pair] for k, pair in arms.items()},
                labels=joint.n, ids=ids,
                pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files})


def run(slot):
    from . import follow_games as live, available_cue as guard
    from .second_encounter import worker, digest
    if slot == -1:
        begin = process_time()
        state = acquire()
        worker._write(STATE, dict(state, cpu=process_time()-begin))
        print('labels', state['labels'], flush=True)
        return
    if slot not in range(8):
        raise ValueError(slot)

    class Rally(live.Rally):
        def __init__(self, role, train, files):
            super().__init__('carry', train, files)
            files.update((STATE, Path(__file__), Path(guard.__file__), Path(guard.cue.__file__),
                          Path(guard.cam.__file__)))
            state = worker._read(STATE)
            assert all(digest(p) == v for p, v in state['pins'].items())
            g, b = map(np.asarray, state['roles'][role])
            self.player.model.prior = live.solve(g, b), g, b

    with (patch.object(guard.cue, 'eligible', guard.available),
          patch.multiple(live, ROOT=ROOT, ROLES=ROLES, Rally=Rally, N=N), live.context()):
        (live.game.run if slot < 4 else live.replay.run)(slot % 4)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
