"""Reconstruct the direct actor's actual/shadow commands from public receipts."""
from pathlib import Path

import numpy as np

from .tt480_transition_actor import ROOT, Player
from .tt4_transfer_trial import _hash, _read, _write


def main():
    from .tt391_residual_direct import rails
    stride, lo, hi = rails()  # Installed joint metadata only; no game or render.
    models = { _hash(p): p for p in ROOT.glob('*.npz')
               if p.name == 'initial.npz' or p.name.startswith('block-')}
    observations = []
    for scope in ('source', 'practice', 'exam'):
        for path in sorted((ROOT/scope).glob('*.json.gz')):
            d = _read(path)
            if d.get('role') == 'direct':continue
            if scope == 'practice':
                model = models[d['student_model_sha256']]
            elif path.name.startswith('initial-') or d.get('role') == 'initial':
                model = ROOT/'initial.npz'
            else:
                model = ROOT/'block-1.npz'
            if not model.exists():continue
            pupil = Player(model)
            worst = 0.
            mismatch = 0
            for r in d['record']['public_demonstration']:
                u = pupil.command(r['x'], np.asarray(r['q']), np.asarray(r['ref']), stride, lo, hi)
                expected = r['student_u']
                worst = max(worst, float(np.max(abs(u-expected))))
                mismatch += not np.array_equal(u, expected)
            observations.append(dict(file=str(path), model_sha256=_hash(model),
                controls=len(d['record']['public_demonstration']), bitwise_mismatch_controls=mismatch,
                maximum_command_error=worst))
    _write(ROOT/'public-replay.json', dict(scope='Public recorded p/v,q,actual ref only; no far state or native contact. Hardware rails are read without stepping/rendering. No imitation target, fit or native observation added.',
        rows=observations, all_exact=all(r['bitwise_mismatch_controls'] == 0 for r in observations),
        actual_new_controls=0, actual_new_renders=0))
    print('public actor replay', len(observations), 'exact', all(r['bitwise_mismatch_controls'] == 0 for r in observations))


if __name__ == '__main__':main()
