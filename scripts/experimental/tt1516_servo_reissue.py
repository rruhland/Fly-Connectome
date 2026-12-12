"""Compare TT1515's Python command against every issued native servo command."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1515_wrist_servo as T
from .tt4_transfer_trial import _hash, _read, _write

P = T.P


def run():
    start = process_time()
    source = T.ROOT/'summary.json'
    p, s = _read(T.PLAN), _read(source)
    assert s['protocol'] == _hash(T.PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    P.S.C.worker([2])
    a = P.S.M.WORLD[0][0]
    m, sim = P.T.motor('prior'), P.cache._env(a).engine.predict
    coef, errors = T.R.Arm().coef, []
    raw = sim.trajectories
    trace = np.empty((1, 120, 17))

    def capture(*args, **kwargs):
        trace.fill(np.nan)
        return raw(*args, traces=trace, **kwargs)

    with P.T.course(a), P.S.C.NEAR.local.partner.enabled([]), patch.object(sim, 'trajectories', capture):
        for row, (r, _, w, cut, latch) in zip(s['rows'], T.C.load(m), strict=True):
            assert r['prefix'] == row['prefix']
            params = p['params'][row['choices'][1]]
            drives, gain = T.program(w['ticks'][0]['x'], m.limits, coef, params)
            cut.restore(a)
            with P.V.referee(latch):
                out = P.E.measure(sim, (gain, *cut.args[1:]), drives)
            assert out['legal'][0] == row['chosen_legal'][2]
            _, q0, prev, ref, stride = cut.args
            np.testing.assert_array_equal(q0[:5], trace[0, 0, 6:11])
            for j, drive in enumerate(drives[0]):
                q = trace[0, j, 6:11]
                if not np.isfinite(q).all():
                    break
                u = T.action(drive, gain, q, prev, ref)
                errors.append(float(np.max(np.abs(u[:5]-out['rates'][0, j]))))
                prev, ref = q, np.clip(ref + stride*u, *m.limits[1:])
    assert max(errors) < 1.e-9
    report = dict(runner=_hash(Path(__file__)), source=_hash(source), cpu=process_time()-start,
                  cuts=len(s['rows']), commands=len(errors), max_error=max(errors))
    _write(T.ROOT/'reissue.json', report)
    print(report)


if __name__ == '__main__':
    run()
