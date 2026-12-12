"""Does TT1330's poor transfer coincide with sensitivity to motor noise or sight changes?"""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1330_left_motion as motion
from .tt4_transfer_trial import _hash, _read, _write

L = motion.left
ROOT = Path('artifacts/tt1332_left_stability')
PLAN = ROOT/'protocol.json'
SEED = 13321212


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    motion.check()
    files = [Path(__file__), Path(motion.__file__), motion.PLAN, motion.MODEL, motion.ROOT/'summary.json']
    _write(PLAN, dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        method='After TT1330 transfer failed, keep the fitted stroke and inspect all 25 '
        'probed arrivals including the four guarded wins under forced movement. '
        'Apply eight signed TT951 motor perturbations at .02 scale, and separately '
        'vary the optical crossing estimate by plus and minus one quarter control, '
        'one centimetre horizontally and one centimetre vertically. Keep the same '
        'physical flight and original activation. Require all unaltered scores to '
        'match. Count survival of training wins and any transfer wins under the '
        'perturbations. This is a sensitivity diagnostic with no new selection.'))


def probes(params, sight):
    rng = np.random.default_rng(SEED)
    base = motion.readout(params, sight)
    t = np.arange(motion.STEPS)
    basis = np.cos(np.outer((t+.5)*np.pi/20, np.arange(3)))
    noise = basis @ rng.normal(size=(4, 3, 5)) * .02
    perturb = np.diag([.25, .01, .01, 0., 0., 0.])[:3]
    shifted = [motion.readout(params, sight+delta) for delta in np.vstack([perturb, -perturb])]
    return np.concatenate([base[None], base + noise, base - noise, shifted])


def run():
    assert all(_hash(Path(p)) == h for p,h in _read(PLAN)['pins'].items())
    motion.check()
    params = _read(motion.MODEL)['params']
    L.S.C.worker([3])
    a = L.S.M.WORLD[0][0]
    sim = L.cache._env(a).engine.predict
    m = L.T.motor('prior')
    data = list(L.load(m))
    groups = dict(train=data[:motion.TRAIN], held=data[motion.TRAIN:], transfer=list(motion.old.load(m)))
    report = _read(motion.ROOT/'summary.json')['records']
    rows = []
    with L.T.course(a), L.S.C.NEAR.local.partner.enabled([]):
        for group, entries in groups.items():
            for (r,c), v in zip(entries, report[group], strict=True):
                if not v['probed']:
                    continue
                c.restore(a)
                commands = probes(params, motion.cue(r['x']))
                legal = motion.practice(sim, c, r['latch'], commands)[0]
                assert legal[0] == v['legal'][-1]
                rows.append(dict(launch=r['launch'], leg=r['k'], panel=r['panel'], active=v['active'],
                                 split=group, legal=legal.tolist(), motor=int(legal[1:9].sum()),
                                 optical=int(legal[9:].sum())))
    stats = {}
    for group in ('train', 'held', 'transfer', 'guarded'):
        here = [r for r in rows if (not r['active'] if group == 'guarded'
                                   else r['active'] and r['split'] == group)]
        stats[group] = dict(n=len(here), nominal=sum(r['legal'][0] for r in here),
            motor=sum(r['motor'] for r in here), optical=sum(r['optical'] for r in here),
            robust=sum(r['legal'][0] and r['motor'] >= 6 for r in here))
    print(stats, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), rows=rows, stats=stats, cpu=process_time()))


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
