"""CL1549. Passive impact laws on fixed development trajectories, evaluator only."""
from contextlib import contextmanager
import ctypes as ct
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import contact_budget as prior
from .paired_lift_prefix import PREFIX, pins

ROOT = Path('artifacts/cl1549_impact_law')
TAPES = ('archive', *prior.SEARCH)
LAWS = ('constant', 'speed', 'disk', 'both')
RADIUS = .076
RATIO = .0027 / .100


def equation(b, e):
    """Integrated compression and recovery balance for b = damping * closing speed."""
    return math.log1p(-b*e)+b*e-(math.log1p(b)-b)


def calibration(law, apparent, closing, radius):
    """Material coefficient if constant, damping coefficient otherwise, and m/M."""
    if law not in LAWS or closing <= 0 or not 0 <= radius <= RADIUS or not 0 < apparent < 1:
        raise ValueError('Opening outside domain')
    ratio = RATIO if law in ('disk', 'both') else 0.
    q = ratio*(1+4*(radius/RADIUS)**2)
    e = apparent+(1+apparent)*q
    if e >= 1:
        raise ValueError('Unattainable by passive contact')
    if law in ('constant', 'disk'):
        return e, 0., ratio
    lo, hi = 0., 1./e
    for _ in range(48):
        b = (lo+hi)*.5
        if equation(b, e) > 0:
            lo = b
        else:
            hi = b
    return e, b/closing, ratio


def source(fork):
    """Extend the CL1294 record with input speed and apparent restitution."""
    src = fork.source()
    law = """
        double material=s.elastic, b=-approach*s.damping;
        if (b>0) {
            double target=std::log1p(b)-b, lo=0, hi=std::min(1.,1./b);
            for (int it=0;it<48;it++) {
                double x=(lo+hi)*.5;
                if (std::log1p(-b*x)+b*x>target) lo=x;
                else hi=x;
            }
            material=(lo+hi)*.5;
        }
        double q=s.ratio*(1+4*r*r/(.076*.076));
        double apparent=(material-q)/(1+q);
        v=v-n*((1+apparent)*approach);
    """
    edits = (
        ('double mu;', 'double mu,damping,ratio;'),
        ('+1+10+4)*sizeof(double)', '+1+10+6)*sizeof(double)'),
        ('v=v-n*((1+s.elastic)*approach);', law),
        ('s.mu*(-(1+s.elastic)*approach)', 's.mu*(-(1+apparent)*approach)'),
        ('hit[4]=p[2];', 'hit[4]=p[2]; hit[5]=-approach; hit[6]=apparent;'),
        ('hits+5*(count-1)', 'hits+7*(count-1)'),
        ('hits[5*(count-1)+3]', 'hits[7*(count-1)+3]'),
        ('hits+5*count++', 'hits+7*count++'),
        ('out+i*5*limit', 'out+i*7*limit'),
    )
    for old, new in edits:
        if src.count(old) != 1:
            raise ValueError(f'Unexpected simulation source near {old}')
        src = src.replace(old, new)
    return src


@contextmanager
def runtime(fork):
    with TemporaryDirectory() as folder:
        library = Path(folder)/'response.so'
        subprocess.run(['c++', '-O3', '-std=c++17', '-ffp-contract=off', '-shared', '-fPIC',
                        '-x', 'c++', '-', '-o', str(library)], input=source(fork), text=True, check=True)
        run = ct.CDLL(str(library)).impact
        vector = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        run.argtypes = [vector, vector, ct.c_int, ct.c_int, ct.c_int, vector]
        run.restype = None

        def replay(p, commands, settings):
            material, damping, ratio = settings
            config = np.r_[np.asarray(p, dtype=float), damping, ratio]
            u = np.ascontiguousarray(commands, dtype=float)
            if (config.shape != (144,) or u.ndim != 3 or u.shape[-1] != 5 or
                    not np.isfinite(config).all() or not np.isfinite(u).all() or
                    np.any(np.diff(config[58:106:4]) <= 0) or config[141] < 0 or
                    not 0 < material < 1 or min(damping, ratio) < 0):
                raise ValueError('Invalid branch')
            config[109] = material
            out = np.zeros((len(u), 16, 7))
            run(config, u, len(u), u.shape[1], 16, out)
            return out
        yield replay


def evaluate(replay, rec, baseline):
    p = list(prior.archive.conditions(rec, np.array(rec['original'])))
    u = np.array(baseline['commands'])
    assert rec['seed'] == baseline['seed'] and len(u) == len(TAPES) and p[0][109] == .62
    first = replay(p[0], u[:1], (.62, 0., 0.))[0, 0]
    laws = {}
    deadline = baseline['deadline']
    for law in LAWS:
        settings = calibration(law, .62, first[5], first[2])
        h = np.stack([replay(row, u, settings) for row in p])
        n = prior.counts(h[:, :, :, :5], deadline)
        if law == 'constant':
            np.testing.assert_array_equal(n, baseline['ordinary']['runs'])
            np.testing.assert_allclose(h[:, :, :5, :5], baseline['ordinary']['hits'], atol=1e-10, rtol=0)
            reference = h
        else:
            assert np.all((h[..., 6] >= 0) & (h[..., 6] < 1))
            np.testing.assert_allclose(h[0, 0, 0], reference[0, 0, 0], atol=1e-10, rtol=0)
            cols = [0, 2, 3, 4, 5]
            np.testing.assert_allclose(h[0, 0, 1, cols], reference[0, 0, 1, cols], atol=1e-10, rtol=0)
        active = (h[..., 3] > 0) & (h[..., 3] < deadline)
        laws[law] = dict(settings=settings, runs=n.tolist(), ordinary=active.sum(axis=-1).tolist(),
                         nominal=[tape[mask].tolist() for tape, mask in zip(h[0], active[0])])
    return dict(seed=rec['seed'], group=rec['group'], offer=rec['offer'], laws=laws)


def compare(a, b):
    """Differences between rankings of the same movements within each release."""
    pairs = list(combinations(range(a.shape[1]), 2))
    i, j = np.array(pairs).T
    dx, dy = a[:, i]-a[:, j], b[:, i]-b[:, j]
    flip = dx*dy < 0
    winner = (a == a.max(axis=1, keepdims=True)) & (b == b.max(axis=1, keepdims=True))
    return dict(flips=int(flip.sum()), offers=np.flatnonzero(flip.any(axis=1)).tolist(),
                lost_ties=int(((dx == 0) & (dy != 0)).sum()),
                new_ties=int(((dx != 0) & (dy == 0)).sum()),
                disjoint_best=np.flatnonzero(~winner.any(axis=1)).tolist())


def grade(rows):
    # Axis order is release, law, stress, tape. Stress 0 is the archived condition.
    runs = np.array([[r['laws'][l]['runs'] for l in LAWS] for r in rows])
    robust = runs.min(axis=2)
    active = np.array([[r['laws'][l]['ordinary'][0] for l in LAWS] for r in rows])
    stats = {}
    for k, law in enumerate(LAWS):
        table = {}
        for i, tape in enumerate(TAPES):
            values = robust[:, k, i]
            delta = values-robust[:, 0, i]
            table[tape] = dict(each=values.tolist(), first=values[::3].tolist(), total=int(values.sum()),
                reached=[int((values >= j).sum()) for j in (1, 2, 3, 4, 8)],
                gain=int(delta.clip(min=0).sum()), lost=int((-delta).clip(min=0).sum()),
                nominal=int(runs[:, k, 0, i].sum()), ordinary=int(active[:, k, i].sum()))
        stats[law] = dict(tapes=table, rank=compare(robust[:, 0], robust[:, k]))
    # Privileged hindsight given the release. A single tape must withstand all laws.
    best = robust.max(axis=-1)
    regret = best[:, :, None]-robust
    chosen = regret.max(axis=1).argmin(axis=1)
    return dict(laws=stats, oracle=best.tolist(),
                worst_case=robust.min(axis=1).max(axis=1).tolist(),
                minimax_regret=regret.max(axis=1).min(axis=1).tolist(),
                compromise=[TAPES[i] for i in chosen])


def main():
    from . import sliding_impact as fork
    path = prior.ROOT/'results.json'
    data = json.loads(path.read_bytes())
    assert pins([Path(p) for p in data['pins']]) == data['pins']
    raw = json.loads(PREFIX.read_bytes())['panels']['CL1508']['rows']
    inputs = [Path(__file__), ROOT/'PROTOCOL.md', path, PREFIX, Path(prior.__file__),
              Path(prior.archive.__file__), Path(fork.__file__), fork.sim.CPP, fork.CONTACT]
    with runtime(fork) as replay:
        rows = [evaluate(replay, r, b) for r, b in zip(raw, data['rows'], strict=True)]
    assert len(rows) == 12
    results = dict(rows=rows, summary=grade(rows), pins=pins(inputs), cpu=prior.archive.cpu_time())
    with (ROOT/'results.json').open('x') as stream:
        json.dump(results, stream, allow_nan=False)
        stream.write('\n')
    for law, entry in results['summary']['laws'].items():
        print(law, entry['rank'])
        for tape, scores in entry['tapes'].items():
            print(tape, *scores.values())
    print(results['summary']['minimax_regret'], results['cpu'])


if __name__ == '__main__':
    main()
