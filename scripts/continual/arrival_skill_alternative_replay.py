"""CL1532. Nonlinear replay of relaxed witnesses through the archived arm only."""
from contextlib import contextmanager
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import arrival_skill_alternative as cycle
from .arrival_skill_alternative import END, DURATION, PREFIX, ROOT


@contextmanager
def recorder(path):
    """Instrument the unaltered CL1277 body and flex before the ball calculation."""
    source = path.read_text()
    i, j = source.index('            double gap0='), source.index('            face=next;')
    source = source[:i]+'''            if(count>=limit) return count;
            auto hit=hits+5*count++;
            hit[0]=base[2]+flex;
            hit[1]=next[2];
            hit[2]=n[2];
''' + source[j:]
    with TemporaryDirectory() as directory:
        so = Path(directory)/'body.so'
        subprocess.run(['c++', '-O3', '-std=c++17', '-ffp-contract=off', '-shared', '-fPIC',
                        '-x', 'c++', '-', '-o', str(so)], check=True, text=True, input=source)
        fn = ctypes.CDLL(str(so)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        fn.argtypes = [vec, vec, ctypes.c_int, ctypes.c_int, ctypes.c_int, vec]
        fn.restype = None

        def read(p, tape):
            if p.shape != (142,) or tape.ndim != 3 or tape.shape[2] != 5:
                raise ValueError('Invalid recording shape')
            n, length, _ = tape.shape
            rows = length*len(END)
            out = np.zeros((n, rows, 5))
            fn(np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(tape, dtype=float),
               n, length, rows, out)
            return out
        yield read


def check(read, p, width, solution):
    pitch = np.array(solution['pitch'])
    period = pitch.shape[1]
    predict = cycle.delivery(p, period, 'filtered')@pitch.ravel()
    n = len(predict)
    index = int(np.flatnonzero(END == solution['phase'])[0])
    time = (np.arange(period)[:, None]+END).ravel()
    mask = abs((time-time[index]+period/2) % period-period/2) <= width+1.e-8
    np.testing.assert_allclose(predict[mask].min(), solution['best'], atol=1.e-6)
    amps = np.array([1.e-4, -1.e-4, 1.])
    repeat = 100
    tape = np.tile(p[110:115], (len(amps), repeat*period, 1))
    tape[:, :, 1:4] += amps[:, None, None]*np.tile(pitch.T, (repeat, 1))
    assert np.max(abs(tape)) <= 34+1.e-7 and np.max(abs(tape-p[110:115])) <= 34+1.e-7
    assert np.max(abs(np.diff(tape, axis=1))) <= 8+1.e-7
    assert np.max(abs(np.diff(tape, axis=1, n=2))) <= 4+1.e-7
    quiet = p.copy()
    quiet[106] = 0
    dt = np.tile(DURATION, period)
    values = read(quiet, tape)[:, -n-1:]
    diff = np.diff(values[:, :, 0], axis=1)/dt
    error = float(abs((diff[0]-diff[1])/(amps[0]-amps[1])-predict).max())
    assert error < 1.e-6
    real = np.diff(values[2, :, 1])/dt
    wave = np.diff(read(p, tape[2:])[0, -n-1:, 1])/dt
    return dict(linear=solution['best'], error=error, nonlinear=float(real[mask].min()),
                wave=float(wave[mask].min()), normal=float(values[2, 1:, 2][mask].min()))


def main():
    from . import release_learning, paired_lift_prefix
    source = Path(__file__).with_name('fast_impact.cpp')
    main, extra = ROOT/'results.json', ROOT/'alternating.json'
    files = [Path(__file__), Path(cycle.__file__), PREFIX, main, extra, source, ROOT/'FOLLOWUP.md']
    proposals = [r for r in json.loads(main.read_text())['rows'] if r['model'] == 'filtered']
    for record in json.loads(extra.read_text())['rows']:
        proposals.extend(dict(seed=record['seed'], **r) for r in record['long'])
    roster = {r['seed']: np.array(r['params']) for r in json.loads(PREFIX.read_text())['rows']}
    rows = []
    with recorder(source) as read:
        for r in proposals:
            row = dict(seed=r['seed'], period=r['period'], weak=r['weak'])
            for k, width in [('point', 0.), ('window', .5)]:
                row[k] = check(read, roster[r['seed']], width, r[k])
            rows.append(row)
    print('error', max(r[k]['error'] for r in rows for k in ('point', 'window')))
    for seed in sorted({r['seed'] for r in rows}):
        for k in ('point', 'window'):
            print(seed, k, [(v, max((round(r[k][v]/r['weak'], 3), r['period'])
                                    for r in rows if r['seed'] == seed)) for v in ('linear', 'nonlinear', 'wave')])
    with (ROOT/'replay.json').open('x') as f:
        json.dump(dict(rows=rows, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
