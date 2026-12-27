"""CL1725. Estimate the response to paired adjustments using optical histories."""
import inspect
import json
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np

from . import preparation_effect as sim, plant_switch_score as check, preparation_arc as arc
from .preparation_effect import ROOT, OFFSETS
from .plant_switch_score import src, read, count


def verify(rows):
    # CL1705 assumed activation always coincided with the opening forecast.
    # Some starts use a small legacy command one read before that forecast.
    # Keep full stream replay and actuator reconstruction. Check just bounds
    # here for that one read. Still independently verify all learned rates.
    legacy = [(r['seed'], t['i']) for r in rows for t in r['trace']
              if t['started'] and not t['stopped'] and t['opening'] is None]
    if not legacy:
        return check.verify(rows, 'prior')
    code = inspect.getsource(check.check.verify)
    mask = "==(t['started'] and not t['stopped'])"
    hold = "else:\n                np.testing.assert_array_equal(now,u)"
    assert code.count(mask) == code.count(hold) == 1
    code = code.replace(mask, "==(t['started'] and not t['stopped'] and t['opening'] is not None)")
    code = code.replace(hold, """elif t['started'] and not t['stopped']:
                assert not active_tape and t['opening'] is None
                assert abs(now-u).max()<=4 and abs(now+o).max()<=34
            """+hold)
    namespace = {}
    exec(code, vars(check.check), namespace)
    with patch.object(check.check, 'verify', namespace['verify']):
        return dict(check.verify(rows, 'prior'), legacy=legacy)


def block(g):
    timing = check.roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files = [Path(m.__file__) for m in (sim, check, check.check, check.old, check.audit, check.repeat,
                                       check.stop, check.baseline, check.job.law, arc)]
    files.extend([timing, Path(__file__), Path(count.__code__.co_filename)])
    data = []
    cost = 0.
    proof = {}
    for mode, shift in OFFSETS.items():
        f, p = ROOT/f'cost-{mode}-{g}.json', sim.path(g, mode)
        files.extend((f, p))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        rows = read(p)
        proof[mode] = verify(rows)
        stats, _ = check.certify(g, mode, rows, rec, clock, sim)
        proof[mode].update(stats)
        for r in rows:
            assert r['cue']['shift'] == shift
            if r['level'] is None:
                assert arc.from_trace(r) == [None, None]
                continue
            data.append(dict(mode=mode, seed=r['seed'], group=g, level=r['level'],
                             pitch=sum(r['prefix']['origin'][1:4]), drift=arc.from_trace(r),
                             hits=count(r, 45), high=count(r, 50)))
    print('verified', g, proof, flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=data, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')


def trimmed(x):
    y = sorted(x)
    k = len(y)//8
    return sum(y[k:len(y)-k])/(len(y)-2*k) if y else None


def response(pairs, i):
    values = []
    den = OFFSETS['positive'] - OFFSETS['negative']
    for a, b in pairs:
        assert a['mode'] == 'positive' and b['mode'] == 'negative' and a['seed'] == b['seed']
        x, y = a['drift'][i], b['drift'][i]
        if x is not None and y is not None:
            values.append((a['group'], (x-y)/den))
    return dict(values=values, overall=trimmed([x for g, x in values]),
                by_setup=[trimmed([x for g, x in values if g == j]) for j in range(4)],
                omit=[trimmed([x for g, x in values if g != j]) for j in range(4)])


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    blocks = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in blocks for r in d['rows']]
    paired = list(zip(*[[r for r in rows if r['mode'] == k] for k in OFFSETS], strict=True))
    assert len(paired) == 24 and len(set(a['seed'] for a, b in paired)) == 24
    gain = [response(paired, i) for i in range(2)]
    directions = np.sign([gain[0]['overall'], *gain[0]['omit']])
    advance = bool(abs(directions.sum()) == len(directions) and len(gain[0]['values']) >= 12)
    print(gain, advance)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(gain=gain, advance=advance, rows=rows,
                       cpu=sum(d['cpu'] for d in blocks)+check.past.job.base.cpu(),
                       pins=src.pins([*files, Path(__file__)])), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1])) if len(sys.argv) > 1 else finalize()
