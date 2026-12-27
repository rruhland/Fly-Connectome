"""CL1905. Resolve timing for the pan axis and for all 21 heights."""
from pathlib import Path
import sys

import numpy as np

from .interior_contact_exchange import clock, native, ROOT, read, cpu, pins, digest, study
from .interior_contact_deadline import fit, grid, wait, DENSE

PLAN = ROOT/'PAN.md'
LOCK = 'ebc7f8295df632d1c76126f421d3e8909717d6b7bb82ed9f4f4fec1ff849a738'
OUT = ROOT/'pan.json.gz'


def test(case, row, v, limits, deliver):
    i, j, start, at, early, s, _, _ = case
    old = np.asarray(row['baseline']['tape'])
    goal = np.asarray(row['groups']['early_front'][0]['tape'])
    initial = early['ref'][:5]

    def check(tape, heights):
        t = deliver(early, s, tape, at-start, heights)
        return dict(reason=t['reason'], grades=t['grades'])

    dense = []
    for k in reversed(range(len(v['trials']))):
        if not fit.stable(v['trials'][k]):
            continue
        tape = wait(old, goal, initial, limits, np.full(5, k))
        trial = check(tape, DENSE)
        dense.append(dict(read=start+k, **trial))
        if fit.stable(trial):
            rounded = check(grid.quantize(initial, limits, tape), DENSE)
            break
    assert dense[0]['grades'] == v['latest_dense']['grades'] and fit.stable(dense[-1])
    pan = []
    for d in range(v['times']['inward']-start+1):
        x = wait(old, goal, initial, limits, np.array([d, 0, 0, 0, 0]))
        pan.append(check(x, native.HEIGHTS))
    assert pan[-1] == v['held'][0]
    latest = max(start+k for k, t in enumerate(pan) if fit.stable(t))
    return dict(i=i, j=j, dense=dense, rounded=rounded, pan=pan, latest=latest)


def main():
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), native.OUT, clock.OUT}
    primary = read(native.OUT)
    deadline = read(clock.OUT)
    assert all(digest(k) == h for k, h in deadline['pins'].items())
    cases = native.inputs(files)
    rows = []
    with native.court(files) as (limits, deliver, _, checks):
        for v in deadline['rows']:
            if 'latest' not in v:
                continue
            k = next(k for k, r in enumerate(primary['rows']) if (r['i'], r['j']) == (v['i'], v['j']))
            e = test(cases[k], primary['rows'][k], v, limits, deliver)
            rows.append(e)
            print(e['i'], e['dense'][-1]['read'], sum(g['win'] for g in e['rounded']['grades']),
                  e['latest'], cpu(), flush=True)
            if cpu() > 55.:
                break
    study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu(), checks=len(checks)))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
