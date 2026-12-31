"""CL1980. Reissue on complete public streams and check native branch windows."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from . import rally_handover_live as live, rival_combined_native as archive
from .rally_handover_settle import path, ROOT, pins
from .rally_handover_pilot import prior, read, cpu


def branch_window(row, role, point, limits):
    start, m = row['start'], row['m']
    branch = prior.branch(row, role)
    assert not branch['reason']
    t = m['t']
    n = min(len(branch['refs']), len(point['obs'])-t, (m['recovery'] or t+46+m['offset'])-m['offset']-t)
    ref = np.asarray(point['obs'][start][3][:5])
    segment = {}
    for k in range(start, t+n):
        j = k-start
        u = np.asarray(branch['tape'][j])
        if k < t:
            q = branch['history'][j]
        else:
            q = branch['q'][k-t]
            np.testing.assert_allclose(ref, branch['refs'][k-t], rtol=0., atol=1.e-9)
            ref = np.asarray(branch['refs'][k-t])
        if k >= start+4:
            segment[k] = (q, ref.tolist(), u)
        ref = np.clip(ref+limits[0]*u, *limits[1:])
    return segment


def replay(data, role, files):
    """Use archived optical and receipt events. Replace body readings inside the checked intervals only."""
    files.update([Path(__file__), Path(archive.__file__), Path(archive.guard.__file__),
                  Path(archive.guard.packet_revision.__file__), Path(archive.guard.credit_cue.__file__)])
    modules = live.library(files, role)
    rows = {}
    for r in data['rows']:
        m = r['m']
        rows.setdefault((m['i'], m['point']), []).append(r)
    limits = np.asarray(data['limits'])
    counts = Counter()
    from . import intercept_games as study
    with study.context(), archive.guard.supported() as absent:
        original = archive.earlier.player('original', [])
        witness = archive.earlier.player('original', [])
        for i in range(24):
            p0 = archive.path('joint', i)
            files.add(p0)
            d = read(p0)
            game = d['game']
            sign = (-1, 1)[i%2]
            assert archive.earlier.state(original, 'original') == d['before']
            actor = live.Controller(original, modules)
            actor.begin(sign)
            samples = dict(game['samples'])
            records = []
            for point in game['points']:
                counts[point['reason']] += 1
                actor.point()
                windows = {}
                for row in rows.pop((i, point['point_index']), []):
                    chunk = branch_window(row, role, point, limits)
                    assert windows.keys().isdisjoint(chunk)
                    windows.update(chunk)
                    counts['cases'] += 1
                point2 = dict(obs=[], actions=[])
                for k, observation in enumerate(point['obs']):
                    receipt, x, q, ref = observation
                    if k in windows:
                        q1, ref1, expected = windows[k]
                        q = q1+q[5:]
                        ref = ref1+ref[5:]
                    u = actor.step(receipt, x, np.array(q), np.array(ref), samples.pop(original.phase, None))
                    assert len(u) == 5 and max(abs(u)) <= .8
                    if k in windows:
                        np.testing.assert_allclose(u, expected, atol=1.e-9, rtol=0., err_msg=str((i,k)))
                        counts['paired_reads'] += 1
                    counts['reads'] += 1
                    point2['obs'].append([receipt,x,q,ref])
                    point2['actions'].append(u.tolist())
                records.append(point2)
            assert not samples and actor.samples == game['samples']
            assert original.requests == game['requests']
            assert archive.earlier.state(original, 'original') == d['after']
            trial = dict(samples=actor.samples, trials=actor.trials, requests=original.requests, points=records)
            witness_actor = live.Controller(witness, modules)
            witness_actor.begin(sign)
            archive.game.issue(witness_actor, trial)
            assert archive.earlier.state(witness, 'original') == d['after']
            counts['trials'] += len(actor.trials)
            counts['uncued_active'] += sum(bool(r['side']) and 'cue' not in r for r in actor.trials)
        assert not rows
        counts['unsupported_reads'] = len(absent)
    return dict(counts)


def run(role):
    src = path(1979)
    out = ROOT/('interface_%s.json'%role)
    assert not out.exists()
    data = read(src)
    assert pins(data['pins']) == data['pins']
    files = {src, *map(Path, data['pins'])}
    totals = replay(data, role, files)
    print(totals, cpu(), flush=True)
    out.write_text(json.dumps(dict(role=role, counts=totals, pins=pins(files), cpu=cpu()), indent=2)+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(7400)
    run(sys.argv[1])
