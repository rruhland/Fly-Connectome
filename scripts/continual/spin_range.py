"""CL1499. Fixed physical tapes under wider spin and one control interval of delay."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import spin_range_freeze as frozen, motion_alternative as motion
from . import handle_reach_score as support
from .spin_range_freeze import pilot, fork, cue, ROOT, MENU, ROLES, PANELS

MODES = ('recorded', 'delayed')
SETS = ('nominal', 'pilot', 'fast', 'gentle', 'zero_x', 'zero', 'broad')
HISTORY = ROOT / 'trials.json.gz'


def conditions(original):
    """Route 0 means original sign, 1 reversed. Zero x must pass both routes."""
    for route, sign in enumerate((1, -1)):
        for offset in range(-5, 6):
            spin = list(original)
            spin[0] = sign * original[0] + offset
            groups = ['fast', 'broad']
            if abs(offset) <= 1:
                groups.append('pilot')
            if offset == 0:
                groups.append('nominal')
            yield spin, [route], groups
        for speed in (1., 5.):
            yield [float(np.sign(original[0]) * sign * speed), *original[1:]], [route], ['gentle', 'broad']
    yield [0., *original[1:]], [0, 1], ['zero_x', 'broad']
    yield [0., 0., 0.], [0, 1], ['zero', 'broad']


def delay(tape, split, stop):
    out = tape.copy()
    if split is not None:
        out[split:stop, 1:4] = tape[split-1:stop-1, 1:4]
        out[stop:, 1:4] = out[stop-1, 1:4]
    return out


def tapes(row, frozen_row):
    baseline = np.array(row['commands'][0], int)
    cut, stop = frozen_row['split'], row['length']
    family = pilot.family(row, cut) if frozen_row['roles'] else None
    options, assignments = [], {}
    for mode in MODES:
        assignments[mode] = {}
        for role in ROLES:
            pair = frozen_row['roles'].get(role)
            ids = []
            for side in range(2):
                tape = baseline if pair is None else family[tuple(pair[side])]
                if mode == 'delayed':
                    tape = delay(tape, cut, stop)
                ids.append(len(options))
                options.append(tape)
            assignments[mode][role] = ids
    unique, idx = np.unique(np.stack(options), axis=0, return_inverse=True)
    for by_role in assignments.values():
        for role, old in by_role.items():
            by_role[role] = idx[old].tolist()
    assert np.all(unique[:, :, ::4] == baseline[:, ::4])
    assert np.all(unique[:, :row['lock']] == baseline[:row['lock']])
    assert np.all(unique[:, stop:] == unique[:, stop-1:stop])
    assert np.abs(np.diff(unique, axis=1)).max() <= 8
    return unique, assignments


def screen(row, raw, answer, entry, test, where):
    assert row['seed'] == entry['seed'] == raw['seed'] == answer['seed']
    p = np.array(row['params'])
    u, use = tapes(row, entry)
    base = use['recorded']['original'][0]
    trace = raw['trace'][row['cut']:]
    np.testing.assert_array_equal(u[base] * motion.STEP, [t['issued'] for t in trace])
    actual = np.array([t['measured'] for t in trace])
    err = float(abs(motion.measured(p, u[base])[:-1] - actual).max())
    assert err < 1.e-8
    costs = [motion.monitor(p, tape, row['lock'], row['length']) for tape in u]
    trials = []
    for spin, routes, groups in conditions(p[-4:-1]):
        q = p.copy()
        q[-4:-1] = spin
        hits = test(q, u)
        crossings = where(q, u, limit=3)[:, 1]
        assert (crossings[:, 3] > 0).all()
        contacted = hits[:, 1, 3] > 0
        np.testing.assert_allclose(hits[contacted, 1, 2], crossings[contacted, 2], rtol=0, atol=1.e-8)
        if 'nominal' in groups and routes == [0]:
            np.testing.assert_allclose(hits[base, hits[base, :, 3] > 0], row['checks'][0],
                                       rtol=0, atol=1.e-7)
        trials.append(dict(spin=spin, routes=routes, sets=groups,
                           clearance=(1000 * (.076 - crossings[:, 2])).tolist(),
                           lift=hits[:, 1, 0].tolist(), rise=hits[:, 1, 1].tolist(),
                           runs=motion.history.runs(hits).tolist()))
    record = dict(seed=row['seed'], offer=entry['offer'], available=entry['split'] is not None,
                  roles=list(entry['roles']), error=err, motion=costs, assignments=use, trials=trials)
    if record['available']:
        scores = answer['cases']['second']['robust']
        for role in ROLES:
            witness = scores['baseline' if role == 'original' else role]
            if role == 'original' or witness >= 0:
                summary = assess(record, 'recorded', role, 'pilot')
                assert (summary['runs'] > 0) == (witness >= 0)
                if witness >= 0:
                    assert abs(summary['clearance'] - witness) < 1.e-7
    return record


def assess(record, mode, role, subset):
    ids = record['assignments'][mode][role]
    selected = [(draw, ids[k]) for draw in record['trials'] if subset in draw['sets']
                for k in draw['routes']]
    return {key: min(t[key][idx] for t, idx in selected) for key in ('runs', 'clearance')}


def movement(record, mode, role):
    """Worse of the two sign-specific motions, for each measured cost."""
    costs = [record['motion'][j] for j in record['assignments'][mode][role]]
    out = {'hold_deg': max(c['hold_deg'] for c in costs)}
    for signal in ('issued', 'measured'):
        for key in ('speed', 'reversals', 'jerk_per_speed', 'path_deg'):
            out[signal + '_' + key] = max(c[signal][key] for c in costs)
    return out


def grade(records, mode, role):
    result = {}
    for subset in SETS:
        outcomes = []
        for choice in (role, 'original'):
            groups = [assess(row, mode, choice, subset) for row in records]
            hits = np.array([g['runs'] for g in groups])
            clearance = np.array([g['clearance'] for g in groups])
            outcomes.append((hits, clearance))
        (a, ca), (b, cb) = outcomes
        win, old = (a > 0) & (ca >= 5), (b > 0) & (cb >= 5)
        result[subset] = dict(powered=int((a > 0).sum()), pairs=int((a >= 2).sum()),
                              gained=int(((a > 0) & (b == 0)).sum()), lost=int(((a == 0) & (b > 0)).sum()),
                              safe5=int(win.sum()), gained5=int((win & ~old).sum()),
                              lost5=int((old & ~win).sum()), median_mm=float(np.median(ca)),
                              runs=int(a.sum()), runs_plus=int(np.maximum(0, a-b).sum()),
                              runs_minus=int(np.maximum(0, b-a).sum()))
    return result


def burden(rows, mode, role):
    costs = [movement(r, mode, role) for r in rows]
    return {key: int(sum(c[key] for c in costs)) if key.endswith('reversals')
            else float(np.median([c[key] for c in costs])) for key in costs[0]}


def aggregate(records):
    out = dict(n=len(records), available=sum(r['available'] for r in records),
               selected={role:sum(role in r['roles'] for r in records) for role in ROLES[1:]})
    for mode in MODES:
        out[mode] = {role: grade(records, mode, role) for role in ROLES}
    out['motion'] = {role: burden(records, 'recorded', role) for role in ROLES}
    return out


def qualify(rows):
    """A fixed common witness must improve the original without added motion burden."""
    details = []
    for row in rows:
        def win(role, mode):
            x = assess(row, mode, role, 'broad')
            return x['runs'] > 0 and x['clearance'] >= 5.
        before, after = [movement(row, 'recorded', role) for role in ('original', 'common')]
        ok = all(after[k] <= before[k] for k in ('measured_reversals', 'measured_jerk_per_speed', 'hold_deg'))
        details.append(dict(seed=row['seed'], base=win('original', 'recorded'),
                            common=win('common', 'recorded'), delayed=win('common', 'delayed'),
                            motion=ok))
    return dict(rows=details, passed=sum(r['common'] and not r['base'] and r['delayed'] and r['motion']
                                        for r in details) >= 2 and
                all(not r['base'] or r['common'] for r in details))


def summarize(history):
    out = {}
    for panel, records in history.items():
        first = [r for r in records if r['offer'] == 0]
        chosen = [r for r in records if 'common' in r['roles']]
        out[panel] = dict(all=aggregate(records), first=aggregate(first), screen=qualify(first),
                          selected_motion={k: burden(chosen, 'recorded', k) for k in ('original', 'common')})
    return out


def run():
    manifest = json.loads(MENU.read_text())
    assert cue.pins(map(Path, manifest['pins'])) == manifest['pins']
    history = {}
    with fork.runtime() as test, support.radii(fork) as where:
        for panel in PANELS:
            history[panel] = [screen(row, raw, answer, entry, test, where)
                              for ((row, raw), answer), entry in
                              zip(frozen.inputs(panel), manifest['panels'][panel], strict=True)]
    return history


def report(history):
    files = [Path(__file__), MENU, HISTORY, *[Path(m.__file__) for m in
             (motion, motion.motion, motion.history, support, frozen)]]
    data = dict(pins=cue.pins(files), panels=summarize(history))
    return json.dumps(data, sort_keys=True, indent=1)


if __name__ == '__main__':
    if sys.argv[1:] == ['replay']:
        print(report(json.loads(gzip.decompress(HISTORY.read_bytes()))))
    elif len(sys.argv) == 1:
        data = run()
        raw = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        with HISTORY.open('xb') as f:
            f.write(gzip.compress(raw, mtime=0))
        print(report(data))
    else:
        raise SystemExit('Use no arguments to generate, or replay to summarize.')
