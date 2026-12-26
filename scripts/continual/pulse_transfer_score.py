"""CL1455. Evaluate one-write effects on saved public encoders without physics."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import hold_forecast as desk, opening_replay, pulse_transfer as model, servo_switch_score as table

ROOT = Path('artifacts/cl1455_pulse_transfer')
BASE = ROOT.parent / 'cl722_desk_memory'
PAIRS = ROOT.parent / 'cl723_motion_forks'
REFERENCE = ROOT.parent / 'cl1440_local_response/results.json'
LEVER = opening_replay.LEVER
TIMES = model.INTERVAL * np.arange(7)


def load(path):
    with gzip.open(path) as f:
        return json.load(f)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def donor(tapes):
    body = model.Response()
    for tape in tapes:
        body.begin()
        for t, u, q, ack in tape:
            body.tick(t, q @ LEVER, u @ LEVER, ack)
    return body.infer(delays=(0,))[0]


def recorded(raw):
    rows = csv.DictReader(StringIO(raw))
    result = []
    for key, tape in desk.read(StringIO(raw)):
        saved = []
        for t, u, q in tape:
            r = next(rows)
            assert r['id'] == key and t == float(r['read_ms'])
            ack = t + sum(float(r[s]) for s in ('sense_ms', 'choose_ms', 'convert_ms', 'ack_ms'))
            saved.append((t, np.asarray(u), np.asarray(q), ack))
        if int(key) >= 51:
            result.append(saved)
    assert len(result) == 8
    return result


def forecasts(body, current, sources):
    shapes = dict(zero=np.zeros(8), generic=model.GENERIC,
                  local=body.infer(delays=(0,))[0], reset=current.infer(delays=(0,))[0])
    probs = {}
    for name, shape in dict(neutral=model.GENERIC, **sources).items():
        shapes[name], probs[name] = body.infer(shape)
        shapes[name + "_frozen"] = model.shifted(shape).mean(axis=0)
        if name != 'neutral':
            shapes[name + '_fixed'] = shape
            shapes[name + '_local'] = body.infer(shape, (0,))[0]
            shapes[name + '_reset'] = current.infer(shape)[0]
    return shapes, {k: v.tolist() for k, v in probs.items()}


def eligible(commands, branches):
    edits = {}
    for key, branch in branches.items():
        if not branch or len(branch['edits']) != 1:
            continue
        (i, u), = branch['edits']
        assert i == branch['index']
        delta = np.subtract(u, commands[i])
        assert delta[0] == delta[-1] == 0
        if delta[1] and delta[1] == delta[2] == delta[3]:
            edits.setdefault(i, []).append((key, delta[1:4]))
    return edits


def predictions(body, sources, commands, heights, edits):
    current = model.Response()
    body.begin()
    for i, (u, height) in enumerate(zip(commands, heights, strict=True)):
        for memory in (body, current):
            memory.tick(i * model.INTERVAL, 1000 * height, u[1:4] @ LEVER)
        if i in edits:
            shapes, probs = forecasts(body, current, sources)
            for key, delta in edits[i]:
                yield dict(at=i, key=key, change_deg=float(delta[0]), weights=probs, pred={
                    k: model.pulse(shape, delta @ LEVER, TIMES).tolist() for k, shape in shapes.items()})


def history(g, sources, files):
    base, pairs = [p / f'case-{g}.json.gz' for p in (BASE, PAIRS)]
    files.update((base, pairs))
    body = model.Response()
    rows = []
    original = [r for r in load(base) if r['role'] == 'reset']
    for slot, (row, pair) in enumerate(zip(original, load(pairs), strict=True)):
        assert pair['seed'] == row['seed'] == 72201 + g * 4 + slot
        commands = np.asarray([t['issued'] for t in row['trace']])
        branches = pair['results']
        base_z = branches['base']['encoder']
        edits = eligible(commands, branches)
        scores = []
        for p in predictions(body, sources, commands, base_z, edits):
            i = p['at']
            z = branches[p['key']]['encoder']
            assert base_z[:i+1] == z[:i+1] and len(z) == len(base_z)
            y = np.diff(np.subtract(z[i:i+7], base_z[i:i+7])) * 30000
            assert len(y) == 6
            scores.append(dict(**p, actual=y.tolist()))
        rows.append(dict(seed=row['seed'], group=g, slot=slot, edits=scores))
    return rows


def summarize(rows):
    """Average intervals within edit, then edits within offer, then offers."""
    keys = list(rows[0]['edits'][0]['pred'])
    values = []
    signs = []
    for row in rows:
        y = np.array([e['actual'] for e in row['edits']])
        guess = np.array([[e['pred'][k] for k in keys] for e in row['edits']])
        values.append(np.mean(abs(guess - y[:, None]), axis=0))
        signs.append((guess * y[:, None]).transpose(0, 2, 1)[abs(y) >= 10] > 0)
    errors = np.array(values)
    avg = errors.mean(axis=2)
    group = np.array([r['group'] for r in rows])
    by_history = np.array([avg[group == i].mean(axis=0) for i in sorted(set(group))])
    correct = np.concatenate(signs)
    metrics = {}
    for j, k in enumerate(keys):
        metrics[k] = dict(mae=float(avg[:, j].mean()), by_history=by_history[:, j].tolist(),
                          intervals=errors[:, j].mean(axis=0).tolist(), correct=int(correct[:, j].sum()))
    pairs = {}
    for source in ('table', 'desk'):
        gain = avg - avg[:, keys.index(source), None]
        pairs[source] = {k: dict(wins=int((d > 1.e-10).sum()), losses=int((d < -1.e-10).sum()),
                                 omit_best=float(d.sum() - max(d[group == i].sum() for i in set(group))))
                         for k, d in zip(keys, gain.T, strict=True)}
    return dict(offers=len(rows), edits=sum(len(r['edits']) for r in rows), material=len(correct),
                metrics=metrics, pairs=pairs)


def windows(rows):
    all_rows = [r for r in rows if r['edits']]
    subsets = dict(all=all_rows, opening=[r for r in all_rows if r['slot'] == 0],
                   later=[r for r in all_rows if r['slot'] > 0])
    for k, condition in [('early', lambda e, r: e['at'] == r['edits'][0]['at']),
                         ('lift', lambda e, r: e['change_deg'] < 0),
                         ('lower', lambda e, r: e['change_deg'] > 0)]:
        subsets[k] = [dict(r, edits=selected) for r in all_rows
                      if (selected := [e for e in r['edits'] if condition(e, r)])]
    return {k: summarize(v) for k, v in subsets.items()}


def diagnostics(rows):
    """Post hoc. Where does sign survive, and what can a linear pulse explain?"""
    edits = [e for r in rows for e in r['edits']]
    y = np.array([e['actual'] for e in edits])
    use = abs(y) >= 10
    keys = list(edits[0]['pred'])
    correct = {k: ((np.array([e['pred'][k] for e in edits]) * y > 0) & use).sum(axis=0).tolist()
               for k in keys}
    pairs = [(a, b) for r in rows for a in r['edits'] for b in r['edits']
             if a['at'] == b['at'] and a['change_deg'] < 0 and b['change_deg'] == -a['change_deg']]
    opposite = np.array([[a['actual'], b['actual']] for a, b in pairs])
    # A linear predictor must output p and -p. By the triangle inequality
    # its mean absolute error on each pair is at least |y+ + y-| / 2.
    floor = abs(opposite.mean(axis=1))
    metrics = {}
    for k in keys:
        pred = np.array([[a['pred'][k], b['pred'][k]] for a, b in pairs])
        np.testing.assert_allclose(pred[:, 0], -pred[:, 1], atol=1.e-10)
        metrics[k] = float(abs(pred - opposite).mean())
    return dict(material=use.sum(axis=0).tolist(), correct=correct, paired=len(pairs),
                paired_mae=metrics, floor=float(floor.mean()), floor_intervals=floor.mean(axis=0).tolist())


def passes(stats, source):
    controls = ('local', 'neutral', source + '_fixed')
    return (all(stats[w]['metrics'][source]['mae'] <= .9 * stats[w]['metrics'][k]['mae']
                for w in ('all', 'early') for k in controls)
            and all(stats['all']['pairs'][source][k]['omit_best'] > 0 for k in controls))


def main():
    start = process_time()
    files = {ROOT / 'PROTOCOL.md', Path(__file__), REFERENCE, table.SOURCE,
             BASE / 'results.json', PAIRS / 'results.json',
             *(Path(m.__file__) for m in (model, desk, opening_replay, table, table.table))}
    ref = json.loads(REFERENCE.read_bytes())
    raw = desk.recorded()
    assert ref['recordings'] == {desk.SOURCE: sha256(raw.encode()).hexdigest()}
    desk_shape = donor(recorded(raw))
    games = load(table.SOURCE)['games']
    assert len(games) == 24
    rows, shapes = [], []
    for g in range(4):
        tapes = [[(t, u, q, t) for t, u, q in table.opening(game)] for game in games[6*g:6*g+6]]
        assert all(1 < len(tape) <= 120 for tape in tapes)
        sources = dict(table=donor(tapes), desk=desk_shape)
        shapes.append(dict(lengths=list(map(len, tapes)), **{k: v.tolist() for k, v in sources.items()}))
        rows.extend(history(g, sources, files))
    stats = windows(rows)
    assert stats['all']['edits'] == 93
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)}
    for d in (BASE, PAIRS):
        for k, v in json.loads((d / 'results.json').read_bytes())['hashes'].items():
            assert pins[k] == v
    for k in ref['pins'].keys() & pins.keys():
        assert pins[k] == ref['pins'][k]
    gates = {k: passes(stats, k) for k in sources}
    result = dict(pins=pins, recordings=ref['recordings'], diagnostics=diagnostics(rows),
                  cpu=process_time()-start, shapes=shapes,
                  stats=stats, gates=gates, rows=rows)
    (ROOT / 'results.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
    print(gates, result['cpu'])
    for k in stats['all']['metrics']:
        print(k, *(round(s['metrics'][k]['mae'], 3) for s in stats.values()))


if __name__ == '__main__':
    main()
