"""CL1957. Match the responsive replies without censoring faults."""
from pathlib import Path
import json
from hashlib import sha256

import numpy as np

from . import rally_airtime_pairs as pairs, rally_airtime_response as response
from .rally_airtime_response import ROOT, TRANSFER, paths, source, transfer

RESULTS = ROOT/'results.json'
TIMES = ('award', 'far', 'first', 'wait', 'lead', 'total', 'sight', 'cue_lead', 'settled')


def values(sides):
    return {k: transfer.screen.quantiles([s[k] for s in sides]) for k in TIMES}


def settled(p, start, stop):
    # Count reads spent back at the starting posture before the next cue.
    qs = np.array([o[2][:5] for o in p['obs'][start-1:stop]])
    rest = np.array(p['obs'][0][3][:5])
    quiet = np.max(abs(np.diff(qs, axis=0)), axis=1) < .002
    ready = np.max(abs(qs[1:]-rest), axis=1) < .02
    return int((ready & quiet).sum())


def side(p, requests):
    d = p['placements']['delivered']
    assert d[0]['near_landed']
    cue = requests[1]['tick']
    f = requests[1]['choice']['f']
    y = pairs.measure(p, 0, cue, f)
    recovery = requests[0]['recovery']
    y.update(settled=settled(p, recovery, cue), cue_lead=f[2]*60.)
    v, old = pairs.incoming(p, 1), pairs.incoming(p, 0)
    req = p['placements']['requested'][1]
    y['reply'] = dict(ball=v, change=pairs.audit.audit.transition(v, old),
                      choice=req.get('selected_index'), target=req['target'], family=req.get('family'))
    y['won'] = d[1]['near_landed']
    y['touch'] = bool(d[1]['near_contact'])
    return y


def measured_prefix(p, n):
    # The final command of each prefix has no matching subsequent observation.
    return dict(points=[dict(actions=p['actions'][:n], obs=p['obs'][:n+1])])


def clocks(rows):
    """Use the same complete pairs for every statistic, including omission."""
    gains = [{k: b[k]-a[k] for k in TIMES} for a, b in (r['sides'] for r in rows)]
    top = max(range(len(gains)), key=lambda i: gains[i]['first'])
    stats = values(gains)
    removed = values(gains[:top]+gains[top+1:])
    gates = [p['first'][2] >= 3. and p['lead'][2] >= 0. for p in (stats, removed)]
    return dict(gain=stats, omit_i=rows[top]['i'], without=removed, passed=all(gates),
                more_recovery=sum(v['first'] >= 3. for v in gains),
                more_usable=sum(v['lead'] >= 3. for v in gains),
                both=sum(v['first'] >= 3. and v['lead'] >= 0 for v in gains))


def analyze(rows, games):
    assert len(rows) == len(games) == 24
    changes = []
    motion = [[], []]
    initial, next_legal = [], []
    costs = []
    for i, (p, g) in enumerate(zip(rows, games, strict=True)):
        old, = g['points']
        assert p['i'] == i and p['card'] == old['card']
        costs.append(p['cost_ns'][p['requests'][0]['tick']+4]/1000.)
        paid = [e['side'] for e in p['events'] if e['kind'] == 'legal_return']
        assert paid == [(-1)**k for k in range(len(paid))] and paid.count(1)-1 == p['award']
        initial.append(p['award'] >= 1)
        next_legal.append(p['award'] == 2)
        if len(p['placements']['delivered']) < 2:
            continue
        assert p['award'] == 1+int(p['placements']['delivered'][1]['near_landed'])
        a, b = side(old, g['requests']), side(p, p['requests'])
        changes.append(dict(i=i, sides=[a, b]))
        n = min(len(v['obs']) for v in (old, p))-1
        for output, rec in zip(motion, (old, p)):
            output.append(measured_prefix(rec, n))
    before, after = [list(x) for x in zip(*(r['sides'] for r in changes), strict=True)]
    sides = [dict(times=values(x), variation=pairs.variety([r['reply'] for r in x]),
                  touch=sum(s['touch'] for s in x), won=sum(s['won'] for s in x),
                  quiet=sum(s['settled'] > 0 for s in x),
                  family=len(set(str(s['reply']['family']) for s in x)),
                  motion=transfer.screen.score.motion(m)) for x, m in zip((before, after), motion)]
    assert sides[1]['won'] == sum(next_legal)
    clock = clocks(changes)
    def won(v):
        return v['won']
    gained = [r['i'] for r in changes if list(map(won, r['sides'])) == [False, True]]
    lost = [r['i'] for r in changes if list(map(won, r['sides'])) == [True, False]]
    matched_target = sum(x['reply']['target'] == y['reply']['target'] for x, y in zip(before, after))
    opponent = dict(legal=len(changes), attempts=sum(initial), rate=len(changes)/sum(initial),
                    matched_target=matched_target, fallback=sides[1]['variation']['fallback'])
    passed = (all(initial) and clock['passed'] and opponent['rate'] >= .99 and
              opponent['fallback'] <= sides[0]['variation']['fallback'] and
              len(gained) >= max(1, len(lost)))
    return dict(complete_starts=0, prefixes=len(rows), direct=sum(initial), second=sum(next_legal),
                gained=gained, displaced=lost, stats=sides, clock=clock, opponent=opponent,
                control_us=transfer.screen.quantiles(costs), rows=changes, passed=passed)


def earlier(history, files):
    # TRANSFER.md pinned this output before moving a heavy import into its CLI.
    meta = ROOT/'earlier_pair_import.json'
    previous = ROOT/'pairs_earlier.json.gz'
    files.update([meta, previous])
    info = json.loads(meta.read_bytes())
    original = source.read(previous)
    assert source.digest(previous) == info['digest'] and info['digest'] in transfer.PLAN.read_text()
    path = Path(pairs.__file__)
    name = str(path.resolve().relative_to(Path.cwd()))
    old_text = path.read_text().replace(info['after'], info['before']).replace(info['inserted'], '')
    assert sha256(old_text.encode()).hexdigest() == original['pins'][name] == info['script']
    assert original.pop('cpu') == info['cpu']
    original['pins'][name] = source.digest(path)
    assert original == {k: v for k, v in history.items() if k != 'cpu'}
    return True


def run():
    assert not RESULTS.exists()
    files = {Path(__file__), pairs.PAIRS, response.OUT}
    held, response_data, history = map(source.read, (TRANSFER, response.OUT, pairs.PAIRS))
    for r in (held, response_data, history):
        assert all(source.digest(f) == d for f, d in r['pins'].items())
        files.update(map(Path, r['pins']))
    assert earlier(history, files)
    reports = {}
    for panel, src in ((909, source.PRACTICE), (914, source.HISTORY[914])):
        rows = [r for r in response_data['rows'] if r['panel'] == panel]
        if rows:
            reports[panel] = analyze(rows, source.read(src)['games'])
    assert (914 in reports) == held['passed']
    passed = bool(held['passed'] and reports[914]['passed'])
    record = dict(passed=passed, historical=history['stats'], transfer=held['metrics'],
                  direct_passed=held['passed'], physical=reports, pins=source.pins(files), cpu=paths.cpu())
    RESULTS.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    for panel, d in reports.items():
        print(panel, d['passed'], d['opponent'], d['clock'], d['gained'], d['displaced'])


if __name__ == '__main__':
    run()
