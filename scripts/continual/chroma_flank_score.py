"""CL812. Score paired gate receipts without a renderer or motor."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

ROOT = Path('artifacts/cl812_chroma_flank')
ROLES = ('original', 'chroma')


def outcome(row, role):
    view = row[role]
    events = view['candidates']
    t = view['at']
    deadline = row['deadline']
    positive = row['kind'] in ('drop', 'retreat')
    assert positive == (deadline is not None)
    assert all(v['stamp'] <= v['read'] and v['evidence'] for v in events)
    assert t == next((v['read'] for v in events if v['verified']), None)
    missing = [any(a is None for a in v['shifts']) for v in events]
    both = [v for v, gap in zip(events, missing, strict=True) if not gap]
    if t is not None:
        entry = next(v for v in events if v['verified'])
        assert entry['allowed'] and entry['clearance'] > .1
        assert all(s is not None and s <= .4*entry['departure'] for s in entry['shifts'])
        left, right = entry['continuity']
        assert not left['broken'] and not right['broken']
        assert abs(left['began']-right['began']) <= .060
        reason = 'verified'
    elif not view['locks']:
        reason = 'no_lock'
    elif not events:
        reason = 'no_descent_evidence'
    elif any(v['allowed'] for v in events):
        reason = 'identity_veto'
    elif not both:
        reason = 'missing_flank'
    elif all(any(s > .4*v['departure'] for s in v['shifts']) for v in both):
        reason = 'attachment'
    else:
        reason = 'clearance_unconfirmed'
    accepted = t is not None and t >= 0 and positive
    return dict(reason=reason, at=t, lock=view['locks'] > 0,
                missing_flank=any(missing), evidence=len(events),
                lead_ms=1000*(deadline-t) if accepted else None,
                accepted=accepted, timely=accepted and t < deadline,
                premature=positive and t is not None and t < 0,
                false_start=not positive and t is not None)


def evaluate(row):
    extra = {k: row[k] for k in ('color', 'gray', 'last') if k in row}
    return dict(seed=row['seed'], kind=row['kind'], mode=row['mode'], frames=row['frames'],
                positive=row['deadline'] is not None, **extra,
                **{k: outcome(row, k) for k in ROLES})


def score(group):
    def counts(rows, role):
        values = [r[role] for r in rows]
        leads = [r['lead_ms'] for r in values if r['accepted']]
        return dict(n=len(values), reasons=dict(Counter(r['reason'] for r in values)),
                    no_lock=sum(not r['lock'] for r in values),
                    missing_flank=sum(r['missing_flank'] for r in values),
                    median_lead=median(leads) if leads else None,
                    absent=sum(r['at'] is None for r in values),
                    late=sum(r['accepted'] and not r['timely'] for r in values),
                    **{k: sum(r[k] for r in values) for k in ('accepted', 'timely', 'premature', 'false_start')})

    good = [r for r in group if r['positive']]
    bad = [r for r in group if not r['positive']]
    out = {role: dict(releases=counts(good, role), waits=counts(bad, role)) for role in ROLES}
    def trials(test):
        return [{k: r[k] for k in ('seed', 'kind', 'color', 'gray') if k in r}
                for r in good if test(r['original'], r['chroma'])]
    out.update(gains=trials(lambda a, b: b['accepted'] and not a['accepted']),
               losses=trials(lambda a, b: a['accepted'] and not b['accepted']),
               timely_gains=trials(lambda a, b: b['timely'] and not a['timely']),
               timely_losses=trials(lambda a, b: a['timely'] and not b['timely']))
    both = [(r['original']['at'], r['chroma']['at']) for r in good
            if r['original']['accepted'] and r['chroma']['accepted']]
    out['timing'] = dict(same=sum(a == b for a, b in both), earlier=sum(b < a for a, b in both),
                         later=sum(b > a for a, b in both))
    return out


def report():
    raw = (ROOT/'receipts.json.gz').read_bytes()
    data = json.loads(gzip.decompress(raw))
    for path, expected in data['hashes'].items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed receipt {path}')
    archive, fresh = ([evaluate(r) for r in data[key]] for key in ('archive', 'fresh'))
    assert sorted(r['seed'] for r in archive) == list(range(80501, 80545))
    assert len(fresh) == 64
    cells = {}
    for color in (False, True):
        for gray in (False, True):
            key = ('color' if color else 'neutral') + ('_gray' if gray else '_warm')
            rows = [r for r in fresh if r['color'] == color and r['gray'] == gray]
            assert len(rows) == len({(r['seed'], r['kind']) for r in rows}) == 16
            cells[key] = score(rows)
    dev, new = score(archive), score(fresh)
    passed = (len(dev['gains']) >= 5 and not dev['losses']
              and all(not r['chroma']['false_start'] and not r['chroma']['premature'] for r in archive+fresh)
              and all(not s['losses'] and len(s['timely_gains']) >= len(s['timely_losses'])
                      for s in cells.values()))
    return dict(receipts=sha256(raw).hexdigest(), passed=passed, archive=dev, fresh=new, cells=cells,
                rows=archive+fresh)


if __name__ == '__main__':
    start = process_time()
    results = report()
    (ROOT/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    for label, group in [('archive', results['archive']), ('fresh', results['fresh']), *results['cells'].items()]:
        for role in ROLES:
            pos, neg = group[role]['releases'], group[role]['waits']
            print(label, role, 'accepted', pos['accepted'], 'timely', pos['timely'], 'false', neg['false_start'])
    print('Passed', results['passed'], 'CPU', process_time()-start)
