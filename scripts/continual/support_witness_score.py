"""CL824. Audit the saved public comparisons, then score against scene assignments."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

from . import release_identity as prior, release_identity_score as old, support_witness as witness


ROOT = Path('artifacts/cl824_support_witness')
RELEASES = old.RELEASES+('lost',)
REVEALS = ('reveal95', 'reveal140')
ROLES = ('base', 'flanks', 'center', 'both', 'stale')


def compare(row, plain):
    """A receipt timestamp can include multiple deliveries. Check them all."""
    assert row['empty'] == plain['empty']
    first = [None, None]
    for a, b in zip(row['frames'], plain['frames'], strict=True):
        assert a[:3] == b[:3]
        k, stamp, now, digest = a
        assert stamp <= now
        if digest != b[3] and first[k] is None:
            first[k] = now
    assert all(v is not None for v in first)
    at = row['base']
    return dict(side=first[0], wrist=first[1],
                identical_at_grant=None if at is None else min(first) > at,
                margin_ms=None if at is None else 1000*(min(first)-at))


def metrics(rows, role):
    def granted(r):
        return r['grants'][role] is not None

    free = [r for r in rows if r['kind'] in RELEASES]
    accepted = [r for r in free if granted(r)]
    false = [r for r in rows if r['kind'] not in RELEASES and granted(r)]
    return dict(n=len(rows), permitted=len(accepted)+len(false), releases=len(free), accepted=len(accepted),
                early=sum(r['base'] < 0 for r in accepted),
                late=sum(r['base'] >= r['deadline'] for r in accepted),
                lost=[[r['seed'], r['kind']] for r in free if r['base'] is not None and not granted(r)],
                false=len(false), unchanged_video=sum(r.get('visibility', {}).get('identical_at_grant') is True
                                                      for r in false))


def diagnostic(data):
    raw = (ROOT/'diagnostic.json.gz').read_bytes()
    extra = json.loads(gzip.decompress(raw))
    records = {(r['seed'], r['kind']): r for r in data+extra}
    assert len(records) == len(data)+len(extra) and len(extra) == 16
    for r in extra:
        assert prior.replay(r['new_trace'])['grants']['either'] == r['base']
    outcomes = {}
    for negative, positive in [('hidden', 'lost'), ('coast', 'lost'), ('show140', 'drop')]:
        cases = []
        for seed in range(81601, 81609):
            free, altered = records[seed, positive], records[seed, negative]
            visible = compare(free, altered)
            first = min(visible['side'], visible['wrist'])
            decisions = [witness.permissions(r['base'], r['evidence'], r['stale']) for r in (free, altered)]
            if visible['identical_at_grant']:
                assert decisions[0] == decisions[1]
            cases.append(dict(seed=seed, real=free['base'], other=altered['base'],
                              accepted=decisions[0]['both'], false=decisions[1]['both'],
                              deadline=free['deadline'], first_ms_before_arrival=1000*(free['deadline']-first),
                              **visible))
        outcomes[negative] = dict(genuine=positive, cases=cases,
                                  identical=sum(c['identical_at_grant'] is True for c in cases),
                                  too_late=sum(c['first_ms_before_arrival'] <= 0 for c in cases))
    return dict(hash=sha256(raw).hexdigest(), groups=outcomes)


def report():
    recorded = old.report()
    assert recorded == json.loads((old.ROOT/'results.json').read_text())
    assert recorded['reference_stopped']
    earlier = {(r['seed'], r['kind']): r for r in recorded['rows']['fresh']}
    raw = (ROOT/'evidence.json.gz').read_bytes()
    data = json.loads(gzip.decompress(raw))
    rows = []
    for r in data:
        seed, kind = r['seed'], r['kind']
        if r['new_trace'] is None:
            decision = earlier[seed, kind]
            assert r['deadline'] == decision['deadline']
        else:
            decision = prior.replay(r['new_trace'])
        assert r['base'] == decision['grants']['either']
        if r['base'] is not None:
            assert r['frames'][r['cut']-1][2] == r['base']
        grants = witness.permissions(r['base'], r['evidence'], r['stale'])
        assert all(v is None or v == r['base'] for v in grants.values())
        row = dict(seed=seed, kind=kind, deadline=r['deadline'], base=r['base'], grants=grants)
        if kind in REVEALS:
            plain, = [x for x in data if x['seed'] == seed and x['kind'] == 'swap10']
            row['visibility'] = compare(r, plain)
        rows.append(row)
    # Three waits and the 'near' substitution were already denied. The exact
    # relabeling controls use the genuine drop pixels and are reported separately.
    for (seed, kind), r in earlier.items():
        if kind in ('still', 'carry', 'gravity', 'near'):
            assert r['grants']['either'] is None
            rows.append(dict(seed=seed, kind=kind, deadline=None, base=None,
                             grants=witness.permissions(None, None, None)))
    kinds = RELEASES + old.WAITS + old.SWITCH + REVEALS
    assert sorted((r['seed'], r['kind']) for r in rows) == sorted(
        (seed, k) for seed in range(81601, 81609) for k in kinds)

    def grade(which):
        return {role: metrics([r for r in rows if r['kind'] in which], role) for role in ROLES}

    scores = grade(kinds)
    summary = {k: grade((k,)) for k in kinds}
    retained = 10*scores['both']['accepted'] >= 9*scores['base']['accepted']
    standalone = retained and scores['both']['false'] == 0
    narrow = retained and summary['hidden']['both']['false'] == 0
    return dict(hash=sha256(raw).hexdigest(), prior_hash=recorded['hashes'][str(old.ROOT/'marks.json.gz')],
                standalone=standalone, narrow=narrow, scores=scores, by_kind=summary, diagnostic=diagnostic(data),
                relabeled={role: summary['drop'][role]['permitted'] for role in ROLES}, rows=rows)


if __name__ == '__main__':
    start = process_time()
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')
    print('CPU', process_time()-start)
