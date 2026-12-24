"""CL816. Grade only after the public release decision has been recorded."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

from .release_identity import replay

ROOT = Path('artifacts/cl816_release_identity')
PIN = '0404752601bf29f8dd4b0d9c74c75bf4ee85b48d'
ROLES = ('original', 'side', 'wrist', 'either')
RELEASES = ('drop', 'retreat', 'occluded', 'nudge')
WAITS = ('still', 'carry', 'gravity', 'hidden')
SWITCH = ('near', 'swap10', 'swap30', 'swap50', 'swap70')


def archived():
    folder = Path('artifacts/cl805_scene_vertical')
    manifest = json.loads(subprocess.check_output(['git', 'show', f'{PIN}:{folder}/results.json']))
    rows, hashes = [], {}
    for i in range(4):
        path = folder/f'reset-{i}.json.gz'
        raw = path.read_bytes()
        hashes[str(path)] = sha256(raw).hexdigest()
        if hashes[str(path)] != manifest['hashes'][str(path)]:
            raise ValueError(f'Archive mismatch at {path}')
        for r in json.loads(gzip.decompress(raw)):
            decision = replay(r['detections'])
            assert decision['grants']['original'] == next((t['i']/30 for t in r['trace'] if t['started']), None)
            kind = 'drop' if r['level'] is not None else 'carry'
            limit = r['contacts'][0]['time'] if kind == 'drop' else None
            rows.append(dict(seed=r['seed'], kind=kind, deadline=limit, **decision))
    return rows, hashes


def extract(r):
    decision = replay(r['trace'])
    return dict(seed=r['seed'], kind=r['kind'], mode=r['mode'], color=r['color'], gray=r['gray'],
                deadline=r['deadline'], **decision)


def metrics(rows, role):
    grants = [r for r in rows if r['grants'][role] is not None]
    positives = [r for r in rows if r['kind'] in RELEASES]
    granted = [r for r in grants if r['kind'] in RELEASES]
    early = [r for r in granted if r['grants'][role] < 0]
    leads = [1000*(r['deadline']-r['grants'][role]) for r in granted if r not in early]
    def false(kinds):
        return sum(r['kind'] in kinds for r in grants)
    return dict(n=len(rows), releases=len(positives), grants=len(granted), missed=len(positives)-len(granted),
                timely=sum(x > 0 for x in leads), late=sum(x <= 0 for x in leads), premature=len(early),
                median_lead_ms=median(leads) if leads else None, waits=false(WAITS),
                substituted=false(SWITCH), twins=false(('swap0',)))


def compare(rows):
    assert all(r['grants'][k] in (None, r['grants']['original']) for k in ROLES for r in rows)
    scores = {role: metrics(rows, role) for role in ROLES}
    for k in ROLES:
        def removed(kinds):
            return [[r['seed'], r['kind']] for r in rows if r['kind'] in kinds
                    and r['grants']['original'] is not None and r['grants'][k] is None]
        scores[k].update(losses=removed(RELEASES), blocked=removed(SWITCH))
    return scores


def compare_small_motion(sample):
    """Post hoc. Compare already accepted prefixes without changing either decision."""
    a, b = [next(r['trace'] for r in sample if r['kind'] == kind) for kind in ('nudge', 'swap10')]
    ends = [next(i for i, t in enumerate(seq) if t['gate']['verified']) for seq in (a, b)]
    lock = next(t for t in a if t['new_lock'] is not None)
    scales = [lock['new_lock'][2], lock['wrist']['ball'][2]]
    largest = [0., 0.]
    for i in range(min(ends)+1):
        x, y = a[i], b[i]
        assert x['gate']['stamp'] == y['gate']['stamp']
        for k, (u, v) in enumerate(((x, y), (x['wrist'], y['wrist']))):
            if not (u and v and u['ball'] and v['ball']):
                continue
            if k:
                assert u['stamp'] == v['stamp']
            delta = abs(u['ball'][1]-v['ball'][1])
            largest[k] = max(largest[k], delta*20/scales[k])
    return dict(seed=sample[0]['seed'], same_frame=ends[0] == ends[1],
                read_ms=[1000*seq[i]['gate']['read'] for seq, i in zip((a, b), ends, strict=True)],
                max_side_mm=largest[0], max_wrist_mm=largest[1])


def report():
    raw = (ROOT/'marks.json.gz').read_bytes()
    observed = json.loads(gzip.decompress(raw))
    assert observed['pin'] == PIN
    original = Path('artifacts/cl812_chroma_flank/receipts.json.gz')
    if observed['original_hash'] != sha256(original.read_bytes()).hexdigest():
        raise ValueError('CL812 reference changed')
    known = [extract(r) for r in observed['known']]
    fresh = [extract(r) for r in observed['fresh']]
    history, hashes = archived()
    hashes[str(original)] = observed['original_hash']
    hashes[str(ROOT/'marks.json.gz')] = sha256(raw).hexdigest()
    assert len(known) == 8 and len(history) == 44 and len(fresh) == 112
    diagnostic = []
    for seed in range(81601, 81609):
        sample = [r for r in observed['fresh'] if r['seed'] == seed]
        assert sorted(r['kind'] for r in sample) == sorted(RELEASES+WAITS+SWITCH+('swap0',))
        diagnostic.append(compare_small_motion(sample))
        real, = [r for r in sample if r['kind'] == 'drop']
        twin, = [r for r in sample if r['kind'] == 'swap0']
        assert real['digests'] == twin['digests'] and real['trace'] == twin['trace']
        assert all(all(a != b for a, b in zip(r['digests'], real['digests'], strict=True))
                   for r in sample if r['kind'] in SWITCH)
    sets = {'cl805': history, 'cl812': known, 'fresh': fresh}
    summaries = {k: compare(group) for k, group in sets.items()}
    by_kind = {k: compare([r for r in fresh if r['kind'] == k]) for k in RELEASES+WAITS+SWITCH+('swap0',)}
    by_seed = {str(s): compare([r for r in fresh if r['seed'] == s]) for s in range(81601, 81609)}
    fresh_stats = summaries['fresh']['either']
    stopped = [81202, 'near'] in summaries['cl812']['either']['blocked']
    preserved = all(not group['either']['losses'] for group in summaries.values())
    blocked = len({s for s, _ in fresh_stats['blocked']})
    clean = all(not any(group['either'][k] for k in ('premature', 'waits', 'substituted'))
                for group in summaries.values())
    return dict(pin=PIN, hashes=hashes, reference_stopped=stopped, preserved=preserved,
                fresh_blocked_seeds=blocked, useful=stopped and preserved and blocked >= 2,
                all_visible_rejected=clean, summaries=summaries, by_kind=by_kind, by_seed=by_seed,
                nudge_vs_swap10=diagnostic, rows=sets)


if __name__ == '__main__':
    start = process_time()
    data = report()
    (ROOT/'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for panel, s in data['summaries'].items():
        for role in ROLES:
            print(panel, role, s[role])
    print('Additional veto', data['useful'], 'All visible rejected', data['all_visible_rejected'])
    print('CPU', process_time()-start)
