"""Extract the existing comparable stroke windows, with no simulation or refit."""
from dataclasses import dataclass
from functools import cache
from gzip import open as gzip_open
from hashlib import sha256
import json
from pathlib import Path


ARTIFACTS = Path('artifacts')
STARTS = ARTIFACTS / 'tt1385_low_starts'
PRACTICE = ARTIFACTS / 'tt1389_native_direction'
INCUMBENT = ARTIFACTS / 'tt1395_block_games'
SPECIALIST = ARTIFACTS / 'tt1396_marked_block'
WITNESS = ARTIFACTS / 'tt1397_block_witness'


@dataclass(frozen=True)
class Pair:
    receipt: str
    launch: int
    point: int
    leg: int
    onset: tuple[float, ...] | None
    awards: tuple[bool, bool | None]


def eligible(onset):
    """The published TT1385 gate, using only the first optical packet."""
    if onset is None:
        return False
    x, y, _, vx, vy, _ = onset
    return vy < -4.25 and x + vx * (-1.53 - y) / vy < -.20


def digest(value):
    canonical = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)
    return sha256(canonical.encode()).hexdigest()


def load():
    pins = {}

    @cache
    def read(path):
        pins[str(path)] = sha256(path.read_bytes()).hexdigest()
        opener = gzip_open if path.suffix == '.gz' else open
        with opener(path, 'rt') as handle:
            return json.load(handle)

    practice = []
    practice_report = read(PRACTICE / 'summary.json')
    practice_plan = PRACTICE / 'protocol.json'
    read(practice_plan)
    assert practice_report['protocol'] == pins[str(practice_plan)]
    starts = (r for r in read(STARTS / 'summary.json')['rows'] if r['group'] != 'train')
    for i, (start, receipt) in enumerate(zip(starts, practice_report['rows'], strict=True)):
        path = PRACTICE / f'case-{i:02}.json.gz'
        case = read(path)
        source = Path(start['f'])
        point = read(source)['points'][start['j']]
        window = point['windows'][start['k']]
        branch = case['branches'][1]  # Native constant roll, as used in TT1396.
        packet = window['ticks'][0]
        x = tuple(packet['x'])
        old, new = case['base']['legal'], branch['replay']['legal']
        assert pins[str(path)] == receipt['digest']
        assert case['i'] == i and case['protocol'] == practice_report['protocol']
        assert (start['group'], start['launch']) == (receipt['group'], receipt['launch'])
        assert x == tuple(start['onset']) and eligible(x)
        assert all(packet[k] == branch['packets'][0][k] for k in ('x', 'q', 'ref'))
        assert digest(branch['tape']) == branch['replay']['commands']
        assert old == receipt['prior'] == point['credit'][start['k']]['legal']
        assert new == receipt['live'][1]
        practice.append(Pair(str(path), start['launch'], start['j'], start['k'], x, (old, new)))

    assessment = []
    witness = read(WITNESS / 'summary.json')
    prior_plan = read(INCUMBENT / 'protocol.json')
    fixed_plan = read(SPECIALIST / 'protocol.json')
    assert prior_plan['indices'] == fixed_plan['indices']
    assert prior_plan['deck'] == fixed_plan['deck']
    roles = ((INCUMBENT, 'prior'), (SPECIALIST, 'fixed'))
    witness_points = [iter(read(WITNESS / f'{role}.json')['points']) for _, role in roles]
    for index, summary in zip(prior_plan['indices'], witness['rows'], strict=True):
        assert index == summary['index']
        launch = prior_plan['deck']['assessment'][index]['id']
        paths = [root / f'{role}-{index:02}.json.gz' for root, role in roles]
        old, new = games = [read(path) for path in paths]
        for game, path, receipts in zip(games, paths, witness_points, strict=True):
            assert game['complete'] and game['index'] == index
            assert pins[str(path)] == witness['pins'][str(path)]
            for point in game['points']:
                receipt = next(receipts)
                assert receipt['source'] == pins[str(path)] and receipt['i'] == index
                assert receipt['events'] == digest(point['events'])
                assert receipt['stats']['near'] == sum(c['legal'] for c in point['credit'])
        assert [old['returns'], new['returns']] == summary['scores']
        assessment.extend(common_windows(str(paths[0]), launch, old, new, summary['first']))
    assert all(next(receipts, None) is None for receipts in witness_points)
    assert not {r.launch for r in practice} & {r.launch for r in assessment}
    return practice, assessment, dict(sorted(pins.items()))


def common_windows(receipt, launch, old, new, first):
    """Include common-prefix decisions and the first changed stroke of each game."""
    found_first = False
    for j, (old_point, new_point) in enumerate(zip(old['points'], new['points'])):
        assert old_point['card'] == new_point['card'] and old_point['shot'] == new_point['shot']
        left = zip(old_point['windows'], old_point['credit'], strict=True)
        right = zip(new_point['windows'], new_point['credit'], strict=True)
        for k, ((w, c), (u, d)) in enumerate(zip(left, right)):
            t = w['t']
            assert t == u['t'] and w['ticks'][0] == u['ticks'][0] and w['pre'] == u['pre']
            assert old_point['actions'][:t] == new_point['actions'][:t]
            assert [e for e in old_point['events'] if e['step'] <= t] == [
                e for e in new_point['events'] if e['step'] <= t]
            old_legal, new_legal = c['legal'], d['legal']
            x = w['ticks'][0]['x']
            onset = None if x is None else tuple(x)
            if eligible(onset):
                assert first == dict(j=j, k=k, same=True, prior=old_legal, fixed=new_legal)
                assert (d['eligibility'] or {}).get('low_block') and c['eligibility'] != d['eligibility']
                yield Pair(receipt, launch, j, k, onset, (old_legal, new_legal))
                found_first = True
                break
            assert old_legal == new_legal and not (d['eligibility'] or {}).get('low_block')
            yield Pair(receipt, launch, j, k, onset, (old_legal, None))
        if found_first:
            break
        assert old_point['actions'] == new_point['actions'] and old_point['events'] == new_point['events']
        assert len(old_point['windows']) == len(new_point['windows'])
    assert found_first == (first is not None)
    if not found_first:
        assert len(old['points']) == len(new['points'])
