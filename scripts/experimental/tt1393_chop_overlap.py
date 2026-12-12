"""Post-run check of which previously probed returns the live chop lottery reached."""
from pathlib import Path

from . import tt1392_chop_audit as audit
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1393_chop_overlap')


def compare():
    cut = audit.live.S.cut
    path = cut.ROOT/'paired.json.gz'
    assert _hash(path) == _read(cut.ROOT/'summary.json')['pairs']
    rows = _read(path)['rows']['chop']
    result = []
    for i, replay in enumerate(rows):
        games = []
        for module in (audit.control, audit.live):
            f = module.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f) == _read(module.ROOT/'prior.json')['files'][i]
            games.append(_read(f))
        old, new = [g['points'] for g in games]
        first = next(p for p in new if len(p['placements']['delivered']) > 1)
        q = first['placements']['requested'][1]
        assert i == replay['game'] and first['card']['id'] == replay['id']
        for k in ('time_s', 'target', 'observed_ball', 'observed_incoming', 'observed_spin', 'carriage'):
            assert q[k] == replay['request'][k]
        same = [p['events'] for p in old] == [p['events'] for p in new]
        diffs = [(j, k) for j, (a, b) in enumerate(zip(old, new))
                 for k, (d, e) in enumerate(zip(a['placements']['delivered'], b['placements']['delivered']))
                 if d != e]
        if not same and not diffs:
            raise ValueError('Unlocalized physical difference')
        if not same:
            j, k = diffs[0]
            a, b = [points[j]['placements']['requested'][k] for points in (old, new)]
            assert all(a[m] == b[m] for m in ('target', 'time_s', 'observed_ball',
                       'observed_incoming', 'observed_spin', 'carriage'))
            assert b['style'] == 'chop'
        result.append(dict(index=i, launch=replay['id'], same_events=same,
            first_changed=None if same else list(diffs[0]), first_chop=q['style']=='chop',
            forced_first_after=replay['after'], scores=[g['returns'] for g in games]))
    return result


def run():
    ROOT.mkdir(exist_ok=True)
    paths = [Path(__file__), audit.ROOT/'summary.json', audit.live.S.cut.ROOT/'paired.json.gz',
             audit.live.S.cut.ROOT/'summary.json', audit.live.ROOT/'prior.json', audit.control.ROOT/'prior.json']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths}
    rows = compare()
    _write(ROOT/'summary.json', dict(pins=pins, rows=rows, unchanged=sum(r['same_events'] for r in rows),
        possible=[r['index'] for r in rows if r['forced_first_after'] <= -20.],
        selected=[r['index'] for r in rows if r['first_chop']]))


if __name__ == '__main__':
    run()
