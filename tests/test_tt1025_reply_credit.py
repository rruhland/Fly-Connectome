"""Mixed reply attribution checks without a simulator."""
from pathlib import Path

from scripts.experimental import tt1025_reply_credit as E
from scripts.experimental import tt1026_delayed_filter as C
from scripts.experimental import tt1027_reply_transfer as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_common_target_replay_and_pins():
    study = _read(E.ROOT/'summary.json')
    assert _hash(Path(E.__file__)) == study['source']
    assert all(_hash(Path(f)) == h for f, h in study['files'].items())
    pairs = [r for r in study['rows'] if 'next' in r]
    same = [r for r in pairs if r['same'] and r.get('common')]
    assert E.compare(pairs) == study['counts']['all']
    assert E.compare(same) == study['counts']['same_common']
    assert len(pairs) == 32 and len(same) == 8
    for r in same:
        assert all(r['paid'])
        for trial in r['issued']:
            assert trial['mismatch'] is None
            assert all(trial['next'][role] is None for role in r['common'])
    assert [r['i'] for r in same if r['next'][0]['next_paid'] != r['next'][1]['next_paid']] == [0, 3, 19]


def test_delayed_practice_is_chronological():
    rows = _read(C.SOURCES)['rows']
    report = _read(C.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in report['files'].items())
    for role in ('now', 'both'):
        trial = C.practice(rows, role == 'both')
        assert trial['events'] == report[role]['events']
        for i, enabled in enumerate(trial['policy']):
            prior = [v for v in rows if v['i'] < i]
            assert enabled == C.practice(prior, role == 'both')['policy'][i]
    assert report['both']['policy'][14:16] == [[1, 2], [1]]
    assert report['now']['policy'] == [[1, 2]]*24
    for label, result in report['results'].items():
        assert C.bound(result) == report['counts'][label]


def test_unobserved_suffix_is_not_a_loss():
    rows = [dict(score=i, mismatch=[0, i, 10] if i < 3 else None) for i in range(4)]
    assert C.bound(rows)['median'] == [1.5, None]
    rows[1]['mismatch'] = rows[2]['mismatch'] = None
    assert C.bound(rows)['median'] == [1.5, 2.5]


def test_new_approach_rank_ignores_missing_views():
    a = dict(distance=1., slope=0., paid=False)
    b = dict(distance=2., slope=1., paid=True)
    group = [dict(next=[a, b]), dict(next=[dict(a, distance=None), b])]
    assert T.stats(group)['net'] == dict(distance=-1, slope=2)
    assert T.stats(group)['wins'] == 2
    f = T.ROOT/'summary.json'
    if f.exists():
        report = _read(f)
        assert report['protocol'] == _hash(T.PLAN)
        assert len(report['rows']) == 24
        selected = [r for r in report['rows'] if r.get('same') and r.get('common')]
        assert T.stats(selected) == report['report']['same_common']
