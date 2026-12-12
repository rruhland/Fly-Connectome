from pathlib import Path

from scripts.experimental import tt1170_shared_streaks as trial
from scripts.experimental import tt1171_shared_witness as audit
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_first_four_only_determine_stop():
    assert not trial.stop([0, 0, 0])
    assert trial.stop([0, 1, 1, 0])
    assert trial.stop([0, 0, 0, 10, 100, 100, 100, 100])
    assert not trial.stop([0, 5, 4, 2])
    assert not trial.stop([0, 0, 4, 4, 0, 0, 0, 0])


def test_shared_mount_deck_and_initial_state():
    plan = trial.checked()
    assert plan['seed'] == 11701212
    hashes = set(plan['deck']['fingerprints'].values())
    assert len(hashes) == 24
    for source in (trial.allocator.PLAN, trial.race.PLAN, trial.C.source.PLAN):
        assert hashes.isdisjoint(_read(source)['deck']['fingerprints'].values())
    files = set(Path(k) for k in _read(trial.ROOT/'sources.json.gz'))
    # TT562 augments the TT1126 registry with its earlier stock trials.
    for d in trial.ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        files.update(d.glob('**/fresh-*-stock.json.gz'))
    assert len(files) == plan['allocator_files']
    start = _read(trial.ROOT/'wrist-start.json')
    assert start == _read(trial.ROOT/'hybrid-start.json')
    assert start['table'] == _read(trial.shared.api.so101_online.DEFAULT)
    assert start['prior'][0] == _hash(trial.J.FIT)
    assert _read(trial.J.FIT)['count'] == 102


def test_shared_streak_replay_receipts_and_grasp():
    result = _read(audit.ROOT/'summary.json')
    assert result['protocol'] == _hash(trial.PLAN)
    assert all(_hash(Path(f)) == h for f, h in result['pins'].items())
    for view in trial.VIEWS:
        checked = audit.summarize(view)
        assert checked == result['results'][view]
        assert len(checked['scores']) == (4 if checked['stopped'] else 8)
        best = checked['scores'].index(max(checked['scores']))
        record = checked['games'][best]
        assert record['cad']['blade_assembly_m'] > 0
        assert record['cad']['minimum_m'] > 0
        assert record['cad']['samples'] > 7*record['controls']
    wrist, pair = (result['results'][k] for k in trial.VIEWS)
    assert result['paired'] == 4
    assert wrist['scores'] == [0, 1, 1, 0] and wrist['stopped']
    assert pair['scores'][:4] == [0, 5, 4, 2] and not pair['stopped']
    assert all(a['opening'] == b['opening'] for a, b in zip(wrist['games'], pair['games']))
