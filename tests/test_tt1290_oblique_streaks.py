"""Check the optical prerequisite, paired launches, memory and physical receipts."""
from pathlib import Path

from scripts.experimental import tt1290_oblique_streaks as F, tt1291_oblique_witness as A
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_live_and_optical_gate_and_measured_novelty():
    with F.course():
        p = F.T.checked()
        assert F.T.N==6 and F.T.VIEWS==('oblique','common134')
    assert p['prior_check']==F.gate()
    assert F.PLAYERS['common134'] is F.T.shared.api.CameraPlayer
    assert F.PLAYERS['oblique'] is F.optics.CameraPlayer
    assert issubclass(F.PLAYERS['oblique'],F.PLAYERS['common134'])
    assert F.PLAYERS['oblique'].step is F.PLAYERS['common134'].step
    assert F.PLAYERS['oblique'].begin is not F.PLAYERS['common134'].begin
    hands = p['deck']['assessment']
    assert [v['exposure'] for v in hands]==['compact','lateral']*3
    hashes = set(p['deck']['fingerprints'].values())
    assert len(hashes)==22
    sources = _read(F.ROOT/'sources.json.gz')
    for f in (F.T.PLAN,F.T.allocator.PLAN,F.T.race.PLAN,F.T.C.source.PLAN,F.LATEST):
        assert sources[str(f)]==_hash(f)
        assert hashes.isdisjoint(_read(f)['deck']['fingerprints'].values())
    assert not F.T.stop([0,0,0])
    assert F.T.stop([0,0,0,100])
    assert F.T.stop([1,2,1,2])
    assert not F.T.stop([0,0,4,4])


def test_carried_memory_replay_and_hardware():
    summary = _read(A.ROOT/'summary.json')
    assert summary['protocol']==_hash(F.PLAN)
    assert all(_hash(Path(f))==h for f,h in summary['pins'].items())
    with A.course():
        starts = [_read(F.ROOT/f'{r}-start.json') for r in F.PLAYERS]
        assert starts[0]==starts[1]
        assert starts[0]['table']==_read(F.T.shared.api.so101_online.DEFAULT)
        assert starts[0]['prior'][0]==_hash(F.T.J.FIT)
        for role in F.PLAYERS:
            games = F.T.completed(role)
            data = A.W.summarize(role)
            assert data==summary['results'][role]
            assert len(games)==(4 if data['stopped'] else 6)
            assert sum(g['cpu'] for g in games)==summary['cpu'][role]
            best = data['scores'].index(max(data['scores']))
            row = data['games'][best]
            assert row['cad']['minimum_m']>0 and row['cad']['blade_assembly_m']>0
            assert row['cad']['samples']>7*row['controls']
            assert all(g['points'][-1]['reason']=='arm_fault' for g in games)
    assert A.compare(summary['results'])==summary['comparison']


def test_unpaired_assignments_do_not_affect_comparison():
    def record(scores):
        return dict(scores=scores,stopped=F.T.stop(scores),
                    games=[dict(assignment=i,opening=str(i),answered=s) for i,s in enumerate(scores)])
    result = A.compare(dict(oblique=record([0,3,1,5,0,0]),common134=record([0,0,1,1])))
    assert result['n']==4 and result['advance']
    assert result['paired']['oblique']==dict(scores=[0,3,1,5],total=9,median=2,zeros=1,answered=9)
