from scripts.continual import wide_games as run, wide_games_score as score


def test_fresh_complete_games_and_replays():
    for k in (0,1):
        d = score.report(k)
        assert d==run._read(run.Deck(k).root/'results.json')
        assert d['passed'] and d['openings']==[1,0]
        assert d['direct']==[2-k,0]
        assert sum(r['net'] for r in d['records'])==2-k
        assert sum(r['delta'] for r in d['records'])==4-2*k
        assert d['panels']['wide']['outcomes']['arm_fault']==16


def test_separate_reserves_and_playable_openings():
    a,b = [run._read(run.Deck(k).DECK)['deck'] for k in (0,1)]
    assert set(a['fingerprints']).isdisjoint(b['fingerprints'])
    assert set(a['fingerprints'].values()).isdisjoint(b['fingerprints'].values())
    for k,deck in enumerate((a,b)):
        d = run._read(run.Deck(k).root/'results.json')
        assert all(str(row['launch']) in deck['fingerprints'] for row in d['records'])
