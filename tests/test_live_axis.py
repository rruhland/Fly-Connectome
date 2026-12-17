from scripts.continual import live_axis_score as check


def test_openings_and_writes():
    d = check._read(check.ROOT/'results.json')
    assert all(check.digest(k)==v for k,v in d['pins'].items())
    games = [check._read(check.ROOT/f'live-{i}.json.gz')['games'] for i in range(4)]
    for i,g in enumerate(games):
        assert check.evidence(g,i<2)==d['revision'][i]
        if i<2:
            assert check.stages(g,games[i+2])==d['paired'][i]
    assert check.previous.assess(d['paired'])==d['passed']
