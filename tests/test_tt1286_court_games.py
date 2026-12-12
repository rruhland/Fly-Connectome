from pathlib import Path
from scripts.experimental import tt1287_court_audit as audit
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_competing_targets_and_native_credit():
    pilot = audit.pilot
    s = _read(pilot.ROOT/'summary.json')
    w = _read(pilot.ROOT/'switch.json')
    assert s['protocol']==w['protocol']==_hash(pilot.PLAN)
    assert w['steps']==4850 and w['contacts']==91
    p = _read(pilot.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    state = p['start']
    games = []
    for i,h in enumerate(_read(pilot.ROOT/'prior.json')['files']):
        f = pilot.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        game = _read(f)
        assert game['start']==state and game['complete']
        assert pilot.N.G.S.match.verify_stream(game,p['deck'],i)==game['returns']
        assert pilot.N.opening(game)==pilot.N.opening(_read(pilot.N.L.ROOT/f.name))
        pilot.S.check_game(game)
        for pt in game['points']:
            for d in pt['placements']['delivered'][1:]:
                family = pilot.S.family(pt['card'],d['leg'])
                if family!='original':
                    assert pilot.S.low.kind(d['target'])==family
        state = game['end']
        games.append(game)
    assert s['stats']['scores']==[g['returns'] for g in games]
    assert s['switches']==audit.census.change.summarize(audit.census.change.records(games))
    assert s['switches']['multiple']==[11,21]


def test_contact_and_census():
    s = _read(audit.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    f = audit.ROOT/'replies.json.gz'
    assert s['receipts']==_hash(f)
    rows = _read(f)
    assert len(rows)==s['delivery']['legal_arm_returns']==34
    assert not s['delivery']['blocked']
    assert s['panel']['sectors']==audit.census.sector_report(rows)
    assert sum(bool(r['touch']) for r in rows)==33
    assert sum(r['paid'] for r in rows)==22
    assert s['pace']['after_bounce_150']['legal']==0
    assert s['pace']['after_bounce_150']['n']==3
    assert s['panel']['sectors']['low_95']['touches_in_sector']==0
