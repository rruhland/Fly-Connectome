"""Verify historical split, public trigger, attainable rates and independent reissue."""
from pathlib import Path
import numpy as np

from scripts.experimental import tt1243_early_game as game
from scripts.experimental.tt4_transfer_trial import _read, _hash
from scripts.experimental.tt19_view_full_game import digest_json

rate=game.rate
live=rate.live
early=rate.early


def test_forecast_fit_excludes_alerted_launch_and_stops_at_public_packet():
    report=_read(game.WEIGHTS)
    train=[r for r in report['rows'] if early.name(r)=='train']
    checked=[r for r in report['rows'] if early.name(r)!='train']
    assert len(train)==57 and len(checked)==50
    assert not {r['launch'] for r in train}.intersection(r['launch'] for r in checked)
    assert not any(r['launch']==8349 and r['leg']==1 for r in report['rows'])
    for k in ('wins','all'):
        np.testing.assert_allclose(early.fit(train,k=='wins'),report['weights'][k])
    for r in checked:
        pt=_read(Path(r['file']))['points'][r['point']]
        h=pt['windows'][r['leg']]['ticks']
        assert early.onset(h)==r['j']
        if r['j'] is not None:
            assert early.onset(h[:r['j']+1])==r['j']
            y=r['base']+r['key']@np.array(report['weights']['all'])
            np.testing.assert_allclose(y,r['all'])
            assert not r['paid'] or np.linalg.norm(y)<=report['threshold']


def test_all_earlier_alarms_had_original_faults_and_signed_reissues():
    summary=_read(live.ROOT/'summary.json')
    selected=_read(live.PLAN)['selected']
    assert [r['i'] for r in summary['rows'] if r['active']]==selected
    assert len(selected)==7 and not summary['advance']
    assert sum(r['legal'][0] for r in summary['rows'])==26
    for r in summary['rows']:
        if r['active']:
            f=live.ROOT/f"case-{r['i']:03}.json.gz"
            assert _hash(f)==r['digest'] and not any(r['legal'])
            data=_read(f)
            assert data['protocol']==summary['protocol']
            assert all(digest_json(v['tape'])==v['commands'] for v in data['results'])
        else:
            assert len(set(r['legal']))==1


def test_achievable_rates_and_single_verified_save():
    s=_read(rate.ROOT/'summary.json')
    assert {r['i'] for r in s['rows']}==set(_read(live.PLAN)['selected'])
    assert [r['launch'] for r in s['rows'] if r['legal'][-1]]==[15284]
    assert np.sum([r['touch'] for r in s['rows']],axis=0).tolist()==[0,0,2,1,2]
    for r in s['rows']:
        f=rate.ROOT/f"case-{r['i']:03}.json.gz"
        assert _hash(f)==r['digest']
        case=_read(f)
        for checks,result in zip(case['checks'],case['results'],strict=True):
            assert np.max(np.abs(checks['rates']))<=.8000001
            assert np.max(np.abs(result['tape']))<=.8000001
            assert result['commands']==digest_json(result['tape'])
            offset=early.P.intercept(early.P.model.Arm(),result['observed'])
            np.testing.assert_allclose(offset,result['error'])


def test_complete_game_independent_witness_and_changed_tape():
    p=game.check()
    game_data=_read(game.GAME)
    witness=_read(game.ROOT/'summary.json')
    assert witness['game']==_hash(game.GAME)
    assert witness['first']==game.T.first(game.INDEX,(_read(game.BASE),game_data))
    assert witness['first']['matched'] and witness['first']['paid']==[False,True]
    assert witness['first']['step']==11
    assert (witness['steps'],witness['contacts'],witness['old'],witness['new'])==(345,6,1,2)
    assert [d['active'] for d in witness['decisions']]==[True,False]
    for point,record in zip(game_data['points'],witness['points'],strict=True):
        assert digest_json(point['events'])==record['events']
        assert digest_json(point['placements'])==record['placements']
    i=p['matched']
    r=_read(game.WEIGHTS)['rows'][i]
    pt=game_data['points'][r['point']]
    tick=pt['windows'][r['leg']]['t']+r['j']
    case=_read(rate.ROOT/f'case-{i:03}.json.gz')
    assert pt['actions'][tick:tick+10]==case['results'][-1]['tape']


def test_archived_source_hashes():
    for mod in (early,live,rate,game):
        p=_read(mod.PLAN)
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
        assert _read(mod.ROOT/'summary.json')['protocol']==_hash(mod.PLAN)
