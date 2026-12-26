from scripts.continual import aligned_play_score as score


def test_archived_gain_and_matched_prefixes():
    data = score.fresh._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in data['pins'].items())
    assert score.contrast(data['rows'])==data['stats']['all']
    for panel in score.PANELS:
        original = score.fresh._read(score.PANELS[panel][1])['games'][:score.N]
        active = score.fresh._read(score.ROOT/str(panel)/'live-0.json.gz')['games']
        rows = [r for r in data['rows'] if r['panel']==panel]
        assert score.contrast(rows)==data['stats'][str(panel)]
        assert len(rows)==12
        for a,b,r in zip(original,active,rows,strict=True):
            assert [a['returns'],b['returns']]==r['scores']
            assert a['requests'][0]['history']==r['before'][0]==b['requests'][0]['history']
            assert a['requests'][0]['revision']['gain']==b['requests'][0]['revision']['gain']
            assert sum(s['revision']['aligned'] for s in b['requests'])==int('leg' in r)
            if 'leg' in r:
                p,q = a['points'][0],b['points'][0]
                t = r['tick']
                assert p['obs'][:t+1]==q['obs'][:t+1]
                assert p['actions'][:t]==q['actions'][:t] and p['actions'][t]!=q['actions'][t]
                assert r['paid'][0]==r['paid'][1]
            else:
                assert r['delta']==0
            if r['delta']:
                delay = min(a['returns'],b['returns'])-r['leg']
                assert delay==r['first_award_delay'] and delay>=1
                assert (delay==1)==(r['next'][0]!=r['next'][1])
