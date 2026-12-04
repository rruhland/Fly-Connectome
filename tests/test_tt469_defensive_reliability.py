from scripts.experimental import tt469_defensive_reliability as t


def test_preassigned_blocks_stay_distinct_from_both_prior_opponent_tests():
    p=t.seal();r=[t._read(t.T464/'protocol.json'),t._read(t.T464/'reserve'/'protocol.json')]
    assert sum(p['block_sizes'])==len(p['assessment'])==512
    assert p['minimum_arm_returns']==400 and p['threshold']==.99
    for q in r:
        assert not ({x['id'] for x in q['assessment']}&{x['id'] for x in p['assessment']})
        fields=('seed','reply_seed')
        assert not ({x[k] for x in q['assessment'] for k in fields}&{x[k] for x in p['assessment'] for k in fields})
        def fingerprints(doc):return {t.digest_json({k:v for k,v in x.items() if k!='id'}) for x in doc['shots'].values()}
        assert not (fingerprints(p)&fingerprints(q))


def test_strict_paired_comparison_keeps_only_identical_native_legal_arm_prefixes():
    u=t._read(t.commissioning.OUT);r=next(r for r in u['rows'] if r['id']==10388)
    _,cases=t.commissioning.earlier.seal();c=next(z for z in cases if z['id']==10388)
    left=dict(id=10388,exposure='lateral',point=dict(events=c['actual_events'],actions=c['u']))
    right=dict(id=10388,exposure='lateral',point=dict(events=r['new']['events'],actions=c['u']))
    x=t.exact_opportunities([left],[right]);assert len(x)==1 and not x[0]['tt463'] and x[0]['tt467']
    other=dict(right,point=dict(right['point'],actions=[[.25]+c['u'][0][1:],*c['u'][1:]]))
    assert t.exact_opportunities([left],[other])==[]
