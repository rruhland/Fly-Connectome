from scripts.experimental.tt300_height_rank_trial import SOURCE, first_receipt, revised


def test_high_proxy_variant_alters_only_one_post_bounce_sample_predicate():
    before=SOURCE.read_text().splitlines()
    after=revised(SOURCE.read_text()).splitlines()
    lines=[(a,b) for a,b in zip(before,after,strict=True) if a!=b]
    assert len(lines)==1
    old,new=lines[0]
    assert 'bounces==1' in old
    assert new==old.replace('p[2]<top+.42','p[2]<std::max(top+.42,goal[2]+.08)')


def test_opening_no_legal_feed_is_not_far_delivery_failure():
    r=dict(observations=[],placements={'requested':[],'delivered':[]},events=[{'kind':'point','time':.2}],reason='out')
    q=first_receipt(r)
    assert not q['eligible_legal_feed'] and not q['legal_delivery']
    assert q['high_native_trials']==dict(calls=0,verified=0,legal_bounces=0,cell_certificates=0)
