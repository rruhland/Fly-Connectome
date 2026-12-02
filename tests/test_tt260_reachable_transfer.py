from scripts.experimental import tt260_reachable_transfer as t


def test_corrected_qualified_opponent_and_sealed_fresh_measured_roster():
    p=t.checked()
    t.identity()
    assert p['opponent']['atlas']==t.CORRECTED
    cards=p['assessment']
    assert len({c['id'] for c in cards})==t.N
    assert not {c['id'] for c in cards}&set(p['excluded'])
    assert len({c[k] for c in cards for k in ('seed','reply_seed')})==2*t.N
    assert len({tuple(v for k,v in s.items() if k!='id') for s in p['shots']})==t.N
    assert p['eligible']>=t.N and p['cap']==240


def test_exact_full_reuse_table_reconstructs_at_both_ages():
    banks,uses=t.states()
    p=t._read(t.PLAN)
    assert banks['age0']!=banks['age216'] and uses['age0']!=uses['age216']
    for age in t.AGES:
        assert p['status'][age]['bank']==banks[age]
        assert p['status'][age]['cache_digest']==t.digest_json(uses[age])
        assert p['status'][age]['cache_size']==len(uses[age])


def test_shared_opening_conversion_and_new_subsequent_offer_are_not_conflated():
    def offer(leg, paid, x):
        return dict(leg=leg, near_landed=paid, near_bounce=[x,0.], far_contact=[0.,0.],
                    receive_line=[x,-1.1])
    def row(own, offered, duration):
        return dict(placements=dict(delivered=offered),score=dict(learner=own,opponent=len(offered)),
                    tt243=dict(native_game_s=duration))
    before=row(0,[offer(0,False,.15)],2.345)
    after=row(1,[offer(0,True,.15),offer(1,False,.32)],4.567)
    p=t.compare(dict(id=2),before,after)
    assert p['duration']==[2.345,4.567]
    assert p['exact_offers'][0]['leg']==0
    assert p['exact_offers'][0]['paid']==[False,True] and p['exact_offers'][0]['answered']==[False,True]
    assert len(p['exact_offers'])==1


def test_different_native_ball_is_never_reported_as_a_matched_rescue():
    a=dict(leg=0,near_landed=False,near_bounce=[.012,0.],far_contact=[0.,0.],receive_line=[.1,-1.1])
    b=dict(a,near_landed=True,receive_line=[.11,-1.1])
    assert t.fingerprint(a)!=t.fingerprint(b)
