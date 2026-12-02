from unittest.mock import patch

from scripts.experimental import tt381_joint_height_opponent as t
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_independent_held_roster_and_fixed_ordered_native_precedents():
    p=t.seal(); cards=p['full_active']['assessment']
    assert len(cards)==t.N==8
    assert len({c['id'] for c in cards})==8
    assert all(c['id']%16==9 for c in cards)
    assert not {c['id'] for c in cards}&{x['id'] for x in p['causal_commission']}
    assert sum(x['prefix'] is None for x in p['causal_commission'])==1


def test_composition_uses_original_menus_and_opening_for_every_mode():
    card=t.seal()['full_active']['assessment'][0]
    for role in t.ROLES:
        assert t.portfolio(card,0,role)==t.BASE(card,0)
    for j in range(1,9):
        assert t.portfolio(card,j,'ordinary')==t.BASE(card,j)
        assert t.portfolio(card,j,'lower')==t.low.proposals(card,j)
        with patch.object(t.h,'enabled',lambda *args:True):
            assert t.portfolio(card,j,'upper')==t.h.portfolio('mixed',card,j)
        assert t.portfolio(card,j,'lower')[3:]==t.BASE(card,j)[3:]
        assert t.portfolio(card,j,'upper')[3:]==t.BASE(card,j)[3:]
    a=[t.draw(card,j) for j in range(200)]
    assert a==[t.draw(card,j) for j in range(200)] and a[0]=='ordinary' and set(a)==set(t.ROLES)


def test_the_original_certified_physical_height_variants_replay_exactly():
    d=_read(t.ROOT/'commission.json')
    assert d['protocol']==_hash(t.PLAN) and d['advance'] and d['complete']
    assert len(d['earlier_verified_receipts_retained'])==4
    assert all(v['match'] for v in d['earlier_verified_receipts_retained'])
    assert d['counts']['lower']['confirmed_full_lower']==3
    assert d['counts']['upper']['confirmed_timed_upper']==4
    for v in d['counts'].values():
        assert v['assigned']==6 and v['no_valid_prior_feed']==1 and v['eligible_far_failure']==0


def test_complete_active_games_include_strict_and_censored_coexistence():
    d=_read(t.ROOT/'results.json')
    assert d['protocol']==_hash(t.PLAN) and d['physically_demonstrated_coexistence']
    assert d['full_active']['ordinary']['total']==[55,61]
    assert d['full_active']['mixed']['total']==[26,32]
    assert d['full_active']['mixed']['strict_coexisting']==[11913]
    assert d['full_active']['mixed']['physical_path_or_contact_coexisting']==[11913,4361]
    assert all(q['exact_opening_received_and_result'] for q in d['pairs'])
    assert sum(not q['opening_existed'] for q in d['pairs'])==2


def test_single_command_benchmark_verifies_completed_native_checkpoint_without_replaying(tmp_path):
    from shutil import copyfile
    from scripts.experimental import tt381_play
    p=tmp_path/'mixed.json.gz'
    copyfile(t.ROOT/'mixed.json.gz',p);copyfile(t.G.weights(t.ROOT/'mixed.json.gz'),t.G.weights(p))
    d=tt381_play.play(t.SOURCE,p,'mixed')
    assert d['total']==[26,32] and d['strict_coexisting']==[11913]
    assert d['tape_sha256']==_hash(t.ROOT/'mixed.json.gz')
