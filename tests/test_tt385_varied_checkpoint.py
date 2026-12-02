from scripts.experimental import tt385_varied_checkpoint as t
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_before_candidate_choice_is_exact_completed_upper_varied_checkpoint():
    p=t.seal();b=_read(t.HIGH);k=_read(t.ORDINARY)
    assert p['selected_before_candidate_outputs'] and p['candidate']==str(t.h.tape('live'))
    assert len(b['rows'])==len(k['rows'])==6
    assert b['cards']==k['cards'] and b['carry_sha256']==k['carry_sha256']
    assert set(p['identical_prior_practice_raw_ids']).isdisjoint(c['id'] for c in p['benchmark'])
    assert p['pins'][str(t.HIGH)]==_hash(t.HIGH)


def test_complete_full_comparisons_and_actual_matched_shots():
    d=_read(t.ROOT/'results.json')
    assert d['protocol']==_hash(t.PLAN)
    mixed=d['full']['mixed'];stock=d['full']['ordinary']
    assert mixed['cohorts']['high_varied_trained']['total']==[41,47]
    assert stock['cohorts']['high_varied_trained']['total']==[64,70]
    assert mixed['cohorts']['high_varied_trained']['median']==4.
    assert mixed['per_release_comparison']['actual_equal_offer_grades']=={'11':10,'00':1}
    assert stock['per_release_comparison']['actual_equal_offer_grades']=={'11':12}
    assert mixed['per_release_comparison']['without_largest_effect']==7
    assert stock['per_release_comparison']['without_largest_effect']==-14
    for law in (mixed,stock):
        assert not law['per_release_comparison']['same_ball_new_powered']
        for r in law['cohorts'].values():
            assert r['all']['far_failure_on_legal_feed']==1
            assert all(x['native_end']['physical_terminal']=='point' for x in r['rows'])
