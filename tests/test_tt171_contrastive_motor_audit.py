from scripts.experimental import tt171_contrastive_motor_audit as t


def test_first_real_command_difference_has_no_posthoc_alignment():
    assert t.first_delta([[0, .4],[.15, -.1],[.4, .1]], [[0, .4],[.15, -.1],[.2, .1]]) == 2
    assert t.first_delta([[0, .4],[.15, -.1]], [[0, .4],[.15, -.1],[.2, .1]]) is None


def test_audit_deduplicates_independent_physical_incomings_and_release_holdout():
    d,_=t.read(t.OUT)
    assert len({g['fingerprint'] for g in d['groups']})==d['counts']['mixed']
    for g in d['groups']:
        assert {r['paid'] for r in g['archive_members']}=={True,False}
        assert g['best'] is None or g['best']['admission']=='exact causal action prefix'
    k=d['next_gate']
    assert set(k['holdout_ids']).isdisjoint(k['train_ids'])
    assert k['enough_for_causal_readout']==(d['counts']['practical_distinct_release_count']>=k['minimum_releases'])
