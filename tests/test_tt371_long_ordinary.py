from scripts.experimental import tt371_long_ordinary as experiment
from scripts.experimental import tt371_long_report as report
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_continuous_fixed_course_and_new_fresh_roster_are_disjoint():
    p=experiment.seal()
    all_ids, all_seeds=set(),set()
    for group in ('practice','fresh','reuse'):
        placed=p['decks'][group]['assessment']
        assert len(placed)== (24 if group=='practice' else 8)
        for c in placed:
            assert c['id'] not in all_ids
            if group!='reuse':assert c['id']%16==4
            all_ids.add(c['id'])
            for key in ('seed','reply_seed'):
                assert c[key] not in all_seeds
                all_seeds.add(c[key])
        assert _read(experiment.subplan(group))['protocol_sha256']==_hash(experiment.PLAN)
    assert len(p['assignments']['rotated_fingerprints'])==32
    assert len(set(p['assignments']['rotated_fingerprints'].values()))==32


def test_typical_improvement_and_match_preservation_are_both_needed():
    a=dict(median=4.,five_or_more=4);b=dict(median=6.,five_or_more=5)
    match=dict(score_delta=dict(better=5,worse=2),total_delta_without_largest_absolute_pair=2,exact_loss=[])
    assert report.promotion(a,b,match)['passed']
    assert not report.promotion(a,b,dict(match,total_delta_without_largest_absolute_pair=0))['passed']
    assert not report.promotion(a,b,dict(match,exact_loss=[dict(id=4)]))['passed']
    assert not report.promotion(a,dict(b,median=4.),match)['passed']
