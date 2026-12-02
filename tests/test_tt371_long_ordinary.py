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


def test_complete_carried_accumulation_and_independent_terminal_pairing():
    practice=_read(experiment.ROOT/'practice-results.json')
    assessed=_read(experiment.ROOT/'results.json')
    assert practice['actual_points']==24 and practice['all']['endings']=={'point':24}
    assert practice['retention']['total_new_earned']==754
    assert practice['retention']['retained_entrance_exact']==14
    assert practice['midpoint']['retention']['retained_entrance_exact']==266
    assert practice['all']['native_counts']['eligible_far_failures']==1
    assert assessed['held']['fresh-final']['total']==[40,47]
    assert assessed['held']['reuse-final']['total']==[70,78]
    q=assessed['paired']['fresh-six_to_fresh-final']
    assert q['strict_exact_paid_transition']=={'11':7,'00':2}
    assert not q['exact_gain'] and not q['exact_loss']
    assert not assessed['promotion']['passed']
