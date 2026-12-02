from scripts.experimental import tt294_earned_retention as t
from scripts.experimental.tt294_retention_report import source_probes, RESULT, NATIVE
from scripts.experimental.tt4_transfer_trial import _read
from scripts.experimental.tt49_cumulative_memory import load_rows


def test_same_factual_fifo_history_is_rebuilt_without_physical_or_hidden_teacher():
    h=_read(t.HISTORY)
    rows,age,start=t.earlier.read_motion(t.STREAM)
    assert len(rows)==1552 and h['verified_fifo_boundaries']==29
    assert (start,h['end_serial'],h['replacements'])==(597,626,784)
    assert [(r['changed_rows'],r['overlap']) for r in h['segments']]==[(306,462),(478,290)]
    tapes=[_read(r)['rows'] for r in (t.tt287.LIVE,t.tt291.LIVE)]
    writes=t.earlier.verify_stream(rows,age,{'rows':tapes[0]+tapes[1]},start,load_rows(t.FIFO))
    assert sum(writes[:8])==306 and sum(writes[8:])==478


def test_capacity_and_single_random_sample_match_actual_cohort_exactly():
    g=_read(t.ROOT/'bank-selections.json')['record']
    a,b=g['coverage'],g['age_random']
    assert len(a['indices'])==len(b['indices'])==768
    assert a['exact_age_counts']==b['exact_age_counts']
    assert a['indices']!=b['indices']
    assert a['phase_counts']==b['phase_counts']==[347,192,229]
    assert a['distinct_paid_groups']<b['distinct_paid_groups']
    assert g['fifo']['phase_counts']==[0,290,478]


def test_fresh_held_assignment_excludes_the_turnover_and_probe_panels():
    p=t.checked(); fresh=p['assessment']; old=t.tt291.checked()['assessment']
    assert len({r['id'] for r in fresh})==len(p['fingerprints'])==len(set(p['fingerprints']))==8
    assert len({r[k] for r in fresh for k in ('seed','reply_seed')})==16
    assert not {r['id'] for r in fresh}&({r['id'] for r in old}|set(t.CASES))
    assert all('atlas_stratum' not in r for r in fresh)


def test_actual_core_fault_rescued_by_distinct_origin_but_known_wing_preserved():
    d=source_probes(); core=d['11352']; wing=d['10756']
    assert core['mid']['first_paid'] and not core['fifo']['first_paid'] and core['fifo']['touched']
    assert core['coverage']['answered'] and core['age_random']['answered']
    assert core['coverage']['native_outgoing_mps']!=core['age_random']['native_outgoing_mps']
    assert any(not a['already_in_factual_fifo'] for a in core['coverage']['chosen_memory_roots'])
    assert any(a['tag']==['live',609,2] and a['already_in_factual_fifo'] for a in core['age_random']['chosen_memory_roots'])
    assert all(r['answered'] for r in wing.values())


def test_fully_blind_eight_actual_matched_wing_gain_and_zero_penetration():
    a=_read(RESULT); group=a['held']
    assert [(m['total'],m['median']) for m in group.values()]==[(27,3.5),(109,9.0),(36,3.5)]
    assert all(len(r['own'])==8 and r['delivery']['far_failure_after_legal_feed']==0 for r in group.values())
    for k,n in (('coverage_vs_fifo',61),('coverage_vs_age_random',47)):
        s=a['comparisons'][k]
        assert s['minus_largest_absolute']['summary']['sum']==n
        assert s['actual_matched_pay']['all']['0_to_1']==1
        assert not s['actual_matched_pay']['all'].get('1_to_0',0)
    b=_read(NATIVE)
    assert b['earliest_new_factual_match']['id']==15034
    assert len(b['replayed'])==5
    assert all(v['native']['clearance']['samples']>0 and v['native']['clearance']['penetration_samples']==0
               for v in b['replayed'].values())
