from scripts.experimental import tt294_earned_retention as t
from scripts.experimental.tt294_retention_report import source_probes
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
