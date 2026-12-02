from scripts.experimental import tt296_online_retention as t
from scripts.experimental import tt296_online_report as report
from scripts.experimental.tt296_verified_session import stable_event_encoding
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_factual_prefix_uses_shared_actual_tt287_entrance_and_eight_fixed_games():
    p=t.checked(); y=_read(t.FIFO); source=_read(t.previous.FIFO)
    assert p['entrance']==source['rows'][0]['memory']['before']
    assert p['starts']==8 and p['practice']==source['cards'][:8]
    assert y['rows'][-1]['memory']['after']==source['rows'][7]['memory']['after']
    assert (y['serial'],y['gained'])==(p['entry_serial']+8,300)
    assert len(p['assessment'])==8 and len(p['analysis_roles'])==3


def test_online_slot_logic_exactly_reimplements_the_existing_t239_rule():
    source,age,_=t.previous.earlier.read_motion(t.previous.STREAM)
    trace=t.Controller(source[:768])
    for row in source[768:]:
        trace.offer(row)
    p=_read(t.previous.ROOT/'bank-selections.json')['record']['coverage']
    assert trace.core.indices().tolist()==p['indices']
    assert len(trace.logical_bank())==768 and len(trace.rows)==768
    assert trace.protocol_state()['next']==1552


def test_commission_validator_preserves_physics_while_canonicalizing_vector_encoding():
    receipt=_read(t.ROOT/'commissioning.json')
    assert receipt['controls']==836 and receipt['native_events_equal'] and receipt['native_placements_equal']
    x={'events':[{'location':(1.,2.,3.),'kind':'contact'}]}
    assert stable_event_encoding(x)['events']==[{'location':[1.,2.,3.],'kind':'contact'}]
    assert isinstance(x['events'][0]['location'],tuple)
    actual=_read(t.ROOT/'commissioning-canonical-row.json.gz')
    factual=_read(t.previous.FIFO)['rows'][0]
    prefix=t.t.matched_fork(0,stable_event_encoding(factual),stable_event_encoding(actual))
    assert prefix['first_changed_control'] is None and len(set(prefix['event_hashes']))==1
    assert prefix['own_frozen_live']==[7,7] and len(prefix['exact_arrivals'])==8


def test_every_actual_online_offer_and_retained_slot_reconstructs_complete_training():
    p=t.checked(); d=_read(t.LIVE); b=_read(t.BR)
    ctrl=t.Controller(t.load_rows(t.SOURCE))
    state=p['entrance']
    for i,row in enumerate(d['rows'],1):
        state=t.after_point(row,ctrl,p['entry_serial']+i,state)
    assert b['state']==state and ctrl.protocol_state()==b['slot_state']
    assert (b['actual_starts'],b['offer_count'],b['retained_online'])==(8,197,165)
    assert all(t.identical(a,c) for a,c in zip(ctrl.logical_bank(),t.load_rows(t.LIVE),strict=True))
    assert sum(r['score']['learner'] for r in d['rows'])==39


def test_full_held_result_counts_blanks_and_no_claimed_identical_ball_changes():
    p=t.checked(); d=report.assay(p); stored=_read(report.RESULT)
    assert stored['protocol']==_hash(t.PLAN) and all(len(w['rows'])==8 for w in d.values())
    assert [stored['held'][k]['median'] for k in ('entry','fifo','coverage')]==[3.5,8.5,5.5]
    for role,counts in [('entry',(31,1)),('fifo',(83,4)),('coverage',(95,3))]:
        s=stored['held'][role]; law=s['delivery']
        assert s['zeros']==2 and law['far_failure_after_legal_feed']==0
        assert (law['actual'],law['no_legal_feed'])==counts
    pair=stored['comparisons']['coverage_vs_fifo']
    assert pair['actual_matched_pay']['all']=={'1_to_1':9,'0_to_0':1}
    assert pair['minus_largest_absolute']['summary']['sum']==-26
    signed=pair['first_shared_paid_but_different_native_departure_by_start']
    assert len(signed)==6 and not any(x['exact_following_offer'] for x in signed)
    assert {x['id'] for x in signed}=={6856,9432,5238,11749,12629,9035}
    witness=_read(report.VERIFY)
    assert witness['results']==_hash(report.RESULT) and not witness['exact_pay_changes']
    assert list(witness['cad'])==['fifo-11749','coverage-11749']
    clearance=[r['native']['clearance'] for r in witness['cad'].values()]
    assert sum(r['samples'] for r in clearance)==24379 and not any(r['penetration_samples'] for r in clearance)
