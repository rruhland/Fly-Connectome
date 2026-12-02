from scripts.experimental import tt296_online_retention as t
from scripts.experimental.tt296_verified_session import stable_event_encoding
from scripts.experimental.tt4_transfer_trial import _read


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
