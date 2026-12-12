from copy import deepcopy
import pytest
from scripts.experimental import tt806_resume as Q
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_dropped_camera_is_an_actual_fault_with_no_fabricated_update():
    z = _read(Q.D.ROOT/'TT775-07.json.gz')
    assert z['returns']==38 and z['points'][-1]['events'][-1]['reason']=='second_bounce'
    c = z['points'][-1]['credit'][-1]
    assert c['eligibility'] is None and not c['legal']
    assert z['trace'][-1]['clock'] is None and z['trace'][-1]['digest']==Q.C.digest_json(z['end'])
    g = Q.accounting(z)
    assert g['points'][-1]['credit'][-1]['eligibility']==Q.ABSENT
    assert c['eligibility'] is None
    f = deepcopy(z['points'][-1]['windows'][-1])
    f['ticks'][10]['x'] = f['ticks'][0]['x']
    with pytest.raises(AssertionError):
        Q.accounting(dict(points=[dict(windows=[f],credit=[c])]))


def test_intercept_games_complete_and_earned():
    d = Q.D
    s = _read(d.ROOT/'summary.json')
    a = _read(d.ROOT/'fallback.json')
    assert a['protocol']==s['protocol']==_hash(d.PLAN)
    assert a['report']==_hash(d.ROOT/'summary.json') and a['verifier']==_hash(d.Path(Q.__file__))
    assert len(s['pooled']['all']['scores'])==72
    assert s['net']==sum(v['net'] for v in s['results'].values())
    assert all(v['counts']['faults']==24 for v in s['results'].values())
    for panel,v in s['results'].items():
        assert v['files']==[_hash(d.ROOT/f'{panel}-{i:02}.json.gz') for i in range(24)]
        assert v['all']['total']==v['compact']['total']+v['lateral']['total']


def test_native_point_reason_survives_same_step_separation():
    z = _read(Q.D.ROOT/'TT775-10.json.gz')
    p = z['points'][-1]
    assert p['events'][-1]['kind']=='separation'
    assert Q.reason(p)=='own_half'
    assert Q.geometry([z])['all']['errors']=={'own_half':1}
