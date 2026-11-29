"""Verify registration, immutable station and initial paired docket."""

import numpy as np
import pytest

from scripts.experimental import tt197_flat_six_learning as t
from scripts.experimental import tt197_flat_six_witness as w
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_registration_only_changes_current_x_and_never_mutates_inputs():
    x=np.array([.14,-1.1,1.03,.20,-3.8,.6,1.,2.,3.,4.,5.])
    prior=x.copy(); fitted=t.local_x(x)
    assert np.allclose(fitted[0],.08)
    assert np.array_equal(fitted[1:],x[1:]) and np.array_equal(x,prior)
    assert t.local_x(None) is None


def test_survey_identifies_exact_supported_two_root_translation():
    a=_read(t.SURVEY); p=_read(t.PLAN)
    assert a['protocol']==_hash(t.PLAN) and a['no_actual_points']
    assert a['exact_x_translation_only'] and a['installed_ready_shift_m'] < .0012
    assert len(a['checked_exact_unchanged']) >= 24
    c,m=(a['bodies'][k] for k in ('center','mounted'))
    assert c['support']['safe'] and m['support']['safe']
    for key in ('near_base','clamp'):
        assert np.allclose(np.array(m[key])-c[key],[.06,0,0],rtol=0,atol=2e-15)
    assert all(a['bodies'][k]['ready']==p['ready'][k] for k in ('center','mounted'))
    assert all(a['bodies'][k]['protocol']=='random' for k in ('center','mounted'))


def test_full_original_roster_uses_two_contiguous_blocks_and_excludes_commissioning_donors():
    p=_read(t.PLAN)
    assert p['candidate_blocks']==[12,24]
    assert p['cards']==_read(t.SOURCE24)['cards'][:24]
    ids={r['id'] for r in p['cards']}
    assert len(ids)==24 and not ids & set(t.installation.IDS)
    assert p['files'][str(t.START_BANK)]==_hash(t.START_BANK)


def test_native_ordered_pairing_denies_extension_after_the_first_twelve():
    q,d,r,a,e=[_read(f) for f in (t.PARITY,t.OUT,t.REPORT,t.PROOF,w.END)]
    assert all(q['matches'].values()) and q['controls']==982 and q['own']==9
    assert len(d['rows'])==12 and d['checkpoint_sha256']==_hash(t.BANK)
    assert [r[k]['own'] for k in ('center','mounted')]==[61,79]
    assert [r[k]['far'] for k in ('center','mounted')]==[73,91]
    assert r['same_complete_first']==12 and r['same_first_1_to_0']==[9117,12403,4788]
    assert r['passes_ordinary'] and not r['eligible_before_cad']
    assert e['no_extension'] and all(len(v)==12 for v in e['complete_physical_points'].values())
    assert e['complete_physical_points']['mounted'][9]['simultaneous_separations']==['net']
    assert sum(k['clearance']['penetration_samples'] for k in a['verified'].values())==0
    assert a['verified']['mounted-06']['own']==27


def test_actual_mounted_low_is_independently_replayed_but_not_a_shared_opening():
    d=_read(w.LOW)
    assert d['tape']==_hash(t.OUT) and d['mount_x_m']==.06
    assert d['card']['id']==12644 and d['offer']['leg']==7
    assert d['offer']['projected_h_m']<1.00 and d['paid'] and d['answered'] and d['interior']
    assert d['exact_events'] and d['exact_placements']
    assert d['actual_contact']['radial_m']<.058
    assert d['clearance']['samples']==14431 and d['clearance']['penetration_samples']==0


def test_a_failed_gate_refuses_to_open_another_physical_start(monkeypatch):
    monkeypatch.setattr(t,'nice_required',lambda:None)
    monkeypatch.setattr(t,'actor_resources',lambda *_:pytest.fail('mounted arena opened after gate failure'))
    with pytest.raises(ValueError,match='failed its protected'):
        t.run(None,extend=True)
