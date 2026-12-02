import numpy as np

from scripts.experimental import tt288_face_entry_audit as face
from scripts.experimental import tt288_coordinated_factors as study
from scripts.experimental.tt4_transfer_trial import _read


def test_front_face_proxy_removes_ball_and_racket_half_thickness():
    d=face.face_proxy(np.array([.12,.026,0.]),np.zeros(3),np.array([0.,-1.,0.]))
    assert np.isclose(d['front_gap_m'],0.)
    assert d['radial_m']==.12
    assert d['normal'][1]>0.


def test_shared_public_donor_fit_is_bounded():
    p=study.taught()
    assert .45<p['contact_normal_pitch']<.65
    assert .55<=p['earned_body_vy_mps']<=1.25
    assert .049<=p['earned_radial_m']<=.066
    assert p['observed_crossing_tick']<p['post_photo_tick']


def test_all_six_archive_misses_and_two_contexts_cannot_share_one_gap():
    b=_read(face.REPLAY)['cases']
    failed=[a for a in b if a['case']['label']=='0_to_0_before']
    assert len(failed)==6
    assert all(not r['touch'] and r['front_face_crossing']['radial_m']>.11 for r in failed)
    assert all(r['first_usable']['forecast_error_m']<.014 for r in failed)
    assert len([r for r in b if r['case']['label'].startswith('cell_touch_fault') and r['touch'] and not r['paid']])==2


def test_matched_issued_factor_effects_diverge_without_any_earned_return():
    d=_read(study.ROOT/'factor-results.json')
    assert d['held'] is None
    assert len(d['factors'])==6
    assert all(r['matched'] and r['changed_ticks']>=7 and not r['paid'] for r in d['factors'])
    assert {r['role'] for r in d['factors'] if r['touched']}=={'11500-10','11500-11'}
    r={q['role']:q for q in _read(study.ROOT/'factor-proof.json')['qualified_rows']}
    assert all(p['replay']['clearance']['penetration_samples']==0 for p in r.values())
    assert np.linalg.norm(r['4944-11']['figures']['attained_blade_displacement_m'])<.001
    assert r['11500-10']['figures']['radial_shift_m']<-.02
    assert r['11500-11']['figures']['signed_stereo']['outbound'][1]<-2.
