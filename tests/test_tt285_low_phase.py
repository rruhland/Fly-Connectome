import numpy as np

from scripts.experimental import tt285_low_phase as phase
from scripts.experimental.tt4_transfer_trial import _read


def test_paid_trajectory_selects_actual_sustained_axis():
    lesson=phase.learned_plateau()
    assert lesson['axis']==1
    assert lesson['at_least_steps']==13
    assert lesson['fitted_encoders'][2]['steps']==3
    assert lesson['observed_speed_mps'][1]>3.5


def test_time_warp_keeps_descent_and_all_other_axes():
    base=np.array([.78,.22,-.25,.1,.65,.03])
    p=phase.warp(base,1,+1)
    n=phase.warp(base,1,-1)
    assert list(p)==[.78,0.,-.25,.1,.65,.03]
    assert list(n)==[.78,.44,-.25,.1,.65,.03]
    base[1]=-.6
    assert np.array_equal(phase.warp(base,1,+1),base)
    assert np.array_equal(phase.warp(base,1,-1),base)


def test_phase_receipt_separates_rim_touch_from_paid_return():
    d=_read(phase.ROOT/'results.json')
    baseline,late,early=d['counterfactuals']
    assert {r['cue']['tick'] for r in (baseline,late,early)}=={72}
    assert len({r['receipt'] for r in (baseline,late,early)})==1
    assert [r['touch'] for r in (baseline,late,early)]==[False,True,False]
    assert not any(r['legal'] for r in (baseline,late,early))
    assert d['held']==[] and d['protected'] is None
    assert late['actual_departure_mps'][1]<0
    assert late['closest_disk']['disk_gap_m']<0<baseline['closest_disk']['disk_gap_m']
    assert early['closest_disk']['disk_gap_m']>baseline['closest_disk']['disk_gap_m']


def test_exact_motor_tapes_have_real_signed_z_and_press_only_the_rim():
    a,b,c=_read(phase.ROOT/'physical-proof.json')['records']
    assert all(x['native_proof']['clearance']['penetration_samples']==0 for x in (a,b,c))
    assert b['blade_displacement_xyz_m'][2]<-.020
    assert c['blade_displacement_xyz_m'][2]>.012
    assert b['force_weighted_contact']['force_weighted_abs_normal_alignment']<.10
    assert b['force_weighted_contact']['force_weighted_racket_patch_mps'][1]>.5
    assert .072 < b['force_weighted_contact']['force_weighted_radial_m'] < .076
