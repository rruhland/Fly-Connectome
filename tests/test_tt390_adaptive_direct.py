import numpy as np

from scripts.experimental import tt390_adaptive_direct as adapt
from scripts.experimental.tt4_transfer_trial import _read


def test_blind_identification_receives_only_actual_encoder_and_issued_tape():
    W=np.zeros((41,5))
    for j in range(5):
        W[6+j,j]=.41*.045
        W[16+j,j]=.25*.18
        W[21+j,j]=.021*.60
    idx=np.arange(220)[:,None]; phase=np.arange(6)[None,:]*.5
    cmd=.42*np.sin(idx*.33+phase)+.12*np.sin(idx*.13-phase)
    ref=np.vstack((np.zeros((1,6)),np.cumsum(cmd*.082,axis=0)))
    for hidden in (0,2,3):
        model=adapt.Timing(dict(response_weights=W,one_tick_error_scale_rad=np.full(5,.004)),learn=True)
        q=np.zeros(6);before=np.zeros(6); older=np.zeros(6)
        for t,u in enumerate(cmd):
            model.observe(q);model.rows.append((q.copy(),ref[t],u))
            j=max(0,t-hidden);actual=u*0 if t<hidden else cmd[j]
            d=np.zeros(6);d[:5]=model.change(q,q-before,before-older,ref[j],actual)
            older,before,q=before,q,q+d
        assert model.inferred()==hidden
        assert model.state['samples']>=adapt.MIN_UPDATE


def test_zero_delay_branch_replays_exact_original_readout_and_no_trial():
    row=next(r for r in _read(adapt.NOMINAL)['rows'] if r['tt386']['readouts'])
    base=adapt.pupil.Direct()
    new=adapt.Reader(_read(adapt.FITTED))
    low=np.array([-1.91986,-1.74533,-1.69,-1.65806,-2.74385,-.17453])
    high=np.array([1.91986,1.74533,1.69,1.65806,2.84121,1.74533])
    stride=np.r_[np.full(5,.08666666666666667),.06666666666667]
    for _,x,q,ref,_ in row['tt386']['sensor'][:115]:
        optical=None if x is None else np.array(x)
        a,k,p=base.command(optical,np.array(q),np.array(ref),stride,low,high)
        b,h,s=new.command(optical,np.array(q),np.array(ref),stride,low,high)
        assert a.tobytes()==b.tobytes() and p==s
        assert (k is None and h is None) or np.array_equal(k,h)


def test_optical_advance_uses_causal_fit_and_does_not_hallucinate_bounce():
    x=np.array([0.,-.9,.84,.2,-4.,-.2])
    d=adapt.advance_view(x,2)
    assert d[1]<x[1] and d[4]>x[4] and d[2]<x[2]
    assert adapt.advance_view([0.,-.9,.793,.2,-4.,-1.],2) is None


def test_all_nominal_held_commands_and_observations_survived_frozen_transfer():
    d=_read(adapt.RESULT)['timing_condition']; zero=d['0']; delayed=d['2']
    assert all(not row['transitions'] for row in zero['practice'])
    assert len(zero['held']['pairs'])==8 and all(row['exact_commands'] and row['exact_native_events']
         and row['exact_optics_and_encoders'] for row in zero['held']['pairs'])
    assert delayed['practice'][-1]['estimate_after']==2
    assert len(delayed['held']['pairs'])==8 and all(not row['exact_commands'] for row in delayed['held']['pairs'])
    assert delayed['held']['same_offer_paid_and_answered_gains']==1
    assert delayed['held']['same_offer_paid_and_answered_losses']==1
