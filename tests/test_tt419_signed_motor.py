import numpy as np

from scripts.experimental import tt419_signed_motor as t
from scripts.experimental.tt4_transfer_trial import _read


def test_closure_uses_two_optical_sightings_and_achieved_plane():
    p=np.array([0.,-1.50,1.0,0.,1.,0.])
    x=np.array([.02,-.91,1.06,-.1,-3.8,1.2])
    old_x=np.array([.02,-.85,1.02,-.1,-3.8,1.2])
    state=t.cue(x,old_x,p,p)
    assert state is not None and .15<state[0]<.16
    moving=p.copy(); moving[1]-=.058
    assert t.cue(x,old_x,p,moving)[0]<state[0]
    assert t.cue(x,None,p,p) is None
    out=x.copy(); out[4]=3.8
    assert t.cue(out,old_x,p,p) is None


def test_recorded_losses_matter_and_unfamiliar_state_stays_at_baseline():
    x=np.zeros((10,len(t.SCALES))); y=np.zeros((10,len(t.NAMES)))
    y[:3,1]=1.; y[3:,1]=-1.; y[:6,3]=1.
    f=t.Fit(dict(context=x,paired_pay_value=y,optical_support=y*0,release=list(range(10)),fixed=3))
    assert f.choice(x[0])[0]==3
    assert f.choice(x[0]+100.)[0]==0
    y[:,3]=-1.
    assert t.Fit(dict(context=x,paired_pay_value=y,optical_support=y*0,release=list(range(10)),fixed=3)).choice(x[0])[0]==0


def test_zero_overlay_issues_identical_actual_student_rate():
    d=_read(t.ARCHIVE); row=d['rows'][0]
    zr=t.Reader(np.eye(5)); bz=t.earlier.Carried(t.BASE)
    assert zr.policy_hash==bz.policy_hash
    # The unchanged rate path ignores inverse dynamics altogether.
    stride=np.full(6,t.DIRECT.STRIDE)
    for _,x,q,ref,_ in row['tt386']['sensor'][:95]:
        x=None if x is None else np.array(x);q=np.array(q);ref=np.array(ref)
        args=(x,q,ref,stride,np.full(6,-10.),np.full(6,10.))
        a,_,_=zr.command(*args);b,_,_=bz.command(*args)
        assert np.array_equal(a,b)
    assert zr.changed==0
