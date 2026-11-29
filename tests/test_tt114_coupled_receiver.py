import numpy as np

from scripts.experimental import tt114_coupled_receiver as receiver


def example():
    x = np.array([.04,-.83,.91,.1,-3.6,.4])
    q = np.array([.1,-1.7,-1.55,1.2,-1.0,-.1])
    ref = q+.05
    return x,q,np.zeros(6),ref


def test_motor_memory_needs_two_distinct_releases():
    x,q,qd,ref=example()
    key=receiver.school.cue(x,q,qd,ref)
    seq=np.tile(ref,(receiver.HORIZON,1))
    template=dict(path=seq,key=key,ref=ref,id=11)
    memory=receiver.Replay([template,template])
    assert memory.offer(x,q,qd,ref)==[]
    memory.add([dict(template,id=12)])
    answer=memory.offer(x,q,qd,ref)
    assert {origin for _,origin,_ in answer}=={11,12}
    for path,_,_ in answer:
        np.testing.assert_array_equal(path,seq)


def test_phase_readout_counts_measured_not_desired_pose():
    prep=[]
    for i,y in enumerate(np.linspace(.04,-.37,7)):
        prep.append(dict(tick=i,y=float(y),q=[0,0,-1.54],ref=[0,0,-1.59],start=0))
    assert receiver.attainment({"preparation":prep})[0]["sustained"]==7
    prep[0]["q"][2]=prep[1]["q"][2]=-1.27
    assert receiver.attainment({"preparation":prep})[0]["sustained"]==5


def test_folding_changes_real_reference_only_after_public_inbound_confirmation(monkeypatch):
    x,q,_,ref=example()
    monkeypatch.setattr(receiver.tt.mount.Registered,"step",lambda obj,t,e,x,q,r,b:b.copy())
    a=receiver.Receiver.__new__(receiver.Receiver)
    a.preparation="folded"
    a.q0=a.last_x=None
    a.in_leg=False
    a.can_start=True
    a.prep=[]
    a.best="old lease"
    initial=np.array([.1,.4,1.1,.1,3.6,.4])
    np.testing.assert_array_equal(a.step(20,None,initial,q,ref,ref),ref)
    inbound=initial.copy()
    inbound[4]=-3.6
    goal=a.step(25,None,inbound,q,ref,ref)
    assert goal[2]==receiver.FOLD and a.prep_clock==25 and a.best is None
    assert a.prep[-1]["q"][2]==q[2]
    assert a.in_leg
    assert a.step(44,None,x,q,ref,ref)[2]>receiver.FOLD


def test_switch_needs_fresh_rescue_without_routine_loss():
    rows=[]
    for i in range(12):
        j=dict(id=i,kind="hard" if i<6 else "routine",exact=True,
               answered=dict(ordinary=i>=6,cross=i>=6,folded=i>=6 or i==3),
               legal=dict(ordinary=i>=6,cross=i>=6,folded=i>=6 or i==3),
               results={k:{"cad":{"penetration_samples":0}} for k in ("ordinary","cross","folded")})
        rows.append(j)
    doc=dict(rows=rows)
    assert receiver.gate(doc)==dict(rescued=[3],routine_lost=[],unqualified=[],ready=True)
    rows[8]["answered"]["folded"]=False
    assert not receiver.gate(doc)["ready"]
    rows[8]["answered"]["folded"]=True
    rows[3]["answered"]["cross"]=True
    assert not receiver.gate(doc)["ready"]
    rows[3]["answered"]["cross"]=False
    rows[7]["exact"]=False
    assert not receiver.gate(doc)["ready"]


def test_credit_replays_actual_reference_and_clips_bounded_rates():
    x,q,qd,ref=example()
    stride=np.full(6,.023)
    lo=np.full(6,-3.)
    hi=np.full(6, 3.)
    u=[.30,0.,-.43,.12,.32,0.]
    trace=[u]*25
    refs=receiver.tt.library.references(trace,ref,stride,lo,hi)
    samples=[[x,q,qd,refs[i],u] for i in range(10)]
    windows=receiver.motion_windows(samples,5,trace,refs,18,100,0,stride,hi,lo)
    assert [w["tick"] for w in windows]==[5,8,11,14]
    np.testing.assert_array_equal(windows[0]["path"],refs[1:22])
