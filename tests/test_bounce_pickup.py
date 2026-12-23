import numpy as np
import pytest

from scripts.continual.bounce_arc import arcs, damping, first_rise, report
from scripts.continual.bounce_pickup import Pickup


def history(change):
    def q(deg):
        return np.radians([0.,deg,deg,deg,0.])
    return [dict(sampled=i/30,ack=i/30+.01,wrote=True,late=False,q=q(deg),
                 ref=q(-i),issued=q(-i-1)) for i,deg in enumerate(change)]


def test_pickup_only_uses_acknowledged_early_travel():
    rows = history([0,-.2,-.7,-1.8,50])
    state = Pickup().learn(rows,0.)
    assert state.samples==1 and state.blend()==1.
    rows[2]["q"][2] = 2.
    assert Pickup().learn(rows,0.)==state
    stalled = state.learn(history([0,0,0,0]),0.)
    assert stalled.samples==2 and stalled.blend()==0.
    assert stalled.learn(rows,None)==stalled
    assert stalled.learn(rows[:3],0.)==stalled


@pytest.mark.parametrize("defect",["reversal","time","ack","late","missing","mismatch"])
def test_reject_broken_intervals(defect):
    rows = history([0,-.2,-.7,-1.8])
    if defect=="reversal":
        rows[1]["issued"] = rows[2]["ref"] = -rows[1]["issued"]
    elif defect=="time":
        rows[2]["sampled"] += .1
    elif defect=="ack":
        rows[1]["ack"] = .2
    elif defect=="late":
        rows[1]["late"] = True
    elif defect=="missing":
        rows[0]["wrote"] = False
    else:
        rows[2]["ref"][2] += .1
    assert Pickup().learn(rows,0.).samples==0


def arc_rows(hz,rise=.165,phase=.003):
    rows = []
    for dt in np.arange(-4,round(.4*hz))/hz+phase:
        speed = -2. if dt<0 else np.sqrt(19.62*rise)
        z = .01+speed*dt-4.905*dt**2
        rows.append(dict(stamp=1.+dt,point=[0.,0.,z]))
    return rows


@pytest.mark.parametrize("hz",[20,30])
def test_visible_rise_distinct_from_unfinished_ascent(hz):
    center = np.zeros(3)
    rows = arc_rows(hz)
    r = report(rows,center,.9)
    assert r["reversal_ms"]==[100]
    assert r["rise_mm"][0]==pytest.approx(165,abs=4)
    assert first_rise(rows,center,.9)[1] is True
    climbing = [s for s in arc_rows(hz,.31) if s["stamp"]<1.23]
    assert not arcs(climbing,center,.9)
    height,complete = first_rise(climbing,center,.9)
    assert not complete and .2<height<.31
    assert damping(0.,(height,False))>0.


def test_missing_or_unrelated_sightings_do_not_create_a_rise():
    center = np.zeros(3)
    rows = arc_rows(30)
    assert report(rows,center,None) is None
    assert report(rows[:4]+rows[9:],center,.9) is None
    for r in rows:
        r["point"][2] += .15
    assert report(rows,center,.9) is None
    with pytest.raises(ValueError):
        arcs(rows[::-1],center,.9)
    for s in rows:
        s["point"] = [0.,0.,.16]
    assert first_rise(rows,center,.9) is None
    assert damping(.7,None)==damping(.7,(.1,False))==damping(.7,(.16,True))==.7
    assert damping(.7,(.06,True))==0. and damping(.7,(.32,True))==1.
    with pytest.raises(ValueError):
        damping(.2,(np.nan,True))


def test_one_arc_per_contact_even_if_extra_turn_matches():
    from scripts.bouncing.pickup_score import audit
    near = dict(stamp=.721,height=.152)
    row = dict(arcs=[near,near],active=.8,hits=[dict(ms=200,rise=150.)])
    scores = audit({"bright":dict(rows=[dict(desk=row)])},"desk")
    assert scores["matched"]==scores["eligible"]==scores["unmatched"]==1
    assert scores["mae_mm"]==2. and scores["late"]==1


def test_ordinary_plate_run_records_and_replays_arcs(tmp_path):
    import json
    from scripts.bouncing.plate_score import BODIES, HOME, build, CL694, run
    from scripts.bouncing.practice import save, replay
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    _,trial = run(model,arm,93700,BODIES["slow"],"pan")
    path = save(trial,"Simulation",demo=True,root=tmp_path)
    data = json.loads(path.read_bytes())
    assert data["optical"] is None and data["desk_arcs"]["rise_mm"][0]>90
    assert replay(model,path)["desk_arcs"]==data["desk_arcs"]
    data["desk_arcs"]["rise_mm"][0] += 15
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="arc replay"):
        replay(model,path)
