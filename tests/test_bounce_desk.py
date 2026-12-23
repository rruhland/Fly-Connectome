import json
from threading import Event

import cv2
import numpy as np
import pytest

from scripts.continual.bounce_desk import Vertical, blade_reference, red_face
from scripts.bouncing.desk import Desk, DeskFrames
from scripts.bouncing.ready_views import LightTrack, fast_usable


@pytest.mark.parametrize("level",[.27,.6,1.])
def test_dim_blade_with_round_red_clutter_and_glare(level):
    frame = np.zeros((480,640,3),np.uint8)
    cv2.ellipse(frame,(340,350),(91,23),16,0,360,(22,31,198),-1)
    cv2.circle(frame,(480,122),32,(22,32,224),-1)
    cv2.circle(frame,(225,104),30,(255,255,255),-1)
    mark,shape = red_face(np.uint8(frame*level))
    ref = blade_reference([dict(blade=mark,shape=shape)]*4)
    np.testing.assert_allclose(ref,[340,350,91],atol=3)
    with pytest.raises(ValueError):
        blade_reference([dict(blade=mark,shape=shape)]*2)


def test_no_stale_lock_or_trigger_on_waving_and_no_wrist():
    for missing in (True,False):
        v = Vertical([400,380,85])
        for i,h in enumerate([160,160,161,163,168,175,182,188,194]):
            v.observe(i*.04,[410,h,22],None if missing else [321,102,23],None)
        assert not v.released
        v.observe(.91,[411,251,22],None,None)
        assert not v.released
    v = Vertical([400,380,85])
    for i,h in enumerate([155,155,155,197]):
        v.observe(i*.033,[410,h,22],None,None)
    assert not v.released


def test_release_does_not_wait_for_wrist_or_use_future_sighting():
    f = DeskFrames([400,380,85],0)
    def row(t,y):
        return dict(stamp=t,mode="auto",fast=True,blade=[400,380],ball=[406,y,22])
    data = dict(table=[row(.04,151),row(.08,152),row(.12,158),row(.16,193)],
                arm=[row(.03,121),row(.07,122),row(.17,185)])
    rows = list(f.take(data,.16))
    assert len(rows)==4 and rows[-1][-1][1] is None
    assert not list(f.take(data,.22))
    for t,_,blade,_,pair in rows:
        point = f.point(t,blade,pair,np.zeros(3))
    assert f.track.released and .13<point[2]<.16


def test_exposure_fallback_in_dim_or_stalled_view():
    def stream(rate,light):
        return [dict(stamp=i/rate,light=light,fast=True) for i in range(10)]
    data = dict(table=stream(30,62),arm=stream(30,67))
    assert fast_usable(data)
    for poor in (stream(1,70),stream(30,26),[]):
        assert not fast_usable(dict(data,arm=poor))


def test_dim_rim_rejects_jump_and_reacquires():
    tracker = LightTrack()
    def mark(t,x):
        image = np.zeros((480,640,3),np.uint8)
        cv2.circle(image,(x,154),17,(18,56,108),-1)
        return tracker.locate(t,image)
    np.testing.assert_allclose(mark(1.,320)[:2],[320,154],atol=1)
    assert mark(1.05,125) is None
    np.testing.assert_allclose(mark(1.19,125)[:2],[125,154],atol=1)


@pytest.mark.parametrize("case",["auto","fast","dim","change"])
def test_blurred_fall_and_held_control(case):
    from scripts.bouncing.desk_pixels import sequence,evaluate
    for held in (True,False):
        rows = evaluate(sequence(92801,case,negative=held),{"dim":LightTrack()})
        assert rows["dim"]["false"]==0
        assert (rows["dim"]["lead"] is None)==held


@pytest.mark.parametrize("reset_scene,legacy_mode,delay,native",[
    (False,False,.16,False),(False,False,.20,False),(True,False,.16,False),
    (False,True,.16,False),(False,False,.20,True),(False,False,.23,False),
    (False,False,.21,False),(False,False,10.3,False),(False,False,.27,False),
    (False,False,.24,False),(False,False,.25,False),(False,False,.30,False),
    (False,False,"rebound",False),(False,False,"leverage",False),
    (False,False,"follow",False),(False,False,"unload",False),
    (False,False,"previous",False),(False,False,"sluggish",False),(False,False,"reuse",False),
    (False,False,"edge",False),(False,False,"strong",False),(False,False,"drive",False),
    (False,False,"predictive",False),(False,False,"resume",False),
    (False,False,"continuous",False),(False,False,"reactive",False),
    (False,False,"reactive_gap",False),(False,False,"reactive7",False),
    (False,False,"reactive8",False)])
def test_two_drops_no_survey_replay_and_checkpoint(tmp_path,monkeypatch,reset_scene,legacy_mode,delay,native):
    from scripts.continual.bounce_pitch import strength
    from scripts.bouncing.desk_score import HOME, CL694, build, fake
    from scripts.bouncing.practice import save, replay, replay_record
    from scripts.bouncing.ready import Ready
    from scripts.bouncing.sandbox_demo import SANDBOX
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires the sibling Sandbox fixture")
    if legacy_mode:
        monkeypatch.setattr("scripts.bouncing.attempt.Attempt.use_follow_through",lambda t:None)
        monkeypatch.setattr("scripts.bouncing.attempt.Attempt.use_relay",lambda t:None)
    previous_split = delay=="leverage"
    if previous_split:
        from scripts.continual.bounce_leverage import Allocation
        def leverage_only(t,*,rebound,reuse,ascent):
            t.pitch_projection = Allocation(t.window,t.follow)
        monkeypatch.setattr("scripts.bouncing.attempt.Attempt.use_unload",leverage_only)
    previous_unload = delay=="unload"
    previous_rebound = delay=="previous"
    previous_reuse = delay=="reuse"
    sluggish = delay=="sluggish" or previous_reuse
    edge = delay=="edge"
    if previous_unload or previous_rebound or previous_reuse:
        from scripts.bouncing.attempt import Attempt
        prior_unload = Attempt.use_unload
        def previous_controller(t,*,rebound,reuse,ascent):
            prior_unload(t,rebound=previous_rebound or previous_reuse,reuse=previous_reuse)
        monkeypatch.setattr(Attempt,"use_unload",previous_controller)
    model = CL694()
    arm = build(model,HOME,"reset")[0].motor.__self__.player.arm
    f,c,s = fake()
    c.align(f.holding_targets,HOME.tolist()+[0.],[1]*6,verified=True)
    goals = f.holding_targets.copy()
    events,files = [],[]
    clipped = delay in (.23,.24)
    multicolor = delay in (.21,.24)
    idle_gap = delay==.27
    too_low = delay==.25
    carrying = delay==.30
    rebound = delay=="rebound" or previous_split or previous_unload or previous_rebound
    following = delay=="follow"
    short_gap = delay=="reactive_gap"
    reactive8 = delay=="reactive8"
    reactive7 = delay=="reactive7" or reactive8
    reactive = delay=="reactive" or short_gap or reactive7
    continuous = delay=="continuous" or reactive
    resume = delay=="resume" or continuous
    predictive = delay=="predictive" or resume
    drive = delay=="drive" or predictive
    strong = delay=="strong" or drive
    if rebound or following or sluggish or edge or strong:
        delay = .20
    if carrying or following:
        texture = np.random.default_rng(101).integers(0,255,(480,640),dtype=np.uint8)
    if edge:
        from scripts.bouncing.exposure_score import expose
        images = {}
        for u in (390,430):
            for moving in (False,True):
                im = np.full((480,640,3),140,np.uint8)
                offsets = range(12) if moving else (0,)
                expose(im,[[u,154+v] for v in offsets],20,np.array([22.,122.,230.]))
                gray = np.random.default_rng(216).integers(0,255,(480,640),dtype=np.uint8)
                images[u,moving] = im,np.roll(gray,-10 if moving else 0,axis=0)

    class Feed:
        fast = not native
        # The Sandbox fake changes Present_Position immediately on write.
        measured = f.bus.values["Present_Position"].copy()
        now = 0.
        drop = None
        stop = False
        scene = 1
        moved = None
        challenged = False
        paused = False
        def wait(self,interval):
            self.now += interval
            if short_gap and self.drop is not None and not self.paused and "Drop now" in events:
                # A 67 ms idle sample interval during a stationary ball lock.
                self.now += .067-interval
                self.paused = True
            if (drive and not files and "Playing" in events and self.drop is not None
                    and self.now>self.drop+.22 and not self.challenged):
                self.now += .07
                self.challenged = True
            if idle_gap and self.drop is not None and "Finding paddle" not in events:
                self.now += .07
            assert self.now<10+2*delay
            target = f.bus.values["Goal_Position"].copy()
            if sluggish and self.drop is not None:
                # A near-stationary shoulder and elbow with a slow wrist.
                target = self.measured.copy()
                wrist = "wrist_flex"
                change = f.bus.values["Goal_Position"][wrist]-target[wrist]
                target[wrist] += max(-2,min(2,change))
                self.measured = target.copy()
            elif delay==.20:
                # 12 counts per 30 Hz exchange is about 32 degrees/s.
                # Instantaneous tracking of three maximum steps can exceed
                # the 5 degree response estimator's validity window.
                for axis,value in self.measured.items():
                    target[axis] = value+max(-12,min(12,target[axis]-value))
                self.measured = target.copy()
            f.bus.values["Present_Position"] = target
        def is_set(self):
            return self.stop
        def message(self,title,detail):
            events.append(title)
            if idle_gap and title=="Finding paddle":
                assert events[-2]=="Drop now" and "Wait for Drop now" in detail
                assert f.bus.values["Goal_Position"]==goals
                self.drop = None
            if title=="Playing":
                assert self.drop_ring is None
            if title=="Show ball":
                assert not self.drop_ring[2]
                if "Motion above" in detail:
                    assert carrying and not self.challenged
                    assert f.bus.values["Goal_Position"]==goals
                    self.challenged = True
                    self.drop = None
                if "lower ring" in detail:
                    assert clipped and self.moved is None
                    assert f.bus.values["Goal_Position"]==goals
                    self.moved = self.now
                if "Ball too low" in detail:
                    assert too_low and self.moved is None
                    assert f.bus.values["Goal_Position"]==goals
                    self.moved = self.now
            if title=="Returning":
                self.drop = None
                self.moved = None
            if title=="Drop now":
                assert "Lowering the ball" in detail
                assert self.drop_ring[2]
                if too_low:
                    assert self.moved is not None and self.now>self.moved+.25
                if multicolor:
                    assert self.colors[0][3]==(-1 if len(files)==1 else 58)
                if clipped:
                    assert self.moved is not None
                    assert self.drop_ring[1][1]==pytest.approx(209.)
                assert self.drop_ring[1][0]==390+40*len(files)
                assert f.bus.values["Goal_Position"]==goals
                if len(files)==2:
                    self.stop = True
                else:
                    self.drop = self.now+delay
        def read(self):
            x = 390+len(files)*40
            if reset_scene and self.drop is not None and self.now>self.drop+.18:
                self.scene = 2
            def row(t):
                elapsed = max(0,t-self.drop) if self.drop is not None else 0
                shift = 0. if self.moved is None else 55*np.clip((t-self.moved)/.18,0.,1.)
                if too_low:
                    shift = 138. if self.moved is None else 138.*np.clip(1.-(t-self.moved)/.25,0.,1.)
                y = 154+shift+4905*elapsed**2
                if (rebound or sluggish or resume) and len(files)==1 and elapsed>.20:
                    # A second flight on the drop with saved pitch response.
                    dt = elapsed-.20
                    y = 350-1550*dt+4905*dt**2
                mark = dict(stamp=t,mode="auto",fast=self.fast,blade=[x,380],
                            shape=np.diag([76**2,20**2]),ball=[x,y,20] if y<385 else None)
                if reactive7:
                    gray = np.full((480,640),162,np.uint8)
                    gray[375:385,x-120:x-75] = 81
                    mark.update(gray=gray)
                    if mark["ball"] and elapsed>.20:
                        mark["ball"][0] += (elapsed-.20)*90.
                if resume and len(files)==1 and .15<elapsed<(.25 if reactive else .28):
                    # Both cameras lose the ball around the first impact.
                    mark["ball"] = None
                if multicolor:
                    hue = -1 if len(files)==1 else 58
                    mark.update(ball=None,spots=[(x,y,20,hue,1.)] if y<385 else [])
                if native:
                    mark.update(processed=t+.005,native=True)
                if edge and x<=430 and elapsed<.05:
                    color,gray = images[x,elapsed>.01]
                    mark.update(edge_color=color,wrist_color=color,gray=gray,transform=np.eye(2,3))
                if carrying or following:
                    offset = 0 if self.challenged else round(y-154)
                    if following:
                        offset = min(offset,22)
                    mark.update(gray=np.roll(texture,offset,axis=0) if offset else texture,
                                transform=np.eye(2,3))
                if reset_scene:
                    mark["registered"] = dict(mark,scene=self.scene,transform=np.eye(2,3))
                return mark
            if native:
                tick = int(np.floor((self.now-.005)/.048))
                rows = [row((tick-i)*.048) for i in reversed(range(10))]
                if self.drop is not None:
                    masked = [dict(r,ball=None) if .106<r["stamp"]-self.drop<.22 else r
                              for r in rows]
                    return dict(table=masked,arm=rows)
            else:
                rows = [row(self.now-i/30) for i in reversed(range(10))]
            if clipped:
                if multicolor:
                    wrist = [dict(r,spots=[]) if r["spots"] and r["spots"][0][1]<188
                             else r for r in rows]
                else:
                    wrist = [dict(r,ball=None) if r["ball"] is not None and r["ball"][1]<188
                             else r for r in rows]
                return dict(table=rows,arm=wrist)
            return dict(table=rows,arm=rows)
    feed = Feed()
    rig = Desk.acquire(arm,HOME,feed.read(),feed.fast)
    def record(trial,reason,*,demo,root):
        files.append(save(trial,reason,demo=True,root=root))
    ready = Ready(model,f,c,s,rig,feed,feed,Event(),feed.message,root=tmp_path,
                  clock=lambda:feed.now,recorder=record,strong_wrist=strong,stroke_speed=70 if strong else None,
                  drive_opening=drive,predictive=predictive and not reactive,continuous=continuous,
                  reactive=reactive,reactive7=reactive7 and not reactive8,reactive8=reactive8)
    refreshed = set()
    snapshot = ready.snapshot
    def observed(trial,sampled):
        refreshed.add(len(files))
        return snapshot(trial,sampled)
    monkeypatch.setattr(ready,"snapshot",observed)
    with ready.checkpoints(HOME) as store:
        ready.run(HOME,store)
    assert len(files)==2 and events.count("Returning")==3
    if delay>10:
        assert events.count("Drop now")==3
    if idle_gap:
        from scripts.bouncing.dip_audit import waiting
        assert events.count("Drop now")==4
        missed = waiting(tmp_path/"waiting/latest.json")
        assert missed["reason"]=="Idle gap" and missed["triggers"]["prior"] is None
    assert feed.drop_ring is None
    assert feed.colors is None
    assert not (tmp_path/"survey.json").exists()
    n = 0
    weight = 0.
    for i,path in enumerate(files):
        data = json.loads(path.read_bytes())
        version = "measured2" if reactive else "drive3" if predictive else "drive2"
        assert (data.get("strong_wrist")==(version if drive else "maximum1"))==strong
        if drive and not i:
            assert data["summary"]["end"]=="Timing discontinuity"
            assert data["summary"]["interval_fault"]["interval_ms"]>55.
        if predictive:
            assert data["wrist_relay"]["profile"]==("react1" if reactive else "bridge2" if continuous else "bridge1")
            if continuous:
                assert "sighting1" not in data["onset"]
                assert all(r["sampled"]<=r["sensed"]<=r["chosen"]<=r["before_write"]
                           for r in data["exchanges"])
                if i:
                    assert data["summary"]["retained_profiles"]>0
            if reactive:
                assert isinstance(data["onset"]["gap_grip"],list)
                if reactive7:
                    assert data["onset"]["grip7"] and data["lateral7"]["tip"]==1
                    assert ("stroke8" in data)==reactive8
                    if reactive8:
                        bad = json.loads(path.read_bytes())
                        bad["stroke8"]["phases"].append([0.,"rise"])
                        with pytest.raises(ValueError,match="Reactive 8 phases"):
                            replay_record(model,bad)
                    if i:
                        assert data["lateral7"]["events"]
                        bad = json.loads(path.read_bytes())
                        bad["lateral7"]["events"].clear()
                        with pytest.raises(ValueError,match="Lateral observations"):
                            replay_record(model,bad)
                        bad = json.loads(path.read_bytes())
                        del bad["onset"]["grip7"]
                        with pytest.raises(ValueError,match="profile mismatch"):
                            replay_record(model,bad)
                assert data["damping"]=="glide1"
                with pytest.raises(ValueError,match="Smooth motion history mismatch"):
                    bad = json.loads(path.read_bytes())
                    bad["summary"]["extensions"].append(0.)
                    replay_record(model,bad)
                assert data["clearance"]=="rise2"
                assert isinstance(data["summary"]["unwind"],list)
                with pytest.raises(ValueError,match="Staggered opening mismatch"):
                    bad = json.loads(path.read_bytes())
                    bad["summary"]["staggered"] = not bad["summary"]["staggered"]
                    replay_record(model,bad)
                if not i and short_gap:
                    wait, = [r for r in data["exchanges"] if r.get("idle_gap")]
                    assert not wait["wrote"] and wait["sampled"]<data["active"]
                    bad = json.loads(path.read_bytes())
                    next(r for r in bad["exchanges"] if r.get("idle_gap")).pop("idle_gap")
                    with pytest.raises(ValueError,match="Discontinuous command history"):
                        replay_record(model,bad)
                with pytest.raises(ValueError,match="Rise feedback mismatch"):
                    bad = json.loads(path.read_bytes())
                    bad["summary"]["rise_feedback"].append([0.,1.,1.])
                    replay_record(model,bad)
                with pytest.raises(ValueError,match="Invalid pitch damping"):
                    replay_record(model,dict(data,damping="unknown"))
                assert data["wrist_relay"]["bridges"]==[]
                assert "interception" not in data["summary"]
                assert "return_cues_ms" not in data["summary"]
            else:
                assert "arrival_ms" in data["summary"]["interception"]
            if resume and i:
                resumed, = data["wrist_relay"]["resumed"]
                holds = data["wrist_relay"]["holds"]
                assert any(t<resumed for t in holds)
                assert any(r["wrote"] and r["sampled"]>=resumed for r in data["exchanges"])
                bad = json.loads(path.read_bytes())
                bad["wrist_relay"]["resumed"].clear()
                with pytest.raises(ValueError,match="Reacquisition timing"):
                    replay_record(model,bad)
            bad = json.loads(path.read_bytes())
            bad["wrist_relay"]["bridges"].append([-1,-1,"plane"])
            with pytest.raises(ValueError,match="Flight bridge timing"):
                replay_record(model,bad)
        if strong and not i:
            if reactive:
                # No extrapolation. On this trace the learned output begins
                # one exchange later. A zero proposal must stay zero.
                active = [r for r in data["exchanges"] if r["sampled"]>=data["active"]]
                if short_gap:
                    assert active[0]["issued"][3]<active[0]["ref"][3]
                else:
                    assert active[0]["ref"]==active[0]["issued"]
                    assert all(active[1]["issued"][j]<active[1]["ref"][j] for j in (1,2,3))
            else:
                assert data["summary"]["opening_wrist_extra_deg"]>0
            with pytest.raises(ValueError,match="Invalid strong wrist"):
                replay_record(model,dict(data,strong_wrist="unknown"))
        assert data["table_outlines"]
        from scripts.continual.bounce_chord import report
        assert data["summary"]["optical_response"]==report(data)
        assert data["summary"]["optical_response"]["response"] is None
        assert data["summary"]["roll_comparison"] is None
        times = {s["stamp"] for s in data["samples"]}
        for stamp,m in data["table_outlines"]:
            assert stamp in times
            np.testing.assert_array_equal(m,np.diag([76**2,20**2]))
        if edge and not i:
            from scripts.bouncing.console import motion_text
            assert "Blur cue" in motion_text(data["summary"]["motion"])[1]
            early, = data["onset"]["edge1"]
            assert early["stamp"]==pytest.approx(data["active"])
            assert "edge_color" not in path.read_text()
            assert "wrist_color" not in path.read_text()
            audit = data["onset"]["profile_comparison"]
            assert audit["ready"]==early["stamp"] and audit["frames"]<=18
            altered = json.loads(path.read_bytes())
            altered["onset"]["edge1"][0]["width"] = 0.
            with pytest.raises(ValueError,match="Optical reconstruction mismatch"):
                replay_record(model,altered)
        assert data["drive"]["requested_speed_raw"]==(796 if strong else 398)
        assert all(("output_caps_raw" in r)==(r["wrote"] or r.get("retained",False))
                   for r in data["exchanges"])
        if following:
            from scripts.continual.bounce_detach import separate
            check, = data["onset"]["separation"]
            assert separate(check)
            assert all(not r["wrote"] for r in data["exchanges"] if r["sampled"]<data["active"])
        if carrying:
            from scripts.continual.bounce_carry import coupled
            assert feed.challenged and events.count("Drop now")==4
            assert [coupled(row) for row in data["onset"]["context"]]==([True,False] if i==0 else [False])
            assert all(not r["wrote"] for r in data["exchanges"] if r["sampled"]<data["active"])
            assert "gray" not in path.read_text()
        if drive and not i:
            assert data["summary"]["motion"]["crossing"] is None
            pitch = data["summary"]["motion"]["target_deg"][1:4]
            if reactive8:
                # The first active read is idle. The next lift should
                # still use all axes with a full, shared opening.
                assert min(pitch)>.5 and 3.2<sum(pitch)<4.5
            else:
                assert max(pitch)>2.
        elif delay==.20 and not native:
            prediction = data["summary"]["motion"]["crossing"]
            assert 0<=prediction["crossing_ms"]<=200
            assert prediction["lift_range_mm"][0]<=prediction["lift_mm"]<=prediction["lift_range_mm"][1]
        if too_low:
            assert all(not r["wrote"] for r in data["exchanges"] if r["sampled"]<data["active"])
            if not i:
                # The first substantial lift starts one exchange late. The
                # recovery at 100 ms keeps the elbow inside the response
                # estimator's 5 degree per-axis rejection bound at 133 ms.
                assert data["summary"]["unload_ms"]==85.
                assert data["pitch"]["travel_deg"]==pytest.approx(3.87,abs=.01)
        if delay>10:
            waiting = [r for r in data["exchanges"] if r["sampled"]<data["active"]]
            assert len(waiting)>300 and not any(r["wrote"] for r in waiting)
        if multicolor:
            assert data["summary"]["ball_color"]==("Green","White")[i]
            assert all(not r["wrote"] for r in data["exchanges"] if r["sampled"]<data["active"])
        if clipped:
            change = data["summary"]["guide_change"]
            assert change.get("unpaired_color",False)==multicolor
            if multicolor:
                assert all(a is None and b is None for s,(_,a,b) in zip(data["samples"],data["marks"])
                           if s["sampled"]<=change["sampled"])
            assert change["after"]==[390+40*i,209.,20.]
            assert change["sampled"]<data["active"]
            assert all(not r["wrote"] for r in data["exchanges"] if r["sampled"]<data["active"])
        else:
            assert "guide_change" not in data["summary"]
        if native:
            idle = [r for r in data["exchanges"] if "idle_interval_ms" in r]
            assert idle and all(not r["wrote"] and r["sampled"]<data["active"] for r in idle)
            assert any(r["idle_interval_ms"]<30 for r in idle)
            stats = data["summary"]
            assert stats["scheduled_idle_reads"]==len(idle)
            assert stats["release_frame_age_ms"]==pytest.approx(5+stats["release_after_processing_ms"])
            assert stats["wrist_fallback_reads"]>0
            assert data["wrist_relay"]["uses"][0][0]>data["active"]
            writes = [r["sampled"] for r in data["exchanges"] if r["wrote"]]
            assert len(writes)>2
            np.testing.assert_allclose(np.diff(writes),1/30)
        assert data["stroke"]==dict(profile="stroke1",origin=True,advance=0.)
        assert data["follow"]==("carry1" if weight==0. else "follow1")
        assert data["pitch"]["profile"]==("pitch1" if legacy_mode else "pitch2")
        if legacy_mode:
            assert "equilibrium" not in data
            assert "pitch_allocation" not in data
            assert "lift_readout" not in data
            assert "response_window" not in data
        else:
            assert data["lift_readout"]=="contrast1"
            profile = ("leverage1" if previous_split else "unload1" if previous_unload else
                       "rebound1" if previous_rebound else "reuse1" if previous_reuse else
                       "feedback1" if reactive else "ascent1")
            assert data["pitch_allocation"]==profile
            if profile=="ascent1":
                assert set(data["summary"]["ascent_ms"])<=set(data["summary"]["lift_reuse_ms"])
                if sluggish and i:
                    altered = json.loads(path.read_bytes())
                    altered["summary"]["ascent_ms"].append(-1)
                    with pytest.raises(ValueError,match="Ascent timing"):
                        replay_record(model,altered)
            if profile in ("reuse1","ascent1"):
                assert "lift_reuse_ms" in data["summary"]
                if sluggish and i:
                    assert data["summary"]["lift_reuse_ms"]
                    altered = json.loads(path.read_bytes())
                    altered["summary"]["lift_reuse_ms"] = []
                    with pytest.raises(ValueError,match="Lift reuse timing"):
                        replay_record(model,altered)
            if profile in ("rebound1","reuse1","ascent1"):
                assert "rebound_ms" in data["summary"]
                if rebound and i:
                    assert data["summary"]["rebound_ms"]
                    altered = json.loads(path.read_bytes())
                    altered["summary"]["rebound_ms"] = []
                    with pytest.raises(ValueError,match="Rebound recovery"):
                        replay_record(model,altered)
            if rebound and not previous_split and i==0:
                assert data["summary"]["unload_ms"]==85.
                old = json.loads(path.read_bytes())
                old["pitch_allocation"] = "leverage1"
                old["summary"].pop("unload_ms")
                with pytest.raises(ValueError,match="Proposal mismatch"):
                    replay_record(model,old)
            if rebound and i:
                assert sum(data["summary"]["pitch_shares"])==pytest.approx(1.,abs=.0002)
                old = json.loads(path.read_bytes())
                del old["pitch_allocation"]
                old["summary"].pop("pitch_shares")
                with pytest.raises(ValueError,match="Proposal mismatch"):
                    replay_record(model,old)
            assert "lift_proposals" in data["summary"]["motion"]
            window = data["response_window"]
            assert window["profile"]=="peak1"
            penalty = np.array(window["penalty"])
            assert penalty.shape==(60,3)
            assert (penalty.min(axis=0)==0.).all() and penalty.max()<=1.6
            if not i:
                assert not penalty.any()
            elif not reset_scene:
                assert penalty.any()
            assert data["equilibrium"]==dict(profile="hold1",translate=False,trim=True,
                                             offset=[0.]*5)
        assert data["pitch"]["weight"]==weight
        assert i in refreshed
        assert data["onset"]["profile"]==("pause1" if legacy_mode else "pause2")
        assert len(data["onset"]["wrist"])==len(data["marks"])
        measured = strength(data["pitch"]["travel_deg"])
        if reactive8:
            from scripts.continual.bounce_response8 import update
            weight = update(weight,data["exchanges"],data["active"])
        elif measured is not None:
            weight = measured
        if reset_scene:
            assert data["survey"]["scene"]==i+1
            assert len(data["table_transforms"])==len(data["marks"])
            if i==0:
                assert data["summary"]["end"]=="Camera reference changed"
        assert data["survey"]["blade"][0]==390+40*i
        assert data["summary"].get("starting_updates",0)==n
        assert data["summary"]["updates"]>n
        assert data["lenses"]==[] and data["optical"] is None
        assert data["summary"]["motion"]["samples"]>=2
        # The fake table blade is stationary even as the encoders move.
        assert data["summary"]["motion"]["image_sync"] is None
        assert len(data["summary"]["motion"]["response_ms"])==5
        assert max(data["summary"]["target_span_deg"])>0
        audit = replay(model,path)
        if not legacy_mode:
            if i==0 and not reset_scene:
                bad = json.loads(path.read_bytes())
                counts = bad["summary"]["motion"]["lift_proposals"]
                assert 0<=counts["changed"]<=counts["compared"]
                counts["changed"] += 1
                with pytest.raises(ValueError,match="Lift proposal summary"):
                    replay_record(model,bad)
            bad = json.loads(path.read_bytes())
            bad["response_window"]["penalty"][0][0] = 2.
            with pytest.raises(ValueError,match="Invalid response penalty"):
                replay_record(model,bad)
            bad = json.loads(path.read_bytes())
            bad["pitch_allocation"] = "unrecognized"
            with pytest.raises(ValueError,match="Invalid pitch allocation"):
                replay_record(model,bad)
            if not strong and data["summary"].get("unload_ms") is None and data["pitch"]["weight"]==0.:
                old = json.loads(path.read_bytes())
                del old["pitch_allocation"]
                old["summary"].pop("pitch_shares")
                replay_record(model,old)
        if native:
            bad = json.loads(path.read_bytes())
            bad["wrist_relay"]["uses"][0][1] += .01
            altered = tmp_path/"altered.json"
            altered.write_text(json.dumps(bad))
            with pytest.raises(ValueError,match="Wrist fallback timing mismatch"):
                replay(model,altered)
        elif not legacy_mode and not predictive:
            legacy = tmp_path/"old_clock.json"
            original = json.loads(path.read_bytes())
            assert original.pop("wrist_relay")["uses"]==[]
            legacy.write_text(json.dumps(original))
            assert replay(model,legacy)["verified_marks"]==audit["verified_marks"]
        if i==0:
            legacy = tmp_path/"legacy.json"
            legacy.write_text(json.dumps(dict(data,lift_readout="unknown")))
            with pytest.raises(ValueError,match="Invalid lift readout"):
                replay(model,legacy)
            bad = json.loads(path.read_bytes())
            next(x for x in bad["onset"]["wrist"] if x is not None)[1] += 1.
            legacy.write_text(json.dumps(bad))
            with pytest.raises(ValueError,match="Invalid wrist availability"):
                replay(model,legacy)
            pitch = data.pop("pitch")
            if legacy_mode:
                legacy.write_text(json.dumps(data))
                assert replay(model,legacy)["verified_marks"]==audit["verified_marks"]
            data["pitch"] = dict(pitch,travel_deg=-99.)
            legacy.write_text(json.dumps(data))
            with pytest.raises(ValueError,match="Pitch response mismatch"):
                replay(model,legacy)
        elif not reset_scene and not native:
            # An early cue can start a small backswing, then reverse well
            # before the 100 ms response reading. Cover both transfer modes.
            # Reactive 8 skips credit when the trigger read had no lift.
            if (delay==.16 and not legacy_mode) or sluggish or edge or reactive8:
                assert data["pitch"]["weight"]==0.
            elif too_low:
                assert data["pitch"]["weight"]==1.
            else:
                assert data["pitch"]["weight"]>0
        assert audit["verified_marks"]>5
        assert audit["desk_arcs"]==data["desk_arcs"]
        n = data["summary"]["updates"]
    assert store.memory.updates==n
    assert f.bus.values["Goal_Position"]==goals
