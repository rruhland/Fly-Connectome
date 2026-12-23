"""Repeating, attended PAN practice on one explicitly armed Sandbox follower."""
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from scripts.continual.bounce_pitch import strength
from scripts.continual.bounce_motion import lift_note
from scripts.continual.bounce_equilibrium import Equilibrium
from scripts.continual.bounce_guide import guide, suggested_height
from scripts.continual.bounce_color_guide import ColorGuide, low_hold
from scripts.continual.bounce_arrival import arrival
from scripts.continual.bounce_intercept_live import intercept_interval
from .attempt import Attempt, EndTrial
from .checkpoint import Checkpoints, identity
from .profile_comparison import ProfileComparison
from .desk import Desk
from .encounter import Encounter, Observer
from .practice import check, initial_response, save
from .sandbox_stream import IdleGap, Session
from .waiting import save_wait, renew


class Return(Observer):
    """Retarget only the five policy axes. Keep recovery out of the inverse fit."""
    def __init__(self,home):
        super().__init__(np.full(5,np.deg2rad(1.)))
        self.home = home.copy()
        self.settled = 0

    def choose(self,q,ref):
        error = self.home-ref
        if np.max(abs(error)) > np.deg2rad(12):
            raise ValueError("Outside local return range. Support and reposition.")
        return np.clip(error/self.stride,-.8,.8)

    def arrived(self,row):
        # Require the exact calibrated target plus five measured samples.
        at_goal = (np.max(abs(self.home-row["ref"][:5])) < 1.e-8 and
                   np.max(abs(self.home-row["q"][:5])) < np.deg2rad(1.5))
        self.settled = self.settled+1 if at_goal else 0
        return self.settled>=5


class Ready:
    """One Ready press. Returning, waiting and playing all share the same owner."""
    def __init__(self,model,follower,cart,settings,rig,feed,stop,reset,notify,*,
                 root=Path("runs/ready"),clock=time.perf_counter,recorder=save,role="pan",
                 committed=None,strong_wrist=False,stroke_speed=None,drive_opening=False,
                 predictive=False,continuous=False,reactive=False,reactive7=False,reactive8=False):
        if role not in ("pan","sweep"):
            raise ValueError("Unknown Ready tracker")
        self.role,self.committed = role,committed
        self.strong_wrist = strong_wrist or drive_opening
        self.drive_opening = drive_opening
        self.predictive = predictive
        self.continuous = continuous
        self.reactive = reactive
        self.reactive7 = reactive7 or reactive8
        self.reactive8 = reactive8
        if self.reactive7 and not (reactive and continuous):
            raise ValueError("Reactive 7 needs the continuous desk profile")
        if continuous and not (predictive!=reactive and drive_opening and role=="pan"):
            raise ValueError("Continuous mode needs one desk tracker with drive opening")
        self.stroke_speed = stroke_speed
        self.model,self.follower,self.cart,self.settings = model,follower,cart,settings
        self.rig,self.feed,self.stop,self.reset,self.notify = rig,feed,stop,reset,notify
        self.root,self.clock,self.recorder = root,clock,recorder
        self.number = 0
        self.pitch_weight = 0.
        self.response_prior = None
        self.returned_at = None

    def session(self,*,returning=False):
        settings = self.settings
        if self.stroke_speed is not None and not returning:
            settings = replace(settings,speed_degrees=self.stroke_speed)
            settings.validate()
        return Session(self.follower,self.cart,settings,clock=self.clock)

    def windows(self,trial=None):
        due = self.clock()
        while not self.stop.is_set():
            delay = max(0.,due-self.clock())
            if self.clock is time.perf_counter:
                # Python's Windows sleep uses a high-resolution waitable timer.
                if delay:
                    time.sleep(delay)
            else:
                self.stop.wait(delay)
            if self.stop.is_set():
                return
            data = self.feed.read()
            check(data,self.clock(),fast=getattr(self.feed,"fast",False))
            if self.stop.is_set():
                return
            start = self.clock()
            # Motor output and return keep the original 30 Hz schedule.
            due = max(due+1/30,start+.030)
            yield data,start+.050
            if trial is not None and getattr(trial.session,"pending_verified",None) is not None:
                due = max(due,trial.session.pending_verified["sampled"]+.009)
            if trial is not None and trial.active is None and trial.session.log:
                row = trial.session.log[-1]
                # Only reschedule after an idle feedback read with no output.
                # The last read duration estimates the next one, so the
                # sample-to-sample interval is also the start interval.
                if not row["wrote"] and row["sampled"]-row["start"]<=.014:
                    if self.predictive:
                        period = intercept_interval(row["sampled"],trial.frames.processing,
                                                    trial.frames.wrist_times)
                    else:
                        period = arrival(row["sampled"],trial.frames.processing)
                    if period is not None:
                        due = start+period
                        row["idle_interval_ms"] = round(period*1000,3)

    def return_home(self):
        self.notify("Returning","Wait for the level pose")
        session = self.session(returning=True)
        back = Return(self.home)
        for _,deadline in self.windows():
            row = session.cycle(back,back.choose,deadline=deadline)
            if back.arrived(row):
                self.returned_at = row["ack"]
                return True
            if len(session.log)>=60:
                error = np.rad2deg(np.abs(np.array(row["q"][:5])-self.home))
                raise RuntimeError(f"Return missed by {max(error):.1f}° on axis {1+int(np.argmax(error))}. "
                                   "Holding. Clear the path and press Ready to retry.")
        return False

    def snapshot(self,trial,sampled):
        """Use only marks that were available by this feedback sample."""
        data = {k:[r for r in rows if r["stamp"]<=sampled and r.get("processed",0.)<=sampled]
                for k,rows in self.feed.read().items()}
        check(data,sampled,fast=self.feed.fast)
        if trial.views.changed(data,waiting=trial.active is None):
            self.notify("Finding paddle","Acquiring the new table view")
            if trial.active is None:
                raise IdleGap()
            raise EndTrial("Camera reference changed")
        return data

    def play(self,store,*,comparison=False):
        session = self.session()
        session.idle_readback = True
        # Don't interpolate a new exposure against feedback from the last drop.
        rig = self.rig
        if isinstance(rig,Desk):
            # Reacquire after each return, never carry a stale pixel origin.
            since = self.returned_at if self.reactive else None
            for data,_ in self.windows():
                try:
                    rig = Desk.acquire(rig.arm,self.home,data,rig.key[1],since=since)
                except ValueError:
                    self.notify("Finding paddle","Keep the whole paddle face in view. Waiting in hold.")
                    continue
                self.returned_at = None
                break
            else:
                return False
        else:
            rig.encoders.clear()
        trial = Attempt(session,rig,self.model,self.role,self.clock(),memory=store.memory)
        note = ""
        if trial.desk and self.role=="pan":
            trial.frames.use_pause()
            trial.frames.use_edge(enabled=self.pitch_weight==0.,grip=True,reactive=self.reactive,
                                  grip7=self.reactive7)
            session.retain_profiles = self.continuous
            session.flexible_wait = self.reactive
            if self.reactive:
                session.interrupted = lambda: self.stop.is_set() or self.reset.is_set()
            if not comparison:
                # Keep only pre-hold outline measurements for post-hold replay.
                references = []
                if isinstance(rig,Desk):
                    for row in data["table"][-10:]:
                        if since is not None and row["stamp"]<=since:
                            continue
                        marks = row.get("registered",row)
                        if marks.get("scene")==rig.scene:
                            references.append(dict(blade=marks.get("blade"),shape=marks.get("shape")))
                trial.frames.profile_comparison = ProfileComparison(
                    trial.frames.track.blade,trial.frames.track.enabled,references=references,
                    grip=True)
            if self.reactive:
                trial.use_relay(reactive=True,continuous=True)
            elif self.predictive:
                trial.use_relay(predictive=True,continuous=self.continuous)
            else:
                trial.use_relay()
            trial.start_stroke()
            trial.pitch_weight = self.pitch_weight
            trial.follow_rise()
            trial.use_follow_through()
            if trial.lift_range is not None:
                trial.equilibrium = Equilibrium(translate=False,trim=True)
                trial.compare_lift()
                trial.use_window(None if comparison else self.response_prior)
                trial.use_unload(rebound=True,reuse=True,ascent=True)
                if self.strong_wrist:
                    drive = "drive3" if self.predictive else "drive2"
                    if self.reactive:
                        drive = "measured2"
                    trial.use_strong_wrist(profile=drive if self.drive_opening else "maximum1")
                    if self.reactive:
                        trial.use_damping(smooth=True)
                        trial.use_rise_drive(unload=True)
                note = lift_note(trial.home,trial.limits)
            if self.reactive7:
                from scripts.continual.bounce_lateral7 import handle_direction
                tip = handle_direction([r for r in data["table"] if since is None or r["stamp"]>since])
                trial.use_reactive7(tip)
                if self.reactive8 and trial.lift_range is not None:
                    trial.use_reactive8()
                note += ("  Tip right" if tip==1 else "  Tip left" if tip==-1 else "  No side cue")
        learner = trial.drop.learner
        refresh = trial.desk and trial.frames.latest_wrist
        trial.managed_wait = refresh
        locks = []
        last_lock = False
        low = False
        def latest(sampled):
            return self.snapshot(trial,sampled)
        reason = "Hold"
        ring = guide(rig.blade,suggested_height(data["table"])) if refresh else None
        sight = ColorGuide(ring,rig.blade) if ring is not None else None
        if sight is not None:
            trial.frames.preview = sight
        try:
            if refresh:
                self.feed.colors = ()
            for data,deadline in self.windows(trial if refresh else None):
                if self.reset.is_set():
                    self.reset.clear()
                    reason = "Manual return"
                    return True
                if trial.desk and rig.changed(data,waiting=trial.active is None):
                    # Never treat a new image origin as a falling ball. An
                    # idle attempt can reacquire without a motor exchange.
                    reason = "Camera reference changed"
                    self.notify("Finding paddle","Acquiring the new table view")
                    return trial.active is not None
                before = trial.active
                row = trial.cycle(latest if refresh else data,deadline)
                if row is None:  # A suppressed status is not a command exchange.
                    continue
                if refresh:
                    pair = trial.frames.palette.pair if trial.frames.palette else None
                    searching = trial.active is None and not trial.frames.locked(row["sampled"])
                    self.feed.colors = pair or (() if searching else None)
                if trial.active is None:
                    if trial.desk:
                        locked = trial.frames.locked(row["sampled"])
                        if locked!=last_lock:
                            locks.append([row["sampled"],locked])
                        adjusted = sight is not None and sight.update(trial.samples,trial.marks,locked)
                        if adjusted:
                            ring = sight.ring
                            trial.guide_change = sight.changed
                        was_low = low
                        low = not locks and low_hold(ring,rig.blade,trial.samples,trial.marks,row["sampled"])
                        changed = locked!=last_lock or adjusted or low!=was_low
                        if len(session.log)==5 or (len(session.log)>5 and changed):
                            if ring is not None:
                                self.feed.drop_ring = (rig.scene,ring,locked)
                            if locked:
                                self.notify("Drop now",f"Attempt {self.number+1}   ·   Let go from still over center\n"
                                            f"Lowering the ball can trigger a stroke.  {note}")
                            else:
                                hint = ("Hold still near the dashed ring. Wait for Drop now."
                                        if ring is not None else "Hold the ball over center in both views.")
                                if adjusted:
                                    hint = "No wrist detection. Hold near the lower ring. Wait for Drop now."
                                elif low:
                                    hint = "Ball too low. Raise it to the dashed ring and wait for Drop now."
                                elif last_lock:
                                    hint = "Lost the hold. Show the ball again and wait for Drop now."
                                    carry = trial.frames.carry
                                    if carry and carry.rejected==trial.samples[-1]["stamp"]:
                                        hint = "Motion above the ball. Hold still again and wait for Drop now."
                                self.notify("Show ball",hint+"\n"+note)
                        last_lock = locked
                    elif len(session.log)==5:
                        progress = "Fresh table start" if comparison else f"{learner.model.n:,} saved motor updates"
                        self.notify("Drop now",f"Attempt {self.number+1}   ·   {progress}")
                    if renew(trial,row["sampled"]):
                        reason = "Waiting window ended"
                        if refresh and locked:
                            self.notify("Finding paddle","Refreshing the view. Wait for Drop now.")
                        return False
                    continue
                if before is None:
                    clips = getattr(self.feed,"clips",None)
                    if clips is not None:
                        clips.triggered(trial.active)
                    if ring is not None:
                        self.feed.drop_ring = None
                    self.number += 1
                store.update(learner,row["ack"])
                if before is None or len(session.log)%6==0:
                    delta = np.rad2deg(np.array(row["issued"][:5])-self.home)
                    values = "   ".join(f"{v:+.1f}" for v in delta)
                    self.notify("Playing",f"Attempt {self.number}   ·   {learner.model.n:,} motor updates\n"
                                f"Joint targets from home (°)    {values}")
            return False
        except IdleGap:
            # No action was taken or pending. Reopen the observation window.
            reason = "Idle gap"
            if refresh and last_lock:
                self.notify("Finding paddle","Checking the camera feed. Wait for Drop now.")
            return False
        except EndTrial as exc:
            reason = str(exc)
            if reason in ("Time limit","Optical stream expired","Camera reference changed",
                          "Timing discontinuity"):
                return True
            raise
        except BaseException as exc:
            reason = type(exc).__name__
            raise
        finally:
            if refresh:
                self.feed.colors = None
            if ring is not None:
                self.feed.drop_ring = None
            if refresh and trial.active is None and not comparison:
                if locks or self.reactive:
                    save_wait(trial,locks,reason,self.root)
                if trial.frames.profile_comparison is not None:
                    trial.frames.profile_comparison.clear()
            if trial.active is not None:
                # On a stop, request hold before doing any blocking I/O.
                try:
                    session.hold()
                finally:
                    store.update(learner,self.clock(),final=True)
                    if not comparison and trial.window is not None and trial.window.samples:
                        self.response_prior = trial.window.export()
                    if trial.stroke8 is not None:
                        from scripts.continual.bounce_response8 import update
                        self.pitch_weight = update(self.pitch_weight,session.log,trial.active)
                    elif trial.pitch_weight is not None:
                        weight = strength(initial_response(session.log,trial.active))
                        if weight is not None:
                            self.pitch_weight = weight
                    folder = store.path.parent if comparison else self.root
                    self.recorder(trial,reason,demo=False,root=folder/"drops")

    def run(self,home,store,*,comparison=False):
        # A new Ready pose can have different loading. Relearn its early
        # response from normal drops, independently of the persistent inverse.
        self.pitch_weight = 0.
        self.response_prior = None
        self.home = np.asarray(home,float).copy()
        if self.home.shape!=(5,) or not np.isfinite(self.home).all():
            raise ValueError("Invalid drop pose")
        try:
            returning = True
            while not self.stop.is_set():
                if returning and not self.return_home():
                    break
                if comparison:
                    path = store.path.parent/"comparison"/f"{time.time_ns()}.npz"
                    with Checkpoints(path,store.key,committed=self.committed) as separate:
                        returning = self.play(separate,comparison=True)
                else:
                    returning = self.play(store)
        finally:
            self.follower.pause()

    def checkpoints(self,q):
        probe = Encounter(self.model,q,self.role)
        key = identity(self.cart.profile["id"],probe.learner)
        store = Checkpoints(self.root/key/"learner.npz",key,committed=self.committed)
        if store.memory is not None:
            # Validate dimensions against the current player before arming.
            Encounter(self.model,q,self.role,memory=store.memory)
        return store
