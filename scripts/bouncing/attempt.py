"""An operator-started, single-release trial on an already held follower."""
import numpy as np

from scripts.continual.bounce_range import Range
from scripts.continual.bounce_pan import Pan
from scripts.continual.bounce_sweep import Sweep
from scripts.continual.bounce_feedback import Feedback
from scripts.continual.bounce_anchor import WarmFlight
from scripts.continual.bounce_opening import descending, drive
from scripts.continual.bounce_staggered import staggered
from scripts.continual.bounce_release import Descent
from .encounter import Encounter, RANGE_ROLES, PAN_ROLES, FEEDBACK_ROLES, LAST_ROLES
from .feed import Frames
from .desk import Desk, DeskFrames


class EndTrial(Exception):
    """Return the operator to hold, with no restart on the next sighting."""


class Attempt:
    """The owner supplies the session and calls one cycle per actual exchange."""
    def __init__(self, session, views, model, role, start, *, memory=None):
        if role not in ("hold","reset","frozen","compete","issued","cold",*RANGE_ROLES):
            raise ValueError("Unknown trial role")
        if not isinstance(views,Desk) and (views.moved or views.fit is None or
                                           views.key not in (("auto",False),("auto",True))):
            raise ValueError("Use a fitted Auto survey")
        self.session, self.views = session, views
        cart = session.cart
        q = np.array(cart.q_from_raw(session.follower.holding_targets)[:5])
        limits = np.asarray(cart.context()["joint_limits"][:5])
        self.setup(model,q,role,start,limits,views.roll,views.arm.pose(q)[0,:3]+[0.,0.,.026],
                   memory=memory)
        if isinstance(views,Desk):
            self.use_desk(views.blade,views.key[1])

    def setup(self, model, q, role, start, limits, roll, center, *, memory=None):
        self.limits = limits
        self.initial_memory = memory
        self.drop = Encounter(model,q,role,roll=roll,limits=limits,memory=memory)
        self.center = center
        self.depth = None
        self.pan = None
        self.feedback = Feedback(previous_only=role in LAST_ROLES.values()) if role in FEEDBACK_ROLES else None
        self.substitutions = []
        self.wrist_only = False
        self.stride = self.drop.learner.stride
        self.home = q
        self.frames = Frames(start)
        self.desk = False
        self.pitch_weight = None
        self.pitch_projection = None
        self.opening = None
        self.opening_profile = None
        self.opening_used = False
        self.staggered = False
        self.return_cue = None
        self.contrast = None
        self.stroke_origin = False
        self.start_advance = None
        self.follow = None
        self.window = None
        self.lift_range = None
        self.equilibrium = None
        self.samples = []
        self.marks = []
        self.last_feedback = None
        self.active = None
        self.start = start
        self.managed_wait = False
        self.prior = None
        self.ended = False
        self.clips = 0
        self.local_descent = None
        self.drop_cue = None
        self.relay = None
        self.intercept = None
        self.continuous = False
        self.reactive = False
        self.damping = None
        self.rise_drive = None
        self.unstick = None
        self.flow = None
        self.reacquire = None
        self.lateral = None
        self.stroke8 = None
        self.verified_restart = None
        self.last_pair = None
        self.held = []

    def use_desk(self,blade,fast):
        from scripts.continual.bounce_desk import advance_contact
        self.desk = True
        self.frames = DeskFrames(blade,self.start)
        if self.drop.role in PAN_ROLES:
            advance_contact(self.drop.player,3 if fast else 4)

    def use_follow_through(self):
        from scripts.continual.bounce_lift_range import FixedRange
        # Check the local SO-101 convention at the chosen drop pose.
        # Never apply it to an axis with the opposite lifting direction.
        if np.all(self.drop.player.arm.tangent(self.home)[2,1:4]<0.):
            self.lift_range = FixedRange()

    def use_relay(self,*,predictive=False,continuous=False,reactive=False):
        """Keep wrist-only estimates out of the optical measurement stream."""
        from scripts.continual.bounce_relay import Relay
        if (not self.desk or not self.frames.latest_wrist or self.drop.reads
                or self.drop.role!="pan" or self.relay is not None):
            raise ValueError("Expected a fresh desk PAN attempt with paired marks")
        if predictive or reactive:
            self.reactive = reactive
            self.continuous = continuous
            if continuous:
                from scripts.continual.bounce_flow import Flow
                self.flow = Flow()
            from scripts.continual.bounce_flight_bridge import FlightBridge
            from scripts.continual.bounce_intercept_live import Intercept
            from scripts.continual.bounce_reacquire import Reacquire
            if reactive:
                from scripts.continual.bounce_measured import Measured
                self.relay = self.drop.clock = Measured()
            else:
                self.relay = self.drop.clock = FlightBridge()
                self.intercept = Intercept()
            self.reacquire = Reacquire(wrist_times=self.frames.wrist_times if continuous else None)
        else:
            self.relay = self.drop.clock = Relay()

    def compare_lift(self):
        """Read both inverse proposals before applying the usual desk limits."""
        from scripts.continual.bounce_clearance import Contrast
        if (not self.desk or self.drop.role!="pan" or self.lift_range is None or
                self.drop.reads or self.contrast is not None):
            raise ValueError("Expected a new desk PAN attempt with known lift direction")
        self.contrast = Contrast(self.drop.learner,"up")

    def start_stroke(self,*,origin=True,advance=0.):
        """Configure the first response before consuming any optical readouts."""
        from scripts.continual.bounce_stroke import start_earlier
        if (not self.desk or self.drop.role not in PAN_ROLES or self.drop.reads
                or self.start_advance is not None):
            raise ValueError("Expected a fresh desk player")
        start_earlier(self.drop.player,advance)
        self.stroke_origin = origin
        self.start_advance = advance

    def follow_rise(self,*,recheck=None):
        """Retain pooled confidence on slow starts. Retime later approaches."""
        from scripts.continual.bounce_follow import Follow
        from scripts.continual.bounce_stroke import refresh_camera
        if not self.desk or self.drop.role!="pan" or self.drop.reads or self.follow is not None:
            raise ValueError("Expected a new desk PAN attempt")
        if recheck is None:
            if self.pitch_weight is None:
                raise ValueError("Expected pitch response")
            recheck = not refresh_camera(self.pitch_weight)
        if recheck:
            self.drop.learner.recheck()
        self.follow = Follow(self.drop.player,self.samples,0. if self.reactive else 4.)

    def reset(self):
        # Session calls reset for a timing gap as well as on exceptions.
        self.ended = True
        self.drop.learner.reset()

    def can_resume_verified(self):
        return (self.reactive and self.continuous and self.active is not None
                and getattr(self.damping,"profile",None)=="glide1"
                and self.verified_restart is None and self.reacquire.since is None
                and self.window.samples>=3 and self.opening.steps>=2
                and self.unstick is not None and not self.unstick.engaged)

    def resume_verified(self,row):
        """Drop pending temporal labels, never the completed inverse fits.

        The first fresh read retains the current goal. Resume optical control
        only after the existing reacquisition path sees fresh measured motion.
        """
        if "verified_gap" not in row:
            return
        if not self.can_resume_verified():
            raise ValueError("Unexpected verified restart")
        self.verified_restart = self.reacquire.since = row["sampled"]
        self.drop.learner.reset()
        self.drop.previous = None
        self.frames.after = max(self.frames.after,row["verified_gap"]["sampled"])
        self.relay.samples.clear()
        self.relay.pending = self.relay.table = None
        self.rise_drive.clear()
        if self.stroke8 is not None:
            self.stroke8.pause()
        self.unstick.near = None
        w = self.window
        # Rebase the bank on measured travel with the same physical origin.
        # No simulated steps or velocity estimates bridge this gap.
        w.q[:] = np.degrees((np.asarray(row["q"][:5])-w.origin)[1:4])
        w.velocity.fill(0.)
        w.queue[:] = np.degrees((np.asarray(row["ref"][:5])-w.home)[1:4])

    def acknowledge(self, issued):
        if self.active is not None:
            self.drop.learner.acknowledge(issued)
            if self.window is not None:
                self.window.acknowledge(issued)

    def use_window(self,prior=None):
        """Estimate follow-up lead on a fresh attempt with known lift direction."""
        from scripts.continual.bounce_window import Window
        if (self.follow is None or self.lift_range is None or self.window is not None
                or self.drop.reads or not self.desk):
            raise ValueError("Expected a new desk follow-up clock")
        tangent = self.drop.player.arm.tangent(self.home)
        self.window = Window(self.home,self.limits,tangent,prior)

    def use_unload(self,*,rebound=False,reuse=False,ascent=False):
        """Recover after release and optionally on subsequent visible descents."""
        from scripts.continual.bounce_rebound import Rebound
        from scripts.continual.bounce_reuse import Reuse
        from scripts.continual.bounce_unwind import Early
        if self.pitch_projection is not None or self.drop.reads or self.window is None:
            raise ValueError("Expected a new desk response window")
        args = self.window,self.follow,self.center,lambda:self.session.last
        if reuse and not rebound:
            raise ValueError("Opening lift reuse requires rebound timing")
        if self.reactive:
            from scripts.continual.bounce_measured import FeedbackPitch
            self.pitch_projection = FeedbackPitch(*args,self.marks)
        elif ascent:
            from scripts.continual.bounce_ascent import Recent
            if not reuse or not self.frames.latest_wrist:
                raise ValueError("Ascent requires lift reuse and dated desk marks")
            self.pitch_projection = Recent(*args,self.marks,self.frames.wrist_times)
        elif rebound:
            projection = Reuse if reuse else Rebound
            self.pitch_projection = projection(*args)
        else:
            self.pitch_projection = Early(*args,fixed=True)

    def use_strong_wrist(self,*,profile="maximum1"):
        """Select a replayable first-step profile for a new desk attempt."""
        from scripts.continual.bounce_advance import Advance
        from scripts.continual.bounce_ascent import Recent
        from scripts.continual.bounce_measured import FeedbackPitch
        if (type(self.pitch_projection) is not (FeedbackPitch if self.reactive else Recent)
                or self.drop.reads or self.opening is not None):
            raise ValueError("Strong wrist requires a new ascent controller")
        if (profile not in ("maximum1","drive1","drive2","drive3","measured1","measured2")
                or (profile in ("measured1","measured2"))!=self.reactive):
            raise ValueError("Invalid strong wrist profile")
        if profile=="drive3":
            from scripts.continual.bounce_return_cue import ReturnCue
            if self.intercept is None:
                raise ValueError("Expected predictive tracking for timed returns")
            self.return_cue = ReturnCue()
        mode = "graded" if profile in ("drive3","measured1","measured2") else "maximum"
        self.opening = Advance(self.pitch_projection,self.window,mode=mode)
        self.opening_profile = profile

    def use_damping(self,*,smooth=False):
        from scripts.continual.bounce_damping import Damping
        from scripts.continual.bounce_glide import Glide
        if (self.opening_profile not in ("measured1","measured2") or self.window is None
                or self.damping is not None or self.drop.reads):
            raise ValueError("Damping needs a fresh measured stroke")
        if smooth and self.opening_profile!="measured2":
            raise ValueError("Smooth motion requires reactive two-view confirmation")
        self.damping = Glide() if smooth else Damping()
        self.pitch_projection.short_rise = smooth

    def use_rise_drive(self,*,unload=False):
        from scripts.continual.bounce_rise_drive import RiseDrive,Unload
        if self.damping is None or self.rise_drive is not None or self.drop.reads:
            raise ValueError("Height feedback requires a fresh damped stroke")
        self.rise_drive = RiseDrive(self.drop.goal.target)
        if unload:
            self.unstick = Unload()

    def use_reactive7(self,tip):
        """Opt in as one replayable profile after configuring the reactive stroke."""
        from scripts.continual.bounce_lateral7 import Lateral
        from scripts.continual.bounce_reacquire7 import Reacquire7
        from scripts.continual.bounce_smooth7 import Coordinated
        if (not self.reactive or not self.continuous or self.drop.reads or not self.frames.grip7
                or self.lateral is not None or (self.lift_range is not None and
                (getattr(self.damping,"profile",None)!="glide1" or self.unstick is None))):
            raise ValueError("Expected a fresh Reactive 7 attempt")
        self.reacquire = Reacquire7(wrist_times=self.frames.wrist_times)
        self.lateral = Lateral(tip,self.frames.track.blade,self.drop.player.arm.tangent(self.home))
        if self.damping is not None:
            self.damping = Coordinated()

    def use_reactive8(self):
        """Keep the same release, gap and side observation paths as Reactive 7."""
        from scripts.continual.bounce_stroke8 import Stroke8
        if (self.lateral is None or self.damping is None or self.drop.reads
                or self.stroke8 is not None):
            raise ValueError("Expected a fresh coordinated lift")
        self.damping = self.stroke8 = Stroke8()

    def reconstruct(self,t,blade,pair):
        if self.desk:
            return self.frames.point(t,blade,pair,self.center)
        fixed = None
        self.wrist_only = False
        if self.drop.role in PAN_ROLES:
            if self.pan is None:
                tracker = Sweep if self.drop.role=="sweep" else Pan
                self.pan = tracker(self.views.fit.fixed)
            q = self.views.position(t)
            if q is None:
                return None
            fixed = self.pan.observe(t,self.views.arm.pose(q)[0],blade)
            if fixed is None:
                # Keep a valid wrist observation while the table bearing
                # changes. A single view cannot trigger a release.
                self.wrist_only = True
                blade,pair = None,(None,pair[1])
        if all(x is None for x in pair):
            return None
        try:
            point,_,_ = self.views.locate(t,blade,pair,fixed=fixed)
        except ValueError:
            if self.views.moved:
                raise EndTrial("Camera survey changed")
            return None
        offset = point-self.center
        if -.09 < offset[2] < .55 and np.linalg.norm(offset[:2]) < .18:
            return point
        return None

    def measure(self, sampled, q):
        views = self.views
        if not self.desk:
            views.observe(sampled,q)
        # A live desk can snapshot the already processed camera buffers
        # after the encoder read. Never wait for another exposure here.
        data = self.data(self.readout) if callable(self.data) else self.data
        for t,key,blade,_,pair in self.frames.take(data,self.readout):
            if key != views.key:
                if not self.desk:
                    views.moved = True
                raise EndTrial("Camera settings changed")
            if not self.desk and views.position(t) is None:
                continue
            point = self.reconstruct(t,blade,pair)
            self.marks.append([None if x is None else np.asarray(x).tolist() for x in (blade,*pair)])
            yield t, not self.desk and all(x is not None for x in pair), point

    def observe(self, tick, q, reference):
        if self.ended:
            raise EndTrial("Timing discontinuity")
        sampled = self.session.last
        measured = q
        if self.feedback is not None:
            q = self.feedback.observe(measured,reference)
            if self.feedback.mask.any():
                self.substitutions.append(dict(sampled=sampled,axes=np.flatnonzero(self.feedback.mask).tolist(),
                                               estimates=q[self.feedback.mask].tolist()))
        # With the fast desk profile consume every available bracketed
        # exposure now. Frames.take still requires both camera clocks.
        self.streak = self.desk or (self.drop.role in PAN_ROLES and hasattr(self,"views")
                                    and self.views.quality.get("motion_profile")=="streak1")
        self.readout = sampled if self.streak else sampled-.05
        for t,stereo,point in self.measure(sampled,q):
            stereo = stereo and not self.wrist_only
            self.samples.append(dict(stamp=t,sampled=sampled,stereo=stereo,
                                     point=None if point is None else point.tolist()))
            if self.desk:
                if self.active is None and self.drop.reads>=2 and self.frames.track.released:
                    self.active = sampled
                if self.relay is not None and self.active is not None:
                    blade,_,wrist = self.marks[-1]
                    if self.rise_drive is not None:
                        track = self.frames.track
                        self.rise_drive.observe(t,self.marks[-1],track.radius,track.blade[2])
                        if self.unstick is not None:
                            self.unstick.observe(t,self.marks[-1],track.radius,track.blade[2])
                    timing = self.frames.wrist_times[-1]
                    if self.stroke8 is not None:
                        self.stroke8.rebound.observe(t,self.marks[-1],track.radius,
                                                     track.blade[2],point,timing)
                    self.relay.observe(self.frames.track,self.center,t,point,blade,wrist,
                                       None if timing is None else timing[0])
                if point is not None:
                    self.drop.capture(t,point)
                continue
            # Preserve raw triangulation for independent post-trial review.
            if self.drop.role in RANGE_ROLES:
                if self.depth is None:
                    self.depth = Range(self.views.fit.fixed,self.center,adaptive=False)
                if self.pan is not None:
                    self.depth.lens = self.pan.current
                marks = self.marks[-1][1:]
                point = self.depth.observe(t,point,(None,marks[1]) if self.wrist_only else marks)
            if self.active is None and self.drop.reads >= 2 and not self.streak:
                self.release(t,point if stereo else None)
            if (self.pan is not None and self.views.quality.get("profile")=="orange-contact"
                    and self.drop.reads>=2):
                if self.local_descent is None:
                    self.local_descent = Descent(self.pan.current,self.center)
                if self.streak and self.active is None:
                    from scripts.continual.bounce_anchor import DropCue
                    if self.drop_cue is None:
                        self.drop_cue = DropCue(self.center)
                    start = self.drop_cue.observe(t,None if self.wrist_only else marks[0],
                                                  point if stereo else None)
                    if start is not None:
                        point = start
                        self.active = sampled
                cue = self.local_descent
                cue.lens = self.pan.current
                falling = cue.observe(t,None if self.wrist_only else marks[0])
                if stereo and point is not None and np.linalg.norm((point-self.center)[:2])<.085:
                    self.last_pair = t,point.copy()
                if (not self.streak and self.active is None and falling and self.last_pair is not None
                        and 0<t-self.last_pair[0]<=.075 and marks[1] is None):
                    # The falling table mark arrived after a confirmed stereo
                    # sighting, but the second wrist sample blurred. Preserve
                    # lateral position for this one interval only.
                    prior = self.last_pair[1]
                    height = self.center[2]+cue.last[2][2]
                    if abs(prior[2]-height)<.15:
                        point = np.r_[prior[:2],height]
                        self.active = sampled
                if self.active is not None and point is None and sampled-self.active<.09:
                    # Retain Clock's short extrapolation through one blank frame.
                    continue
            self.drop.capture(t,point)
        if self.active is None and self.equilibrium is not None:
            self.equilibrium.hold(measured,reference)
        if self.active is not None:
            if self.drop.policy.tick>=359 or sampled-self.active >= 6:
                raise EndTrial("Time limit")
            if not self.samples or sampled-self.samples[-1]["stamp"] > .2:
                raise EndTrial("Camera feed ended")
            state = self.equilibrium.relative(measured) if self.equilibrium is not None else measured
            if self.feedback is not None and FEEDBACK_ROLES[self.drop.role]!="frozen":
                self.drop.learner.observe(tick,state,reference,valid=~self.feedback.mask)
            else:
                self.drop.learner.observe(tick,state,reference)
            # This can finish the last acknowledged movement even if expiry
            # or a missed deadline prevents any following write.
            self.last_feedback = dict(sampled=sampled,q=measured.tolist(),ref=reference.tolist())
        elif not self.managed_wait and sampled-self.start > 10:
            raise EndTrial("No release observed")

    def release(self,t,point):
        old = self.prior
        self.prior = None
        if point is None:
            return
        relative = point-self.center
        if not (.045 < relative[2] < .45 and np.linalg.norm(relative[:2]) < .085):
            return
        self.prior = (t,point)
        if old is None:
            return
        dt = t-old[0]
        if not .02 <= dt <= .075:
            return
        velocity = (point-old[1])/dt
        if -3.5 < velocity[2] < -.22 and np.linalg.norm(velocity[:2]) < .65:
            self.active = self.session.last

    def choose(self,q,reference):
        if self.active is not None and self.window is not None:
            self.window.observe(q,reference)
            if not self.reactive:
                self.follow.ticks = self.window.lead()
        if self.feedback is not None:
            q = self.feedback.last.copy()
        if self.equilibrium is not None:
            q = self.equilibrium.relative(q)
        if self.active is None:
            if self.drop.reads < 2:
                # Advance the two empty startup slots on real, held exchanges.
                self.drop.reads += 1
                self.drop.choose(q,reference)
                # A loaded pose can differ from the physical reference. The
                # table bus differences two *internal* reference positions.
                # Older recordings used the physical target instead.
                origin = self.drop.player.ref if self.stroke_origin else reference
                self.drop.policy.motor.__self__.sent = origin.copy()
            # A held ball does not accelerate under gravity. Project only
            # once the calibrated drop detector has actually seen descent.
            warm = self.desk or self.local_descent is not None
            position = self.drop.clock.read(self.readout,not warm)
            if self.desk and position is None and self.frames.track.anchor is not None:
                # Keep the last stationary packet through a brief occlusion.
                # No synthetic camera mark or free-fall estimate enters the log.
                if self.readout-self.frames.track.anchor[0]<.18:
                    return np.zeros(5)
            if warm:
                if position is None or self.drop.previous is None:
                    self.held.clear()
                else:
                    self.held.append(np.r_[position,30*(position-self.drop.previous),0.])
                    self.held = self.held[-2:]
            self.drop.previous = position
            return np.zeros(5)
        if self.held:
            player = self.drop.player
            player.flight = WarmFlight(player.flight,self.held)
            self.held = []
        if self.reacquire is None:
            self.drop.read(self.readout)
        else:
            # The physical feedback loop remains live. Pause optical policy
            # ticks during loss, never tell the policy it saw a stationary ball.
            position = self.relay.read(self.readout,True) if self.reacquire.since is None else None
            if position is None:
                restored = self.reacquire.regain(self.readout,self.samples,self.marks,
                                                 self.center,self.frames.track.blade)
                if restored is None:
                    raise EndTrial("Optical stream expired")
                if restored is False:
                    if self.stroke8 is not None:
                        self.stroke8.pause()
                    if self.damping is not None:
                        self.damping.previous = (reference-self.window.home)[1:4].copy()
                    return np.zeros(5)
                self.drop.accept(restored[0],velocity=restored[1])
            else:
                self.drop.accept(position)
        if self.lateral is not None and self.damping is not None:
            self.lateral.observe(self.drop.packet,self.session.last,self.active,self.samples,self.marks)
        action = self.drop.choose(q,reference)
        if self.drop.policy.stop is not None:
            raise EndTrial("Optical stream expired")
        if self.flow is not None and self.window is not None:
            action = self.flow.apply(action,self.drop.player,self.drop.learner,q,
                self.samples,self.center,self.session.last,self.active,self.window.vertical)
        if self.streak and self.drop.role!="reset":
            # Scale the three pitch increments together. The inverse sees
            # actual rounded acknowledgements in the original joint basis.
            cap = np.minimum(.8,np.deg2rad(1.75)/self.stride)
            action = np.clip(action*[1.,2.5,2.5,2.5,1.],-cap,cap)
            if self.desk and self.pitch_weight is not None and self.drop.role in PAN_ROLES:
                from scripts.continual.bounce_pitch import project
                projection = self.opening or self.pitch_projection or project
                action = projection(action,reference-self.home,self.stride,self.pitch_weight)
                if self.rise_drive is not None:
                    action = self.rise_drive.apply(self.readout,action)
                if self.lateral is not None:
                    action = self.lateral.trim(action,self.stride)
                action = np.clip(action,-cap,cap)
                if self.opening_profile in ("drive1","drive2","drive3","measured1","measured2") and self.opening.steps==1:
                    args = self.marks,self.samples,self.frames.wrist_times,self.session.last
                    paired = descending(*args,relative=self.opening_profile!="drive1")
                    if not paired and self.opening_profile=="measured2" and self.session.last==self.active:
                        self.staggered = staggered(*args)
                    if paired or self.staggered:
                        lifted = drive(action,self.stride,self.window.vertical)
                        self.opening_used = bool(np.any(lifted!=action))
                        action = lifted
                if self.intercept is not None and self.window is not None:
                    action = self.intercept.shape(action,reference-self.home,self.stride,
                        self.window.vertical,self.samples,self.center,self.active,
                        self.session.last,self.opening_used)
                if self.return_cue is not None:
                    action = self.return_cue.apply(action,self.samples,self.marks,self.center,
                        self.frames.track.blade,self.session.last,self.active,self.stride,
                        self.pitch_projection.lift[2])
                if self.lift_range is not None:
                    from scripts.continual.bounce_lift_range import follow_through
                    room = self.lift_range.observe(q)
                    if self.equilibrium is not None:
                        room = self.equilibrium.room(room)
                    action = follow_through(action,reference-self.home,self.stride,room)
        # Bound the local trial relative to its initial target, preserving
        # continuous direct increments and the unchanged gripper.
        offset = reference-self.home
        radius = np.deg2rad(8.)
        low = np.maximum(self.limits[:,0]-reference,-radius-offset)
        high = np.minimum(self.limits[:,1]-reference,radius-offset)
        bounded = np.clip(action,low/self.stride,high/self.stride)
        self.clips += int(np.any(bounded!=action))
        if self.unstick is not None:
            unwind = self.unstick.apply(self.readout,self.active,offset,
                                        np.radians(self.window.measured),self.window.vertical)
            if self.stroke8 is not None:
                self.stroke8.unloading = unwind is not None
            if unwind is not None:
                bounded = np.clip(np.clip(unwind,low,high)/self.stride,-.8,.8)
        if self.damping is not None:
            stride = self.stride[1:4]
            if getattr(self.damping,"profile",None)=="glide1":
                pitch = self.damping.shape(
                    bounded[1:4]*stride,(reference-self.window.home)[1:4],
                    self.window.vertical,self.samples,self.marks,self.frames.track.blade[2],
                    self.session.last,self.active)
                bounded[1:4] = np.clip(np.clip(pitch,low[1:4],high[1:4])/stride,-.8,.8)
            bounded[1:4] = self.damping.apply(
                bounded[1:4]*stride,(reference-self.window.home)[1:4],
                np.radians(self.window.measured),self.window.vertical)/stride
            if self.lateral is not None:
                bounded = np.clip(np.clip(bounded,low/self.stride,high/self.stride),-.8,.8)
        return bounded

    def cycle(self, data, deadline):
        self.data = data
        try:
            return self.session.cycle(self,self.choose,deadline=deadline)
        finally:
            if callable(data):
                self.data = None  # Do not retain the owner's live observation callback.
