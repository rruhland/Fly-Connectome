"""One attended control session inside an existing Sandbox motor owner.

No serial discovery, connection, arming, retry, heartbeat or release here.
The owner calls cycle on its control thread and hold when leaving that mode.
"""
from dataclasses import replace
import time

import numpy as np

from .bridge import JOINTS, joint_target
from scripts.continual.bounce_body import vector
from scripts.continual.bounce_pipeline import idle_interval,retain_profile


def drive_profile(session):
    """Copy available numeric Sandbox diagnostics without another bus read."""
    cached = getattr(session.follower,"motor_configuration",{})
    registers = {}
    for key in ("P_Coefficient","I_Coefficient","D_Coefficient","Minimum_Startup_Force",
                "CW_Dead_Zone","CCW_Dead_Zone","Velocity_Unit_Factor","Maximum_Velocity_Limit",
                "Maximum_Acceleration","Acceleration_Multiplier","Max_Torque_Limit"):
        row = cached.get(key)
        if isinstance(row,dict) and all(isinstance(row.get(j),(int,np.integer)) for j in JOINTS):
            registers[key] = [int(row[j]) for j in JOINTS]
    return dict(joints=list(JOINTS),requested_caps_raw=[session.settings.output_for(j) for j in JOINTS],
                requested_speed_raw=session.settings.speed_raw,connection_registers=registers)


class IdleGap(Exception):
    """Discard stale pre-release observations while the same target is held."""


def verified_interval(previous,row):
    """One suppressed status and a separate, fresh read of the unchanged goal."""
    gap = row["verified_gap"]
    if (not isinstance(gap,dict)
            or set(gap)!={"joint","outcome","checks","ref","output_caps_raw","start","sampled","deadline"}
            or any(type(gap[k]) not in (float,int) for k in ("start","sampled","deadline"))):
        return False
    return (previous is not None and not previous["late"]
            and (previous["wrote"] or previous.get("retained"))
            and previous["ack"]<=gap["start"]<gap["sampled"]<gap["deadline"]
            and gap["deadline"]<=gap["start"]+.050000001
            and .035<=gap["sampled"]-gap["start"]<.050
            and .055<gap["sampled"]-previous["sampled"]<=.075
            and .016<=row["sampled"]-gap["sampled"]<=.040
            and gap["sampled"]<=row["start"]<=row["sampled"]<=row["start"]+.016
            and previous["issued"]==gap["ref"]==row["ref"]
            and previous.get("output_caps_raw")==gap["output_caps_raw"]==row.get("output_caps_raw")
            and not row.get("temperature_verification")
            and gap["joint"] in JOINTS and gap["outcome"]=="verified_outlier"
            and type(gap["checks"]) is int and gap["checks"]==3)


def verification_counts(follower):
    """Summarize completed owner checks. No extra serial reads or retries."""
    health = getattr(follower,"last_health",None)
    if not isinstance(health,dict) or health.get("phase")!="validated":
        return []
    checks = health.get("temperature_verification")
    if not isinstance(checks,dict):
        return []
    return [dict(joint=joint,outcome=detail["outcome"],checks=len(detail["confirmations_c"]))
            for joint,detail in checks.items() if joint in JOINTS and isinstance(detail,dict)
            and isinstance(detail.get("outcome"),str)
            and isinstance(detail.get("confirmations_c"),list)]


class Session:
    """An already-held PreviewFollower with the LeLab CartesianPath profile."""

    def __init__(self, follower, cartesian, settings, *, clock=time.perf_counter, idle_readback=False):
        if not cartesian.profile or not cartesian.profile.get("verified"):
            raise ValueError("Use the owner's verified encoder alignment")
        self.follower = follower
        self.cart = cartesian
        self.profile = cartesian.profile["id"]
        self.settings = settings
        self.clock = clock
        self.idle_readback = idle_readback
        self.retain_profiles = False
        self.flexible_wait = False
        self.stopped = False
        self.last = None
        self.interval_fault = None
        self.pending_verified = None
        self.interrupted = None
        self.log = []

    def hold(self):
        if not self.stopped:
            self.stopped = True
            self.follower.pause()

    def cycle(self, learner, choose, *, deadline):
        """Observe once, obtain an increment, confirm the rounded reference.

        choose(q, ref) receives calibrated radians and returns five normalized
        command increments. Deadline is the owner's absolute monotonic time.
        No optical tracker can start this session or trigger a command.
        """
        if self.stopped:
            raise RuntimeError("Session ended")
        f = self.follower
        start = self.clock()
        try:
            if not np.isfinite(deadline) or start >= deadline:
                raise TimeoutError("Missed command window")
            if (set(f.owned) != set(JOINTS) or f.moving or f.following or
                    not self.cart.profile or self.cart.profile["id"] != self.profile):
                raise RuntimeError("Check ownership, mode or alignment")
            actual = f.holding_status()
            sampled = self.clock()
            ref = f.holding_targets.copy()
            q = np.asarray(self.cart.q_from_raw(actual))
            anchor = np.asarray(self.cart.q_from_raw(ref))
            gap = self.last is not None and not .016 <= sampled-self.last <= .055
            checks = verification_counts(f) if sampled-start>.030 else None
            pending = self.pending_verified
            resume = None
            if pending is not None:
                if self.interrupted():
                    return None
                resume = dict(start=start,sampled=sampled,ref=anchor.tolist(),q=q.tolist(),
                              output_caps_raw=[f.applied_output_caps[j] for j in JOINTS],
                              verified_gap=pending)
                if (f.last_health.get("phase")!="validated" or f.last_health.get("temperature_verification")
                        or not verified_interval(self.log[-1],resume) or self.clock()>=deadline):
                    raise RuntimeError("Fresh feedback failed after verified gap")
                learner.resume_verified(resume)
                self.pending_verified = None
                gap = False
            waiting = (gap and self.flexible_wait and self.idle_readback and learner.active is None
                       and self.log and idle_interval(self.log[-1],anchor,sampled))
            if gap and not waiting:
                # No write or acknowledgement took place on this read.
                # Preserve the missing interval separately from motor replay.
                self.interval_fault = dict(previous=self.last,start=start,sampled=sampled,
                                           interval_ms=1000*(sampled-self.last),
                                           status_ms=1000*(sampled-start))
                if checks:
                    self.interval_fault["temperature_verification"] = checks
                if self.idle_readback and learner.active is None:
                    raise IdleGap()
                if (self.interrupted is not None and self.retain_profiles and self.log
                        and learner.can_resume_verified() and checks and len(checks)==1
                        and len(f.last_health["temperature_verification"])==1
                        and checks[0]["outcome"]=="verified_outlier" and checks[0]["checks"]==3
                        and .035<=sampled-start<.050 and .055<sampled-self.last<=.075
                        and anchor.tolist()==self.log[-1]["issued"]
                        and self.log[-1].get("output_caps_raw")==[f.applied_output_caps[j] for j in JOINTS]
                        and not self.interrupted() and self.clock()<deadline):
                    self.pending_verified = dict(start=start,sampled=sampled,deadline=deadline,
                        ref=anchor.tolist(),output_caps_raw=self.log[-1]["output_caps_raw"],**checks[0])
                    return None
                learner.reset()
            self.last = sampled
            learner.observe(2*len(self.log),q[:5],anchor[:5])
            sensed = self.clock() if self.retain_profiles else None
            requested = vector(choose(q[:5].copy(),anchor[:5].copy()))
            chosen = self.clock() if self.retain_profiles else None
            if np.max(abs(requested)) > .8:
                raise ValueError("Outside the joint action range")
            target = joint_target(anchor,requested,learner.stride,self.cart.context()["joint_limits"])
            raw = self.cart.raw_from_q(target)
            raw["gripper"] = ref["gripper"]
            caps = f.applied_output_caps
            settings = replace(self.settings,
                output_limit=min(self.settings.output_limit,*(caps[j] for j in JOINTS[:5])),
                gripper_output_limit=min(self.settings.output_for("gripper"),caps["gripper"]))
            before_write = self.clock()
            # holding_status just verified the six device goals. Waiting for
            # a drop needs no repeated profile write or second verification.
            idle = (self.idle_readback and learner.active is None and
                    not requested.any() and raw==ref)
            if not idle and before_write >= deadline:
                raise TimeoutError("Expired before output")
            retained = (self.retain_profiles and not idle and learner.active is not None
                        and bool(self.log) and retain_profile(f,settings,raw,anchor,self.log[-1],JOINTS))
            if resume is not None and not retained:
                raise RuntimeError("Expected unchanged verified profile after gap")
            if not idle and not retained:
                if self.retain_profiles and self.clock()>=deadline:
                    raise TimeoutError("Expired before output")
                f.stream_policy_pose(raw,settings,verify=True)
            end = self.clock()
            issued = np.asarray(self.cart.q_from_raw(raw))
            learner.acknowledge(issued[:5])
            row = dict(start=start,sampled=sampled,before_write=before_write,ack=end,
                       q=q.tolist(),ref=anchor.tolist(),request=requested.tolist(),
                       issued=issued.tolist(),late=not idle and end>deadline,wrote=not idle and not retained)
            if self.retain_profiles:
                row.update(sensed=sensed,chosen=chosen)
            if waiting:
                row["idle_gap"] = True
            if checks:
                row["temperature_verification"] = checks
            if retained:
                row["retained"] = True
            if resume is not None:
                row["verified_gap"] = pending
                self.interval_fault = None
            if not idle:
                # LeLab has already verified these limits, including any
                # reduction to the lowest available cap on the five axes.
                row["output_caps_raw"] = [int(f.applied_output_caps[j]) for j in JOINTS]
            self.log.append(row)
            if row["late"]:
                raise TimeoutError("Command acknowledged late")
            return row
        except IdleGap:
            self.stopped = True
            raise
        except BaseException:
            learner.reset()
            self.hold()
            raise
