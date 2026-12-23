"""Attended practice. Default checks only the cameras and the table memory."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from scripts.continual.bounce_arc import report as desk_arcs
from scripts.continual.bounce_chord import report as optical_response
from scripts.continual.bounce_sideways import report as roll_comparison
from scripts.continual.bounce_pitch import response
from scripts.continual.bounce_equilibrium import Equilibrium
from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_contact import candidates
from scripts.continual.bounce_compete import Memory
from scripts.continual.bounce_mount import Mounted
from scripts.continual.bounce_motion import motion_report
from scripts.continual.bounce_release import Descent
from scripts.continual.bounce_rig import Rig
from scripts.continual.bounce_survey import Lens
from .attempt import Attempt, EndTrial
from .bridge import JOINTS
from .control_score import build
from .encounter import RANGE_ROLES, FEEDBACK_ROLES
from .feed import Feed, Frames, collect
from .identify import attended, profile, tracks
from .learner import CL694
from .live_rig import LiveRig
from .sandbox_stream import Session, drive_profile

clock = time.perf_counter
ROLES = {"PASSIVE":"hold","DROP":"compete","FROZEN":"frozen","CL694":"reset",
         "RANGE":"range","RANGE-FROZEN":"range_frozen","RANGE-COLD":"range_cold",
         "PAN":"pan","PAN-FROZEN":"pan_frozen","PAN-COLD":"pan_cold","SWEEP":"sweep"}


def initial_response(rows,active):
    """Never pair an opening command with feedback after a verified gap."""
    for i,row in enumerate(rows):
        if "verified_gap" in row:
            return response(rows[:i],active)
    return response(rows,active)


def check(data, now, *, fast=False):
    for name in ("table","arm"):
        rows = data.get(name) if data else None
        if not rows or not 0 <= now-rows[-1]["stamp"] < .2:
            raise ValueError("Start both cameras in the monitor")
        if rows[-1]["mode"] != "auto" or rows[-1]["fast"]!=fast:
            raise ValueError("Select Auto with fast exposure" if fast else "Select Auto with normal exposure")


def visibility(data):
    """Count actual support for the release and pan estimators, without arming."""
    views = {}
    for key in ("table","arm"):
        rows = data[key]
        seconds = rows[-1]["stamp"]-rows[0]["stamp"]
        views[key] = dict(detector=rows[-1].get("detector"),frames=len(rows),
                          fps=round((len(rows)-1)/seconds,1) if seconds>0 else None,
                          ball=sum(r["ball"] is not None for r in rows),
                          blade=sum(r["blade"] is not None for r in rows))
    aligned = [all(p is not None for p in pair) for _,key,_,_,pair in
               Frames(-np.inf).take(data,np.inf) if key==("auto",False)]
    return dict(views=views,paired=sum(aligned),
                consecutive=sum(a and b for a,b in zip(aligned,aligned[1:])))


def survey(model,follower,cart,feed):
    """Only passive measurements. The operator moves the supported arm."""
    check(feed.read(),clock())
    q = np.array(cart.q_from_raw(follower.holding_status())[:5])
    policy,_ = build(model,q,"reset")
    rig = LiveRig(policy.motor.__self__.player.arm,clock())
    print("Torque off. Support the arm. Vary blade position and angle, then show the ball in both views.")
    while True:
        choice = input("SURVEY for 20 seconds, FIT to finish, anything else to leave > ").strip()
        if choice == "FIT":
            try:
                rig.solve()
            except ValueError as exc:
                print(exc)
                if rig.moved:
                    return
                continue
            print("Survey",rig.status(),"Goal roll correction",round(rig.roll,1),"degrees")
            return rig
        if choice != "SURVEY":
            return
        start = clock()
        frames = Frames(start)
        for i in range(600):
            time.sleep(max(0,start+i/30-clock()))
            actual = follower.holding_status()
            stamp = clock()
            q = np.array(cart.q_from_raw(actual)[:5])
            status = collect(rig,frames,feed.read(),stamp,q)
            if i%60 == 59:
                print("Blade poses",status["blades"],"ball pairs",status["pairs"],
                      "outlines",status["outlines"],flush=True)
        if rig.moved:
            raise ValueError("Camera mode changed. Repeat the survey.")


def optical_report(data,arm):
    """Use only captures paired with logged feedback, after the trial ends."""
    history = list(data["exchanges"])
    if data.get("terminal_feedback"):
        history.append(data["terminal_feedback"])
    times = {r["sampled"] for r in history}
    seen = [r for r in data["samples"] if r["sampled"] in times]
    found = candidates(seen,history,Mounted(arm,data["roll"]))
    return dict(candidates=len(found),
                contact_ms=[round(1000*(e.stamp-data["start"])) for e in found],
                rise_mm=[round(1000*e.height) for e in found],
                off_center_mm=[round(1000*e.radial) for e in found],
                plane_error_mm=[round(1000*e.gap) for e in found])


def save(trial, reason, *, demo, root=Path("runs/practice")):
    """Keep numeric evidence local. Never load these records as motor programs."""
    session = trial.session
    log = session.log
    stats = dict(demo=demo, role=trial.drop.role, end=reason, cycles=len(log),
                 detected_release=trial.active is not None, clips=trial.clips,
                 updates=trial.drop.player.model.n, captures=len(trial.samples))
    if getattr(session,"interval_fault",None) is not None:
        stats["interval_fault"] = session.interval_fault
    if trial.depth is not None:
        stats["range_changes"] = trial.depth.changes
    if trial.pan is not None:
        stats["camera_turns"] = len(trial.pan.updates)
        if trial.drop.role=="sweep":
            stats["followed"] = trial.pan.followed
    if log and not demo:
        stats["cycle_ms_p50_p95"] = np.percentile(
            [1000*(r["ack"]-r["start"]) for r in log],[50,95]).round(2).tolist()
    if log:
        stats["target_span_deg"] = np.rad2deg(
            np.ptp([r["issued"][:5] for r in log],axis=0)).round(2).tolist()
    lenses = [] if trial.desk else [{k:np.asarray(v).tolist() for k,v in asdict(lens).items()}
              for lens in (trial.views.fit.fixed,trial.views.fit.wrist)]
    terminal = trial.last_feedback
    if terminal and log and terminal["sampled"] == log[-1]["sampled"]:
        terminal = None
    # An aborted recheck contributes no completed inverse interval. Keep
    # its optical samples uncommitted, just like any aborted first read.
    if terminal and terminal["sampled"]==getattr(trial,"verified_restart",None):
        terminal = None
    record = dict(version=3 if trial.desk else 2,summary=stats,start=trial.start,active=trial.active,
                  terminal_feedback=terminal,
                  lenses=lenses,marks=trial.marks,
                  drive=drive_profile(session),acceleration_raw=session.settings.acceleration,
                  speed_deg_s=session.settings.speed_degrees,roll=trial.views.roll,
                  survey=trial.views.status(),home=trial.home.tolist(),
                  limits=trial.limits.tolist(),
                  center=trial.center.tolist(),samples=trial.samples,exchanges=log)
    if trial.start_advance is not None:
        record["stroke"] = dict(profile="stroke1",origin=trial.stroke_origin,
                                advance=trial.start_advance)
    if trial.follow is not None:
        record["follow"] = "follow1" if trial.drop.learner.baseline is not None else "carry1"
    if trial.window is not None:
        record["response_window"] = dict(profile="peak1",penalty=trial.window.penalty.tolist())
    if trial.pitch_projection is not None:
        from scripts.continual.bounce_ascent import Recent
        from scripts.continual.bounce_leverage import Allocation
        from scripts.continual.bounce_measured import FeedbackPitch
        from scripts.continual.bounce_rebound import Rebound
        from scripts.continual.bounce_reuse import Reuse
        from scripts.continual.bounce_unwind import Early
        split = trial.pitch_projection
        if (type(split) not in (Allocation,Early,Rebound,Reuse,Recent,FeedbackPitch)
                or (split.mode,split.phase)!=("weak","after")):
            raise ValueError("Cannot save an experimental pitch allocation")
        record["pitch_allocation"] = "leverage1"
        stats["pitch_shares"] = split.mean()
        if isinstance(split,FeedbackPitch):
            record["pitch_allocation"] = "feedback1"
            completed = {round(1000*(r["sampled"]-trial.active)) for r in log
                         if trial.active is not None and r["sampled"]>=trial.active}
            stats["recovery_ms"] = [t for t in split.recoveries if t in completed]
        if isinstance(split,Early):
            if (split.gain,split.delay,split.duration,split.fixed)!=(.85,0.,.10,True):
                raise ValueError("Cannot save experimental pitch timing")
            record["pitch_allocation"] = "unload1"
            stats["unload_ms"] = (None if split.start is None else
                                  round(1000*(split.start-trial.active),2))
            if isinstance(split,Rebound):
                record["pitch_allocation"] = "rebound1"
                completed = {round(1000*(r["sampled"]-trial.active)) for r in log
                             if trial.active is not None and r["sampled"]>=trial.active}
                stats["rebound_ms"] = [ms for ms in split.when if ms in completed]
                if isinstance(split,Reuse):
                    if not split.conditional:
                        raise ValueError("Cannot save experimental lift reuse")
                    record["pitch_allocation"] = "reuse1"
                    stats["lift_reuse_ms"] = [ms for ms in split.reused if ms in completed]
                    if isinstance(split,Recent):
                        record["pitch_allocation"] = "ascent1"
                        stats["ascent_ms"] = [ms for ms in split.supplemental() if ms in completed]
    if trial.opening is not None:
        record["strong_wrist"] = trial.opening_profile
        if trial.damping is not None:
            record["damping"] = getattr(trial.damping,"profile","feedback1")
            if record["damping"]=="glide1":
                completed_rows = {row["sampled"] for row in log}
                for k in ("reversals","extensions"):
                    stats[k] = [t for t in getattr(trial.damping,k) if t in completed_rows]
        if trial.rise_drive is not None:
            record["clearance"] = "rise1"
            acknowledged = {r["sampled"] for r in log}
            recorded = {s["stamp"] for s in trial.samples if s["sampled"] in acknowledged}
            stats["rise_feedback"] = [x for x in trial.rise_drive.events if x[0] in recorded]
            if trial.unstick is not None:
                record["clearance"] = "rise2"
                stats["unwind"] = [t for t in trial.unstick.changes if t in acknowledged]
        if trial.opening_profile in ("drive2","drive3","measured1","measured2"):
            stats["opening_scaled"] = trial.opening_used
        if trial.opening_profile=="measured2":
            stats["staggered"] = trial.staggered
        if trial.opening_profile=="drive3":
            stats["return_cues_ms"] = [row for row in trial.return_cue.used if row[0] in completed]
        extra = trial.opening.extra
        stats["opening_wrist_extra_deg"] = float(np.degrees(extra[2])) if extra is not None else 0.
    if getattr(trial,"guide_change",None) is not None:
        stats["guide_change"] = trial.guide_change
    if trial.desk and trial.frames.palette is not None and trial.frames.palette.pair:
        from scripts.continual.bounce_palette import label
        stats["ball_color"] = label(trial.frames.palette.pair)
    if trial.desk and trial.frames.latest_wrist:
        # Diagnostic only. Preserve the original command replay inputs.
        outlines = []
        for sample in trial.samples:
            t = sample["stamp"]
            shape = trial.frames.outlines.get(t)
            if shape is not None:
                m = np.asarray(shape)
                if m.shape==(2,2) and m.dtype.kind in "fiu" and np.isfinite(m).all():
                    outlines.append([t,m.tolist()])
        if outlines:
            record["table_outlines"] = outlines
        profile = "pause2" if isinstance(trial.drop.clock,ExposureClock) else "pause1"
        record["onset"] = dict(profile=profile,wrist=trial.frames.wrist_times[:len(trial.marks)])
        trial.frames.save_context(record["onset"])
        if trial.lateral is not None:
            completed_rows = {row["sampled"] for row in log}
            record["lateral7"] = dict(tip=trial.lateral.tip,
                                     events=[e for e in trial.lateral.events if e[0] in completed_rows])
            if trial.stroke8 is not None:
                record["stroke8"] = dict(profile="reactive8",phases=[
                    p for p in trial.stroke8.phases if p[0] in completed_rows])
        if trial.relay is not None:
            if trial.relay.mode!="fit":
                raise ValueError("Cannot save an experimental wrist estimator")
            sampled = {row["sampled"] for row in log}
            uses = [[t,w] for t,w,*_ in trial.relay.used if t in sampled]
            record["wrist_relay"] = dict(profile="relay1",uses=uses)
            if trial.intercept is not None or trial.reactive:
                bridges = [[t,s,k] for t,s,k in trial.relay.bridged if t in sampled]
                profile = "react1" if trial.reactive else "bridge2" if trial.continuous else "bridge1"
                record["wrist_relay"].update(profile=profile,bridges=bridges)
                record["wrist_relay"].update(holds=[t for t in trial.reacquire.holds if t in sampled],
                    resumed=[t for t in trial.reacquire.resumed if t in sampled])
                if trial.intercept is not None:
                    stats["interception"] = trial.intercept.report()
                if trial.continuous:
                    times = {round(1000*(t-trial.active)) for t in sampled if trial.active is not None}
                    stats["flow_ms"] = [t for t in trial.flow.used if t in times]
                    stats["retained_profiles"] = sum(row.get("retained",False) for row in log)
            stats["wrist_fallback_reads"] = len(uses)
            stats["wrist_scale_pairs"] = trial.relay.pairs
    if trial.pitch_weight is not None:
        profile = "pitch2" if trial.lift_range is not None else "pitch1"
        record["pitch"] = dict(profile=profile,weight=trial.pitch_weight,
                               travel_deg=initial_response(log,trial.active))
    if trial.contrast is not None:
        record["lift_readout"] = "contrast1"
    if trial.equilibrium is not None:
        eq = trial.equilibrium
        record["equilibrium"] = dict(profile="hold1",translate=eq.translate,trim=eq.trim,
                                     offset=eq.offset.tolist())
    if trial.initial_memory is not None:
        record["initial_memory"] = {k:np.asarray(v).tolist()
                                    for k,v in asdict(trial.initial_memory).items()}
        stats["starting_updates"] = trial.initial_memory.updates
    if trial.feedback is not None:
        times = {r["sampled"] for r in log}
        if terminal:
            times.add(terminal["sampled"])
        changes = [x for x in trial.substitutions if x["sampled"] in times]
        record["substitutions"] = changes
        stats["estimated_axes"] = sum(len(x["axes"]) for x in changes)
    trial.outcome = None
    trial.motion = None
    try:
        if trial.desk:
            from scripts.continual.bounce_fall import approach
            from scripts.continual.bounce_intercept import crossing
            from scripts.continual.bounce_sync import registration
            stats["approach"] = approach(trial.samples,trial.center,trial.active)
            trial.motion = motion_report(record,trial.views.arm)
            if trial.motion is not None and trial.contrast is not None:
                trial.motion["lift_proposals"] = trial.contrast.lift_report(log,trial.active)
            if trial.motion is not None:
                timing = registration(trial.samples,trial.marks,trial.active,trial.frames.track.blade,
                                      log,terminal,trial.views.arm)
                trial.motion["image_sync"] = timing
                trial.motion["crossing"] = crossing(stats["approach"],timing,trial.active,
                                                    log,terminal,trial.views.arm)
                if timing and stats["approach"] and stats["approach"]["fall_ms"] is not None:
                    stats["approach"]["aligned_fall_ms"] = stats["approach"]["fall_ms"]-timing["delay_ms"]
            if trial.motion is not None and stats["approach"] is not None:
                trial.motion["start_mark"] = {k:stats["approach"][k] for k in ("height_mm","age_ms")}
                if hasattr(trial.frames.track,"edges"):
                    trial.motion["start_mark"]["cue"] = trial.frames.track.cue
            stats["motion"] = trial.motion
            if trial.frames.transforms:
                record["table_transforms"] = trial.frames.transforms
            if trial.frames.processing:
                record["table_processing"] = trial.frames.processing
                stats["table_processing_ms_p50_p95"] = np.percentile(
                    [1000*(end-t) for t,end,_ in trial.frames.processing],[50,95]).round(2).tolist()
                starts = {row["sampled"]:row["start"] for row in log}
                completed = {t:end for t,end,_ in trial.frames.processing}
                stats["table_during_read"] = sum(
                    starts[r["sampled"]]<completed[r["stamp"]]<=r["sampled"]
                    for r in trial.samples if r["sampled"] in starts and r["stamp"] in completed)
                stats["scheduled_idle_reads"] = sum("idle_interval_ms" in r for r in log)
                if trial.active is not None:
                    marks = [r["stamp"] for r in trial.samples if r["sampled"]==trial.active]
                    if marks and marks[-1] in completed:
                        stamp = marks[-1]
                        stats["release_frame_age_ms"] = round(1000*(trial.active-stamp),2)
                        stats["release_after_processing_ms"] = round(1000*(trial.active-completed[stamp]),2)
            record["desk_arcs"] = desk_arcs(trial.samples,trial.center,trial.active)
            if "table_outlines" in record:
                stats["optical_response"] = optical_response(record)
                # Replay public observation prefixes only after the hold request.
                stats["roll_comparison"] = roll_comparison(record)
        else:
            trial.outcome = optical_report(record,trial.views.arm)
    except (ValueError,np.linalg.LinAlgError) as exc:
        print("No drop estimate",exc)
    record["optical"] = trial.outcome
    root.mkdir(parents=True,exist_ok=True)
    path = root/f"{time.time_ns()}.json"
    with path.open("x",encoding="utf8") as out:
        json.dump(record,out,allow_nan=False)
    print("Saved",path,flush=True)
    print(json.dumps(stats,indent=2))
    if trial.outcome is not None:
        print("Optical estimates",trial.outcome)
    return path


class Replay(Attempt):
    """Check decisions conditioned on recorded optical points. No motor owner."""
    def __init__(self,model,data):
        if data["version"] not in (1,2,3) or not data["exchanges"]:
            raise ValueError("Expected recorded joint exchanges")
        if "pitch" in data and data["version"]!=3:
            raise ValueError("Pitch response requires desk observations")
        profiles = ("leverage1","unload1","rebound1","reuse1","ascent1","feedback1")
        ascent = data.get("pitch_allocation") in ("ascent1","feedback1")
        if ascent and "onset" not in data:
            raise ValueError("Ascent requires dated wrist observations")
        if "pitch_allocation" in data and (data["pitch_allocation"] not in profiles or
                                           "response_window" not in data):
            raise ValueError("Invalid pitch allocation")
        if "strong_wrist" in data and not ascent:
            raise ValueError("Invalid strong wrist profile")
        if "response_window" in data:
            window = data["response_window"]
            if (not isinstance(window,dict) or window.get("profile")!="peak1"
                    or "follow" not in data or "lift_readout" not in data):
                raise ValueError("Invalid response window")
            penalty = np.asarray(window.get("penalty"),dtype=float)
            if (penalty.shape!=(60,3) or not np.isfinite(penalty).all()
                    or (penalty.min(axis=0)!=0.).any() or penalty.max()>1.6):
                raise ValueError("Invalid response penalty")
        if "lift_readout" in data and (data["version"]!=3 or data["lift_readout"]!="contrast1"
                                        or "pitch" not in data):
            raise ValueError("Invalid lift readout")
        if "onset" in data and (data["version"]!=3 or data["summary"]["role"]!="pan"):
            raise ValueError("Pause requires desk PAN")
        if "stroke" in data and data["version"]!=3:
            raise ValueError("Stroke origin requires desk observations")
        if "follow" in data and (data["version"]!=3 or data["follow"] not in ("follow1","carry1")
                                 or data["summary"]["role"]!="pan"):
            raise ValueError("Invalid follow-up profile")
        if "equilibrium" in data and (data["version"]!=3 or data["summary"]["role"]!="pan"):
            raise ValueError("Hold estimate requires desk PAN")
        if data["version"]==1 and data["summary"]["role"] in RANGE_ROLES:
            raise ValueError("Range correction requires paired marks")
        self.session = SimpleNamespace(last=None)
        memory = data.get("initial_memory")
        if memory is not None:
            memory = Memory(*(np.array(memory[k]) for k in ("gram","rhs","evidence","count")),
                            int(memory["updates"]))
        self.setup(model,np.array(data["home"]),data["summary"]["role"],data["start"],
                   np.array(data["limits"]),data["roll"],np.array(data["center"]),memory=memory)
        self.frames_by_read = {}
        self.verified_marks = 0
        self.fixed_onset = None
        if "wrist_relay" in data and (not isinstance(data["wrist_relay"],dict)
                                      or data["wrist_relay"].get("profile") not in ("relay1","bridge1","bridge2","react1")
                                      or not isinstance(data.get("onset"),dict)
                                      or data["onset"].get("profile")!="pause2"):
            raise ValueError("Invalid wrist relay")
        if data["version"]==3:
            if data["survey"].get("profile")!="desk1":
                raise ValueError("Unknown desk observation model")
            self.use_desk(data["survey"]["blade"],data["survey"]["fast"])
            if "onset" in data:
                onset = data["onset"]
                if (not isinstance(onset,dict) or onset.get("profile") not in ("pause1","pause2")
                        or not isinstance(onset.get("wrist"),list)):
                    raise ValueError("Invalid pause profile")
                self.frames.use_pause()
                self.frames.restore_context(onset)
                if ("edge1" in onset and "pitch" in data and
                        onset["edge_enabled"]!=(data["pitch"]["weight"]==0.)):
                    raise ValueError("Release profile does not match pitch response")
                # Repeating Ready owns its wait limit. Replay ends at the
                # last recorded exchange, including any extended quiet hold.
                self.managed_wait = True
                if "wrist_relay" in data:
                    profile = data["wrist_relay"]["profile"]
                    if ((profile=="react1")!=("gap_grip" in onset) or
                            ("pitch_allocation" in data and
                            (profile=="react1")!=(data["pitch_allocation"]=="feedback1"))):
                        raise ValueError("Release and flight profiles disagree")
                    self.use_relay(predictive=profile in ("bridge1","bridge2"),
                                   continuous=profile in ("bridge2","react1"),reactive=profile=="react1")
                elif onset["profile"]=="pause2":
                    self.drop.clock = ExposureClock()
                for sample,marks,timing in zip(data["samples"],data["marks"],onset["wrist"],strict=True):
                    if self.relay is not None or "separation" in onset or ascent:
                        sample["wrist_time"] = timing
                    if timing is None and marks[2] is None:
                        continue
                    if (marks[2] is None or not isinstance(timing,list) or len(timing)!=2
                            or not all(type(x) in (int,float) for x in timing)
                            or not timing[0]<=timing[1]<=sample["sampled"]
                            or not sample["stamp"]-timing[0]<.065
                            or timing[0]>sample["stamp"]+.050):
                        raise ValueError("Invalid wrist availability")
            if "stroke" in data:
                stroke = data["stroke"]
                if (not isinstance(stroke,dict) or stroke.get("profile")!="stroke1"
                        or type(stroke.get("origin")) is not bool
                        or type(stroke.get("advance")) not in (int,float)):
                    raise ValueError("Invalid stroke profile")
                self.start_stroke(origin=stroke["origin"],advance=stroke["advance"])
            if "follow" in data:
                self.follow_rise(recheck=data["follow"]=="follow1")
            if "equilibrium" in data:
                eq = data["equilibrium"]
                if (not isinstance(eq,dict) or eq.get("profile")!="hold1" or
                        type(eq.get("translate")) is not bool or type(eq.get("trim")) is not bool):
                    raise ValueError("Invalid hold estimate")
                self.equilibrium = Equilibrium(translate=eq["translate"],trim=eq["trim"])
            if "pitch" in data:
                pitch = data["pitch"]
                if (not isinstance(pitch,dict) or pitch.get("profile") not in ("pitch1","pitch2") or
                        "travel_deg" not in pitch or self.drop.role!="pan" or
                        not isinstance(pitch.get("weight"),(int,float)) or
                        not 0.<=pitch["weight"]<=1.):
                    raise ValueError("Invalid pitch profile")
                self.pitch_weight = pitch["weight"]
                if pitch["profile"]=="pitch2":
                    self.use_follow_through()
                    if self.lift_range is None:
                        raise ValueError("Incompatible pitch direction")
            if "lift_readout" in data:
                self.compare_lift()
            if "response_window" in data:
                self.use_window(penalty)
            if data.get("pitch_allocation") in ("unload1","rebound1","reuse1","ascent1","feedback1"):
                self.use_unload(rebound=data["pitch_allocation"]!="unload1",
                                reuse=data["pitch_allocation"] in ("reuse1","ascent1"),
                                ascent=data["pitch_allocation"]=="ascent1")
                if "strong_wrist" in data:
                    self.use_strong_wrist(profile=data["strong_wrist"])
            elif "pitch_allocation" in data:
                from scripts.continual.bounce_leverage import Allocation
                self.pitch_projection = Allocation(self.window,self.follow)
            if "damping" in data:
                if data["damping"] not in ("feedback1","glide1"):
                    raise ValueError("Invalid pitch damping")
                self.use_damping(smooth=data["damping"]=="glide1")
            if "clearance" in data:
                if data["clearance"] not in ("rise1","rise2"):
                    raise ValueError("Invalid clearance profile")
                self.use_rise_drive(unload=data["clearance"]=="rise2")
            if ("lateral7" in data)!=self.frames.grip7:
                raise ValueError("Reactive 7 profile mismatch")
            if self.frames.grip7:
                self.use_reactive7(data["lateral7"]["tip"])
            if "stroke8" in data:
                if not isinstance(data["stroke8"],dict) or data["stroke8"].get("profile")!="reactive8":
                    raise ValueError("Invalid reactive stroke profile")
                self.use_reactive8()
            for row,marks in zip(data["samples"],data["marks"],strict=True):
                row["marks"] = marks
        elif data["version"]==2:
            # A fitted wrist is relative to the original arm frame. Goal
            # can independently rotate its face normal for the inverse.
            policy,_ = build(model,self.home,"reset")
            self.views = LiveRig(policy.motor.__self__.player.arm,self.start)
            self.views.quality = data.get("survey",{})
            self.views.fit = Rig(*(Lens(np.array(d["center"]),np.array(d["rotation"]),
                                         np.array(d["origin"]),float(d["focal"]))
                                   for d in data["lenses"]))
            self.onset = Descent(self.views.fit.fixed,self.center)
            for row,marks in zip(data["samples"],data["marks"],strict=True):
                row["marks"] = marks
        for row in data["samples"]:
            self.frames_by_read.setdefault(row["sampled"],[]).append(row)

    def measure(self,sampled,q):
        if hasattr(self,"views"):
            self.views.observe(sampled,q)
        for r in self.frames_by_read.get(sampled,()):
            if not self.start < r["stamp"] <= self.readout:
                raise ValueError("Invalid capture time")
            saved = None if r["point"] is None else np.array(r["point"])
            if "marks" in r:
                self.marks.append(r["marks"])
                if "wrist_time" in r:
                    self.frames.wrist_times.append(r["wrist_time"])
                blade,a,b = r["marks"]
                actual = self.reconstruct(r["stamp"],blade,(a,b))
                if ((not self.desk and a is not None and b is not None and not self.wrist_only)!=r["stereo"]
                        or (actual is None)!=(saved is None)
                        or (saved is not None and not np.allclose(actual,saved,atol=1.e-8,rtol=0.))):
                    raise ValueError("Optical reconstruction mismatch")
                self.verified_marks += 1
                if (not self.desk and self.drop.reads>=2 and self.active is None and self.fixed_onset is None
                        and self.onset.observe(r["stamp"],a)):
                    self.fixed_onset = sampled
            yield r["stamp"],r["stereo"],saved


def replay(model,path,*,audit=None):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    return replay_record(model,data,audit=audit)


def replay_record(model,data,*,audit=None):
    """Verify one decoded log. Replay associates marks with its sample rows."""
    from scripts.continual.bounce_pipeline import idle_interval,validate_retained
    from .sandbox_stream import verified_interval
    validate_retained(data["exchanges"])
    trial = Replay(model,data)
    previous = None
    for i,r in enumerate(data["exchanges"]):
        t = r["sampled"]
        for key,n in (("q",6),("issued",6),("ref",6),("request",5)):
            if np.shape(r[key])!=(n,) or not np.isfinite(r[key]).all():
                raise ValueError(f"Invalid {key} at exchange {i}")
        if not r["start"]<=t<=r["before_write"]<=r["ack"]:
            raise ValueError("Invalid exchange timing")
        wait = r.get("idle_gap",False)
        if "idle_gap" in r and (wait is not True or not trial.reactive or trial.active is not None
                                or not idle_interval(previous,r["ref"],t)
                                or .016<=t-previous["sampled"]<=.055):
            raise ValueError("Invalid idle gap")
        restart = "verified_gap" in r
        if restart and (wait or not r.get("retained") or any(r["request"])
                        or not verified_interval(previous,r)):
            raise ValueError("Invalid verified gap")
        if previous and (previous["late"] or (not wait and not restart and not .016<=t-previous["sampled"]<=.055) or
                         not np.allclose(previous["issued"],r["ref"],atol=1.e-8,rtol=0)):
            raise ValueError("Discontinuous command history")
        trial.session.last = t
        if restart:
            trial.resume_verified(r)
        q,ref = np.array(r["q"][:5]),np.array(r["ref"][:5])
        trial.observe(2*i,q,ref)
        if audit is not None:
            audit(trial)
        requested = trial.choose(q,ref)
        if not np.allclose(requested,r["request"],atol=1.e-8,rtol=0.):
            raise ValueError(f"Proposal mismatch at exchange {i}")
        issued = np.array(r["issued"][:5])
        if (np.max(abs(issued-ref-trial.stride*requested)) > np.pi/4095+1.e-8
                or r["issued"][5]!=r["ref"][5]):
            raise ValueError(f"Unexpected target rounding at exchange {i}")
        trial.acknowledge(issued)
        previous = r
    if data.get("strong_wrist") in ("drive2","drive3","measured1","measured2") and data["summary"].get("opening_scaled") is not trial.opening_used:
        raise ValueError("Opening lift mismatch")
    if data.get("strong_wrist")=="measured2" and data["summary"].get("staggered") is not trial.staggered:
        raise ValueError("Staggered opening mismatch")
    if "lateral7" in data and data["lateral7"].get("events")!=trial.lateral.events:
        raise ValueError("Lateral observations differ from replay")
    if "stroke8" in data and (trial.stroke8 is None or data["stroke8"].get("phases")!=trial.stroke8.phases):
        raise ValueError("Reactive 8 phases differ from replay")
    if data.get("damping")=="glide1":
        for k in ("reversals","extensions"):
            if getattr(trial.damping,k)!=data["summary"].get(k):
                raise ValueError("Smooth motion history mismatch")
    if data.get("clearance")=="rise2" and data["summary"].get("unwind")!=trial.unstick.changes:
        raise ValueError("Unwind mismatch")
    if data.get("clearance") in ("rise1","rise2") and data["summary"].get("rise_feedback")!=trial.rise_drive.events:
        raise ValueError("Rise feedback mismatch")
    if data.get("pitch_allocation")=="feedback1" and data["summary"].get("recovery_ms")!=trial.pitch_projection.recoveries:
        raise ValueError("Measured recovery mismatch")
    if data.get("strong_wrist")=="drive3" and data["summary"].get("return_cues_ms")!=trial.return_cue.used:
        raise ValueError("Return cue mismatch")
    if (data.get("pitch_allocation") in ("rebound1","reuse1","ascent1") and
            trial.pitch_projection.when!=data["summary"].get("rebound_ms")):
        raise ValueError("Rebound recovery timing mismatch")
    if (data.get("pitch_allocation") in ("reuse1","ascent1") and
            trial.pitch_projection.reused!=data["summary"].get("lift_reuse_ms")):
        raise ValueError("Lift reuse timing mismatch")
    if (data.get("pitch_allocation")=="ascent1" and
            trial.pitch_projection.supplemental()!=data["summary"].get("ascent_ms")):
        raise ValueError("Ascent timing mismatch")
    motion = data["summary"].get("motion")
    if motion and "lift_proposals" in motion:
        if (trial.contrast is None or
                trial.contrast.lift_report(data["exchanges"],trial.active)!=motion["lift_proposals"]):
            raise ValueError("Lift proposal summary mismatch")
    if data.get("wrist_relay",{}).get("profile") in ("bridge1","bridge2","react1"):
        if trial.continuous and (trial.flow.used!=data["summary"].get("flow_ms") or
                data["summary"].get("retained_profiles")!=sum(r.get("retained",False) for r in data["exchanges"])):
            raise ValueError("Continuous response mismatch")
        if data["wrist_relay"].get("bridges")!=[list(row) for row in trial.relay.bridged]:
            raise ValueError("Flight bridge timing mismatch")
        if (data["wrist_relay"].get("holds")!=trial.reacquire.holds or
                data["wrist_relay"].get("resumed")!=trial.reacquire.resumed):
            raise ValueError("Reacquisition timing mismatch")
    if "wrist_relay" in data and data["wrist_relay"].get("uses")!=[
            [t,w] for t,w,*_ in trial.relay.used]:
        raise ValueError("Wrist fallback timing mismatch")
    terminal = data.get("terminal_feedback")
    if "equilibrium" in data and data["equilibrium"].get("offset")!=trial.equilibrium.offset.tolist():
        raise ValueError("Hold estimate mismatch")
    if "pitch" in data:
        observed = initial_response(data["exchanges"],trial.active)
        if data["pitch"]["travel_deg"]!=observed:
            raise ValueError("Pitch response mismatch")
    times = {r["sampled"] for r in data["exchanges"]}
    last_command_samples = len(trial.samples)
    if terminal:
        t = terminal["sampled"]
        ref = np.asarray(terminal["ref"])
        q = np.asarray(terminal["q"])
        if (previous["late"] or not .016<=t-previous["sampled"]<=.055
                or q.shape!=(5,) or ref.shape!=(5,) or not np.isfinite([q,ref]).all()
                or not np.allclose(previous["issued"][:5],ref,atol=1.e-8,rtol=0)):
            raise ValueError("Discontinuous final feedback")
        trial.session.last = t
        trial.observe(2*len(data["exchanges"]),q,ref)
        if audit is not None:
            audit(trial)
        if trial.last_feedback is None or trial.last_feedback["sampled"]!=t:
            raise ValueError("Final feedback without an active encounter")
        times.add(t)
    if any(t <= trial.session.last for t in trial.frames_by_read.keys()-times):
        raise ValueError("Capture lacks an associated exchange")
    if "context" in data.get("onset",{}):
        trial.frames.carry.verify()
    if ("terminal_feedback" in data and trial.drop.role in ("compete","issued","range","pan","sweep",*FEEDBACK_ROLES)
            and trial.drop.player.model.n!=data["summary"]["updates"]):
        raise ValueError("Motor update count mismatch")
    estimates = 0
    if trial.drop.role in FEEDBACK_ROLES:
        for x,y in zip(trial.substitutions,data["substitutions"],strict=True):
            if (x["sampled"]!=y["sampled"] or x["axes"]!=y["axes"] or
                    len(x["estimates"])!=len(y["estimates"]) or
                    not np.allclose(x["estimates"],y["estimates"],rtol=0,atol=1.e-8)):
                raise ValueError("Encoder estimate mismatch")
            estimates += len(x["axes"])
        if estimates!=data["summary"]["estimated_axes"]:
            raise ValueError("Encoder estimate count mismatch")
    lead = (None if trial.active is None or trial.fixed_onset is None else
            round(1000*(trial.active-trial.fixed_onset),2))
    optical = optical_report(data,trial.views.arm) if data.get("version")==2 else None
    depth = getattr(trial,"depth",None)
    pan = getattr(trial,"pan",None)
    local = desk_arcs(trial.samples,trial.center,trial.active) if data.get("version")==3 else None
    if "desk_arcs" in data and len(trial.samples)==len(data["samples"]) and data["desk_arcs"]!=local:
        raise ValueError("Desk arc replay mismatch")
    return dict(demo=data["summary"]["demo"],verified=len(data["exchanges"]),optical=optical,
                desk_arcs=local,
                estimated_axes=estimates,
                range_changes=depth.changes if depth else None,
                camera_turns=len(pan.updates) if pan else None,
                followed=getattr(pan,"followed",None),
                verified_marks=trial.verified_marks,fixed_lead_ms=lead,
                terminal_feedback=bool(terminal),
                uncommitted_captures=len(data["samples"])-last_command_samples,
                role=trial.drop.role,updates=trial.drop.player.model.n,active=trial.active)


def demo(model,role="compete"):
    from contextlib import closing, nullcontext
    from .pan_score import change_view
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from .attempt_score import play, register
    from .survey_score import move_cameras
    from .wrist_score import encoder
    with closing(WristWorld()) as world:
        move_cameras(physics,world)
        policy,_ = build(model,encoder(world),"reset")
        rig = register(world,policy.motor.__self__.player.arm)
        trials = []
        disturbance = None
        if role=="sense_last":
            from .fault_repeat import Challenge
            disturbance = Challenge("mixed",474)
        move = nullcontext()
        if role=="sweep":
            from .sweep_score import rotate
            move = rotate(world,physics,(-2,-6),.6,"sweep")
        elif role in ("pan","sense_last"):
            move = change_view(world,physics,(3,7))
        with move:
            result = play(world,model,rig,473 if role=="pan" else 474,role,1,
                          audit=trials.append,disturbance=disturbance)
        path = save(trials[0],result["end"],demo=True)
        print("Simulated rises",result["score"])
    print("Replay",replay(model,path))


def one(model,follower,cart,settings,rig,feed,role,*,recorder=save):
    check(feed.read(),clock())
    session = Session(follower,cart,settings)
    trial = Attempt(session,rig,model,role,clock())
    reason = "Window ended"
    print("Ready for one release. Keep hands clear. Ctrl+C requests hold.",flush=True)
    try:
        start = clock()
        for i in range(481):
            due = start+i/30
            time.sleep(max(0.,due-clock()))
            trial.cycle(feed.read(),due+1/30)
    except EndTrial as exc:
        reason = str(exc)
    except BaseException as exc:
        reason = type(exc).__name__
        raise
    finally:
        try:
            session.hold()
        finally:
            recorder(trial,reason,demo=False)


def operator(model,follower,cart,settings):
    settings = replace(settings,speed_degrees=35)
    settings.validate()
    with Feed() as feed:
        # Wait for initial camera buffers before taking any ownership.
        for _ in range(100):
            if feed.read() is not None:
                break
            time.sleep(.02)
        rig = survey(model,follower,cart,feed)
        if rig is None:
            return
        print("Support the arm with the paddle level. Clear the paddle path.")
        if input("Type HOLD to hold all joints at their present position > ") != "HOLD":
            return
        follower.arm(JOINTS)
        try:
            print("35 deg/s, acceleration",settings.acceleration,"raw. Each trial allows up to 8 degrees per joint.")
            print("PASSIVE holds. DROP uses adaptive Goal. FROZEN uses the acquired inverse. CL694 uses the original.")
            print("RANGE uses corrected stereo and online table steering. Compare RANGE-FROZEN or RANGE-COLD.")
            print("PAN also tracks table camera turns. Compare PAN-FROZEN or PAN-COLD.")
            print("SWEEP follows gradual turns of the table camera.")
            while True:
                try:
                    choice = input("One trial, or RELEASE SUPPORTED to release torque > ").strip()
                    if choice=="RELEASE SUPPORTED":
                        follower.release()
                        return
                    if choice in ROLES:
                        one(model,follower,cart,settings,rig,feed,ROLES[choice])
                except KeyboardInterrupt:
                    follower.pause()
                    print("Hold requested. Trial cancelled.")
                except EOFError:
                    print("Operator terminal closed. Leaving torque enabled.")
                    return
                except Exception as exc:
                    follower.pause()
                    print("Trial ended. Hold requested.",exc)
        finally:
            if follower.owned:
                follower.pause()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attended",action="store_true",help="Interactive hardware session in this terminal")
    mode.add_argument("--replay",type=Path,help="Check a local practice record without devices")
    mode.add_argument("--demo",action="store_true",help="Simulated cameras and test bus only")
    mode.add_argument("--demo-range",action="store_true",help="Simulate fixed range correction and table steering")
    mode.add_argument("--demo-pan",action="store_true",help="Turn the simulated table camera mid-flight")
    mode.add_argument("--demo-sweep",action="store_true",help="Gradually turn the simulated table camera during play")
    mode.add_argument("--demo-feedback",action="store_true",help="Simulate encoder spikes, a weak drive and a camera turn")
    args = parser.parse_args()
    model = CL694()
    if args.demo:
        return demo(model)
    if args.demo_range:
        return demo(model,"range")
    if args.demo_pan:
        return demo(model,"pan")
    if args.demo_sweep:
        return demo(model,"sweep")
    if args.demo_feedback:
        return demo(model,"sense_last")
    if args.replay:
        print(replay(model,args.replay))
        return
    data = tracks()
    check(data,clock())
    print("CL694 replay verified. Recent visibility",json.dumps(visibility(data),indent=2))
    if args.attended:
        attended(model,*profile(),operator=operator)
    else:
        print("Camera check only. No serial device opened.")


if __name__=="__main__":
    main()
