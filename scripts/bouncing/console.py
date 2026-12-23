"""Native attended practice desk. Opening this window cannot open a motor port."""
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import messagebox
import traceback

import cv2
import numpy as np

from scripts.continual.bounce_motion import lift_note
from scripts.continual.bounce_palette import label as ball_label
from .bridge import JOINTS
from .control_score import build
from .desk import Desk
from .identify import profile
from .impact_memory import remember
from .learner import CL694
from .practice import check, save
from . import progress
from .ready import Ready
from .ready_views import Views, load_fit, save_fit, survey
from .return_memory import remember as remember_return


def outcome_text(estimate):
    if estimate is None:
        return "Last drop    ·    Optical estimate unavailable"
    heights = np.asarray(estimate["rise_mm"])
    if not len(heights):
        return "Last drop    ·    No complete paddle rise detected"
    count = int(((heights>=120)&(heights<=200)).sum())
    noun = "rise" if len(heights)==1 else "rises"
    return (f"Camera estimate    ·    {len(heights)} {noun}    ·    "
            f"{np.median(heights)/10:.1f} cm median    ·    {count} in 12–20 cm")


def prediction_text(name,report):
    if not report["learned"]:
        return f"{name} prediction    ·    No matching camera observation"
    return (f"{name} error    ·    {report['adaptive_mae_mm']:.1f} mm learned"
            f"    /    {report['frozen_mae_mm']:.1f} mm original    ·    {report['learned']} matched")


def motion_text(report):
    if report is None:
        return "Last drop    ·    No measured response data", "Waiting for joint feedback"
    def angles(key):
        return "   /   ".join(f"{x:.1f}°" for x in report[key][1:4])
    flat = report.get("flat_feedback_ms",[None]*5)
    delays = "   /   ".join(f"flat {flat[i]} ms" if flat[i] else "—" if x is None else f"{x} ms"
                            for i,x in enumerate(report["response_ms"][1:4],1))
    speed = report["estimated_up_mm_s"]
    rate = "" if speed is None else f"    ·    {speed} mm/s peak up"
    title = f"Estimated lift {report['estimated_lift_mm']:.1f} mm{rate}    ·    {report['span_ms']} ms observed"
    sync = report.get("image_sync")
    if sync:
        title = f"Lift ≈ {report['estimated_lift_mm']:.1f} mm{rate}    ·    Image lag ≈ {sync['delay_ms']} ms"
    crossing = report.get("crossing")
    if crossing:
        low,high = crossing["lift_range_mm"]
        caution = " (timing sensitive)" if high-low>=3. else ""
        lag = f"   ·   Image lag ≈ {sync['delay_ms']} ms" if sync else ""
        title = (f"Lift at predicted arrival ≈ {crossing['lift_mm']:.0f} mm{caution}"
                 f"   ·   Peak {report['estimated_lift_mm']:.1f} mm"
                 f"{rate}{lag}")
    proposals = report.get("lift_proposals")
    change = ""
    if proposals:
        change = f"   ·   Lift proposals changed {proposals['changed']}/{proposals['compared']}"
        if proposals["first_ms"] is not None:
            change += f" (first +{proposals['first_ms']} ms)"
    details = (f"Shoulder / elbow / wrist flex    ·    Target change {angles('target_deg')}{change}\n"
               f"Measured span {angles('travel_deg')}    ·    Response {delays}")
    if crossing and "range_mm_s" in crossing:
        lo,hi = crossing["range_mm_s"]
        details += (f"   ·   At arrival ≈ {crossing['speed_mm_s']:+d} mm/s"
                    f" ({lo:+d} to {hi:+d})")
    mark = report.get("start_mark")
    if mark is not None:
        cue = {"edge":"Blur cue","separated":"Separation","table":"Table cue","paired":"Paired cue",
               "gap":"Wrist descent during table gap"}
        label = cue.get(mark.get("cue"),"Trigger frame")
        details += f"\n{label}   ·   Ball height ≈ {mark['height_mm']} mm   ·   Host age {mark['age_ms']} ms"
    if report.get("peak_axes_mm_s") is not None:
        values = "   /   ".join(f"{v:+.0f}" for v in report["peak_axes_mm_s"][1:4])
        details += (f"   ·   At peak (mm/s)   {values}" if mark is not None else
                    f"\nEstimated lift at peak (mm/s)    {values}")
    if report.get("pitch_cap_range_raw"):
        lo,hi = report["pitch_cap_range_raw"]
        caps = str(lo) if lo==hi else f"{lo}–{hi}"
        separator = "   ·   " if details.count("\n")>=2 else "\n"
        details += f"{separator}Output cap {caps} raw"
    return title,details


class Operator:
    """Exactly one motor thread, with no queued starts or reconnect attempts."""
    def __init__(self,root=Path("runs/ready"),*,strong_wrist=False,stroke_speed=35,
                 arm_output=150,drive_opening=False,edge_grip=False,predictive=False,direct=False,
                 continuous=False,reactive=False,record_drops=0,reactive7=False,reactive8=False):
        self.reactive7 = reactive7 or reactive8
        self.reactive8 = reactive8
        self.clips = None
        if record_drops:
            from .drop_clips import DropClips
            self.clips = DropClips(record_drops)
        self.reactive = reactive
        self.continuous = continuous
        self.direct = direct
        self.predictive = predictive
        self.edge_grip = edge_grip
        self.drive_opening = drive_opening
        self.arm_output = arm_output
        self.strong_wrist = strong_wrist
        self.stroke_speed = stroke_speed
        self.root = root
        self.jobs,self.events = Queue(),Queue()
        self.stop,self.reset,self.closing = Event(),Event(),Event()
        self.bus = self.follower = self.feed = self.home = None

    def notify(self,title,detail):
        self.events.put(("notice",title,detail))

    def committed(self,count):
        tag = "Comparison saved separately" if self.comparison else "Saved locally"
        self.events.put(("memory",f"{tag}    ·    {count:,} motor updates",None))

    def history(self,record=None):
        # This display is independent of the motor save and can be unavailable.
        folder = self.impact.parent
        if self.comparison:
            folder = folder/"comparison"
        path = folder/"progress.json"
        try:
            rows = progress.recent(path) if record is None else progress.append(path,record)
            text = progress.describe(rows,self.comparison)
        except Exception:
            traceback.print_exc()
            text = "Recent camera estimates unavailable"
        self.events.put(("history",text,None))

    def record(self,trial,reason,*,demo,root):
        path = save(trial,reason,demo=demo,root=root)
        if self.clips is not None and not demo:
            self.clips.save(path,trial.active)
        self.events.put(("result",outcome_text(trial.outcome),None))
        if not demo:
            self.history(path)
            if trial.desk:
                title,details = motion_text(trial.motion)
                crossing = (trial.motion or {}).get("crossing")
                if trial.stroke8 is not None and crossing and "range_mm_s" in crossing:
                    speed = crossing["speed_mm_s"]
                    lo,hi = crossing["range_mm_s"]
                    title = (f"First arrival ≈ {speed:+d} mm/s   ·   Timing range {lo:+d} to {hi:+d}"
                             f"   ·   Peak lift {trial.motion['estimated_lift_mm']:.1f} mm")
                elif trial.opening_profile in ("drive2","drive3","measured1","measured2"):
                    opening = "Lift amplified" if trial.opening_used else "Standard lift"
                    if trial.opening_used and trial.staggered:
                        opening = "Wrist first · amplified"
                    title = f"{opening}    ·    {title}"
                if trial.reactive:
                    detail = (f"Measured   ·   Wrist reads {len(trial.relay.used)}"
                              f"   ·   Gap holds {len(trial.reacquire.holds)}"
                              f"   ·   Reacquired {len(trial.reacquire.resumed)}")
                    if trial.rise_drive is not None and trial.rise_drive.events:
                        _,height,gain = trial.rise_drive.events[-1]
                        detail = (f"Visible rise ≈ {height:.0f} mm   ·   Return gain {gain:.2f}×"
                                  f"   ·   Gap holds {len(trial.reacquire.holds)}")
                    if trial.unstick is not None and trial.unstick.changes:
                        detail += "   ·   Unloaded"
                    if getattr(trial.damping,"profile",None)=="glide1":
                        detail = (f"Follow-through {len(trial.damping.extensions)}"
                                  f"   ·   Softened reversals {len(trial.damping.reversals)}"
                                  f"   ·   Gap holds {len(trial.reacquire.holds)}")
                        if trial.verified_restart is not None:
                            detail += "   ·   Feedback refreshed"
                        elif trial.rise_drive.events:
                            detail += f"   ·   Rise ≈ {trial.rise_drive.events[-1][1]:.0f} mm"
                    if self.reactive7:
                        cues = trial.lateral.events
                        side = ("Side cue unavailable" if not trial.lateral.tip else
                                f"Side readings {len(cues)}")
                        if cues:
                            side += f"  ·  Last offset {cues[-1][2]:+.0f} mm"
                        detail = (f"Reacquired {len(trial.reacquire.resumed)}  ·  "
                                  f"Gap holds {len(trial.reacquire.holds)}  ·  {side}")
                        if trial.stroke8 is not None:
                            phases = {p for _,p in trial.stroke8.phases}
                            cue = ("Ball returning" if "return" in phases else "Slowing rise" if "apex" in phases
                                   else "Rise" if "rise" in phases else "No clear rise")
                            detail = f"{cue}  ·  Gap holds {len(trial.reacquire.holds)}  ·  {side}"
                    self.events.put(("forecast",detail,None))
                elif trial.intercept is not None:
                    forecast = trial.intercept.report()["arrival_ms"]
                    eta = "unknown" if forecast is None else f"{forecast:+d} ms"
                    detail = (f"Arrival estimate {eta}   ·   Gap holds {len(trial.reacquire.holds)}"
                              f"   ·   Reacquired {len(trial.reacquire.resumed)}")
                    if trial.return_cue is not None:
                        detail += f"   ·   Return lifts {len(trial.return_cue.used)}"
                    self.events.put(("forecast",detail,None))
                self.events.put(("result",title,None))
                self.events.put(("prediction",details,None))
                return path
            lines = []
            for name,fit,store in (("Rise height",remember,self.impact),
                                   ("Return position",remember_return,self.impact.with_name("return.json"))):
                try:
                    report = fit(path,trial.views.arm,store,comparison=self.comparison)
                    lines.append(prediction_text(name,report))
                except Exception:
                    traceback.print_exc()
                    lines.append(f"{name} unavailable    ·    Motor history saved separately")
            self.events.put(("prediction","\n".join(lines),None))
        return path

    def idle(self):
        self.events.put(("idle",self.fit.exists(),bool(self.follower and self.follower.owned)))

    def connect(self):
        if self.follower is None:
            from follower_preview import PreviewFollower
            from sts_motion_bus import open_profile_bus
            self.bus = open_profile_bus(self.port,self.cal)
            self.follower = PreviewFollower(self.bus,self.cal,clock=time.monotonic)
            self.follower.check_connection()
        actual = self.follower.holding_status()
        return np.array(self.cart.q_from_raw(actual)[:5])

    def disconnect(self):
        bus,self.bus = self.bus,None
        self.follower = self.home = None
        if bus is not None:
            bus.disconnect(disable_torque=False)

    def prepare_drive(self):
        """Apply the attended output profile at the existing target before timed writes."""
        if self.arm_output<=150 or self.stop.is_set():
            return
        follower = self.follower
        # LeLab also enforces each servo's original limit. The stream can
        # only maintain or lower caps, so verify this transition first.
        follower.holding_status()
        if self.stop.is_set():
            return
        follower.stream_policy_pose(follower.holding_targets.copy(),self.settings,verify=True)

    def handle(self,job):
        if job=="release":
            self.follower.release()
            self.disconnect()
            self.notify("Released","Torque off. Support and level the paddle before Ready.")
            return
        check(self.feed.read(),time.perf_counter(),fast=self.feed.fast)
        if self.stop.is_set():
            self.notify("Cancelled","No new session started.")
            return
        self.notify("Connecting",f"Reading the Sandbox follower on {self.port}")
        q = self.connect()
        policy,_ = build(self.model,q,"reset")
        arm = policy.motor.__self__.player.arm
        profile_id = self.cart.profile["id"]
        if job=="test_hold":
            if self.follower.owned:
                raise ValueError("Already holding")
            if self.stop.is_set():
                self.disconnect()
                return
            self.follower.arm(JOINTS)
            self.home = np.array(self.cart.q_from_raw(self.follower.holding_targets)[:5])
            note = lift_note(self.home,self.cart.context()["joint_limits"])
            self.notify("Test hold","Clear support and hands. Lift test moves up to 1.75° and returns. "
                        "Esc holds. "+note)
            return
        if job=="lift":
            from .lift import test_lift
            self.prepare_drive()
            self.notify("Lift test","One small lift and return. Esc requests hold.")
            controller = Ready(self.model,self.follower,self.cart,self.settings,None,self.feed,
                               self.stop,self.reset,self.notify,stroke_speed=self.stroke_speed)
            result = test_lift(controller,arm,root=self.root/"lifts")
            title,details = motion_text(result["motion"])
            self.events.put(("result",title,None))
            self.events.put(("prediction",details,None))
            self.notify("Holding","Lift test finished. Support before Release." if result["complete"]
                        else "Lift interrupted. Holding the measured pose.")
            return
        if job=="setup":
            if self.follower.owned:
                raise ValueError("Support and release before Setup")
            rig = survey(arm,self.follower,self.cart,self.feed,self.stop,self.notify)
            if rig is None or self.stop.is_set():
                self.notify("Setup cancelled","No camera changes saved.")
            else:
                save_fit(self.fit,rig,self.feed.devices,profile_id)
                self.notify("Setup saved","Level the paddle at your drop pose. Clear the path and press Ready.")
            self.disconnect()
            return
        if job not in ("ready","compare","ready_sweep","compare_sweep"):
            raise ValueError("Unknown operator command")
        role = "sweep" if job.endswith("_sweep") else "pan"
        self.comparison = job.startswith("compare")
        if role=="pan":
            rig = Desk.acquire(arm,q,self.feed.read(),self.feed.fast)
        else:
            rig = load_fit(self.fit,arm,self.feed.devices,profile_id)
        if self.feed.orange and rig.quality.get("profile")=="orange-contact":
            # Same optics, resolution and rotation. Exposure alone changes.
            rig.quality = dict(rig.quality,motion_profile="streak1",fast=self.feed.fast)
            rig.key = ("auto",self.feed.fast)
        elif rig.key!=("auto",self.feed.fast):
            raise ValueError("Match the saved exposure or repeat Setup")
        controller = Ready(self.model,self.follower,self.cart,self.settings,rig,self.feed,
                           self.stop,self.reset,self.notify,root=self.root,recorder=self.record,
                           role=role,committed=self.committed,strong_wrist=self.strong_wrist,
                           stroke_speed=self.stroke_speed,drive_opening=self.drive_opening,
                           predictive=self.predictive,continuous=self.continuous and isinstance(rig,Desk),
                           reactive=self.reactive and isinstance(rig,Desk),
                           reactive7=self.reactive7 and isinstance(rig,Desk),
                           reactive8=self.reactive8 and isinstance(rig,Desk))
        with controller.checkpoints(q) as store:
            self.impact = store.path.with_name("impact.json")
            self.history()
            count = store.memory.updates if store.memory else 0
            status = f"Restored {count:,} motor updates" if count else "Starting from CL694"
            if self.comparison:
                status = f"Fresh comparison    ·    {count:,} main updates kept separately"
            self.events.put(("memory",f"{role.upper()}    ·    {status}",None))
            data = self.feed.read()
            check(data,time.perf_counter(),fast=self.feed.fast)
            if not any(r["blade"] is not None for r in data["table"][-5:]):
                raise ValueError("No blade in table view. Check lighting and paddle visibility.")
            if self.stop.is_set():
                if not self.follower.owned:
                    self.disconnect()
                self.notify("Cancelled","Ready cancelled.")
                return
            if not self.follower.owned:
                self.follower.arm(JOINTS)
                self.home = np.array(self.cart.q_from_raw(self.follower.holding_targets)[:5])
            self.prepare_drive()
            if self.clips is not None and self.clips.remaining and job=="ready":
                self.clips.start()
                self.feed.clips = self.clips
            try:
                controller.run(self.home,store,comparison=self.comparison)
            finally:
                if self.clips is not None:
                    self.feed.clips = None
                    self.clips.stop()
        self.notify("Holding","Ready returns to the original drop pose. Support before releasing.")

    def worker(self):
        try:
            self.port,self.cal,self.cart,settings = profile()
            self.settings = drive_settings(settings,self.arm_output)
            self.settings.validate()
            self.fit = self.root/"survey.json"
            with Views(orange=True,fast=True,desk=True,edge_grip=self.edge_grip,direct=self.direct) as feed:
                self.feed = feed
                self.model = CL694()
                self.notify("Checking light","Selecting the camera exposure")
                feed.settle()
                face = "black" if self.edge_grip else "red"
                self.notify("Standby",f"{self.port}   ·   Support the paddle level with the {face} face visible. "
                            "Press Ready. No camera setup needed.")
                self.idle()
                while not self.closing.is_set():
                    job = self.jobs.get()
                    if self.closing.is_set():
                        break
                    try:
                        self.handle(job)
                    except Exception as exc:
                        traceback.print_exc()
                        if self.follower and self.follower.owned:
                            try:
                                self.follower.pause()
                                self.notify("Holding",str(exc))
                            except Exception as fault:
                                self.disconnect()
                                self.notify("Connection lost",f"Hold unconfirmed. {fault}")
                        else:
                            self.disconnect()
                            self.notify("Check setup",str(exc))
                    self.idle()
        except Exception as exc:
            traceback.print_exc()
            self.notify("Startup failed",str(exc))
        finally:
            if self.clips is not None:
                self.clips.close()
            self.disconnect()


def drive_settings(settings,arm_output):
    if arm_output>150:
        return replace(settings,speed_degrees=35,output_limit=arm_output,
                       gripper_output_limit=min(150,settings.output_for("gripper")))
    return replace(settings,speed_degrees=35)


BG,INK,MUTED,MINT = "#11181e","#eff5f9","#afbecb","#68e4b6"


class Window:
    def __init__(self,root,owner):
        self.root,self.owner = root,owner
        root.title("Bounce practice   /   SO-101")
        root.configure(bg=BG,padx=22,pady=18)
        root.resizable(False,False)
        self.busy = self.owned = self.fitted = False
        def label(text,size,color,**kw):
            return tk.Label(root,text=text,bg=BG,fg=color,font=("Segoe UI",size),
                            anchor="w",justify="left",**kw)
        def line(widget,n):
            widget.grid(row=n,column=0,columnspan=2,sticky="ew")
            return widget
        mode = "STRONG WRIST  ·  1.75° MAX" if owner.strong_wrist else "LOCAL"
        if owner.drive_opening:
            mode = "TWO-VIEW LIFT  ·  3° MAX"
        if owner.predictive:
            mode = "PREDICTIVE 2  ·  3° MAX" if owner.drive_opening else "PREDICTIVE"
        if owner.continuous:
            mode = "PREDICTIVE 3  ·  3° MAX"
        if owner.reactive:
            version = 8 if owner.reactive8 else 7 if owner.reactive7 else 6
            mode = f"REACTIVE {version}  ·  3° MAX"
        self.record_count = owner.clips.remaining if owner.clips else None
        if self.record_count:
            mode += f"  ·  REC {self.record_count}"
        mode += f"  ·  {owner.stroke_speed}°/s"
        mode += f"  ·  OUTPUT {owner.arm_output}"
        self.header = line(label(f"CL694   /   {mode}  •  ONLINE LEARNING",10,MUTED),0)
        if owner.predictive or owner.reactive:
            self.forecast = line(label("Camera feedback appears after a drop",10,MUTED),14)
        self.title = line(label("Loading table memory…",23,MINT),1)
        self.detail = line(label("Camera preview only",11,INK,height=2,wraplength=640,width=65),2)
        self.images,self.captions = [],[]
        for i,name in enumerate(("Table","Wrist")):
            img = tk.Label(root,bg="#080e13")
            img.photo = tk.PhotoImage(width=320,height=240)
            img.configure(image=img.photo)
            img.grid(row=3,column=i,padx=3,pady=(12,2))
            caption = label(name,10,MUTED)
            caption.grid(row=4,column=i,sticky="w",padx=4)
            self.images.append(img)
            self.captions.append(caption)
        bar = tk.Frame(root,bg=BG)
        self.result = line(label("Camera estimate    ·    Waiting for a completed drop",11,MINT,pady=2),5)
        self.prediction = line(label("Rise height and return position    ·    Evaluated after each drop",
                                     10,MUTED,height=3),7)
        self.history = line(label("Recent camera rises    ·    Ready loads previous results",10,MUTED),6)
        self.memory = line(label("Motor memory    ·    Ready restores saved learning and turns on autosave",10,MUTED),8)
        line(bar,9)
        def button(name,command,color="#33434e",fg=INK):
            b = tk.Button(bar,text=name,command=command,bg=color,fg=fg,relief="flat",
                          font=("Segoe UI",11,"bold"),padx=14,pady=9,state="disabled")
            b.pack(side="left",padx=3,pady=14,fill="x",expand=True)
            return b
        self.setup = button("Survey",lambda:self.start("setup"))
        self.test = button("Test hold",lambda:self.start("lift" if self.owned else "test_hold"))
        self.ready = button("Ready",lambda:self.start("ready"),MINT,BG)
        self.reset = button("Return",owner.reset.set)
        self.hold = button("Hold  ·  Esc",self.cancel,"#ffac83",BG)
        self.release = button("Release",self.supported)
        line(label("Ready enables torque and repeated drops. Keep the path clear and the base clamped.",10,MUTED),10)
        line(label("Test hold enables torque only. Lift test moves up and back once. Closing requests hold.",10,MUTED),11)
        self.compare = tk.BooleanVar(value=False)
        self.option = line(tk.Checkbutton(root,text="Compare fresh starts each drop   ·   Save separately",
                           variable=self.compare,anchor="w",bg=BG,fg=MUTED,selectcolor=BG,
                           activebackground=BG,activeforeground=MINT,font=("Segoe UI",10)),12)
        self.sweep = tk.BooleanVar(value=False)
        self.tracker = line(tk.Checkbutton(root,text="Use saved stereo survey and follow camera turns   ·   Experimental",
                            variable=self.sweep,anchor="w",bg=BG,fg=MUTED,selectcolor=BG,
                            activebackground=BG,activeforeground=MINT,font=("Segoe UI",10)),13)
        root.bind("<Escape>",lambda event:self.cancel())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.thread = Thread(target=owner.worker)
        self.thread.start()
        self.tick()

    def start(self,job):
        if self.busy or self.owner.closing.is_set():
            return
        self.busy = True
        self.owner.stop.clear()
        self.owner.reset.clear()
        for button in (self.setup,self.test,self.ready,self.release,self.option,self.tracker):
            button.configure(state="disabled")
        if job!="release":
            self.hold.configure(state="normal")
        if job=="ready":
            self.reset.configure(state="normal")
            if self.compare.get():
                job = "compare"
            if self.sweep.get():
                job += "_sweep"
        self.owner.jobs.put(job)

    def supported(self):
        if messagebox.askyesno("Release torque","Is the arm supported and ready for torque off?"):
            self.start("release")

    def cancel(self):
        self.owner.stop.set()
        self.reset.configure(state="disabled")

    def close(self):
        self.owner.closing.set()
        self.cancel()
        self.owner.jobs.put("close")
        self.title.configure(text="Closing…")
        self.finish()

    def finish(self):
        if self.thread.is_alive():
            self.root.after(50,self.finish)
        else:
            self.root.destroy()

    def tick(self):
        if self.owner.closing.is_set():
            return
        if self.record_count and self.owner.clips.remaining!=self.record_count:
            count = self.owner.clips.remaining
            self.header.configure(text=self.header["text"].replace(f"REC {self.record_count}",
                                  f"REC {count}" if count else "REC OFF"))
            self.record_count = count
        while True:
            try:
                event,a,b = self.owner.events.get_nowait()
            except Empty:
                break
            if event=="result":
                self.result.configure(text=a)
            elif event=="history":
                self.history.configure(text=a)
            elif event=="forecast":
                self.forecast.configure(text=a)
            elif event=="prediction":
                self.prediction.configure(text=a)
            elif event=="memory":
                self.memory.configure(text=a)
            elif event=="notice":
                self.title.configure(text=a)
                self.detail.configure(text=b)
            else:
                self.busy,self.fitted,self.owned = False,a,b
                self.test.configure(text="Lift test" if b else "Test hold",state="normal")
                self.option.configure(state="normal")
                self.tracker.configure(state="normal" if a else "disabled")
                for button,enabled in ((self.setup,not b),(self.ready,True),(self.release,b),
                                       (self.hold,False),(self.reset,False)):
                    button.configure(state="normal" if enabled else "disabled")
        if self.owner.feed:
            for i,preview in enumerate(self.owner.feed.previews):
                if not preview:
                    continue
                stamp,ppm,label = preview
                if ppm and time.perf_counter()-stamp<.25:
                    image = tk.PhotoImage(data=ppm,format="PPM")
                    self.images[i].configure(image=image)
                    self.images[i].photo = image
                elif ppm:
                    label = "Feed stale"
                name = ("Table","Wrist")[i]
                if self.owner.feed.orange:
                    colors = self.owner.feed.colors
                    profile = "Orange" if colors is None else "Auto"
                    name += " · "+(ball_label(colors) if colors else profile)
                if self.owner.feed.fast:
                    name += " · Fast"
                self.captions[i].configure(text=f"{name}    {label[:36]}")
        self.root.after(90,self.tick)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strong-wrist",action="store_true",
                        help="Try the earlier wrist lift on eligible unsurveyed Ready drops")
    parser.add_argument("--drive-opening",action="store_true",
                        help="Strong wrist plus up to 3 degrees on a two-camera opening lift")
    speeds = parser.add_mutually_exclusive_group()
    speeds.add_argument("--stroke-speed",type=int,choices=(35,70,100),default=35)
    speeds.add_argument("--fast-stroke",dest="stroke_speed",action="store_const",const=70,
                        help="Request 70 degrees/s for Lift test and drops, 35 for Ready returns")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--arm-output",type=int,choices=(150,300,400),default=150)
    outputs.add_argument("--output-300",dest="arm_output",action="store_const",const=300,
                        help="Request 300 raw arm output at Lift test or Ready until release, gripper 150")
    parser.add_argument("--edge-grip",action="store_true",help="Black face up and wrist view rotated left")
    parser.add_argument("--direct-cameras",action="store_true",help="Read both cameras locally without the JPEG monitor")
    parser.add_argument("--predictive",action="store_true",help="Bridge brief gaps and refine approach timing in desk mode")
    parser.add_argument("--continuous",action="store_true",help="Use direct cameras and the predictive follow-up controller")
    parser.add_argument("--reactive",action="store_true",help="Drive desk feedback from camera observations only")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--reactive-7",action="store_true",help="Use coordinated reactive strokes with lateral feedback")
    versions.add_argument("--reactive-8",action="store_true",help="Recover lift from encoders and reload on visible rebounds")
    parser.add_argument("--record-drops",type=int,choices=(1,2),default=0,
                        help="Save both native camera views locally for the next one or two Ready drops")
    args = parser.parse_args()
    if args.reactive_7 or args.reactive_8:
        if not args.edge_grip:
            parser.error("Reactive 7 and 8 require the black face and rotated wrist camera (--edge-grip)")
        args.reactive = True
    if args.record_drops and not args.reactive:
        parser.error("Drop recording requires --reactive")
    if args.reactive:
        if args.continuous or args.predictive:
            parser.error("Choose reactive or predictive control")
        args.continuous = args.direct_cameras = args.drive_opening = True
    elif args.continuous:
        args.predictive = args.direct_cameras = args.drive_opening = True
    cv2.setNumThreads(1)
    root = tk.Tk()
    Window(root,Operator(strong_wrist=args.strong_wrist,stroke_speed=args.stroke_speed,
                         arm_output=args.arm_output,drive_opening=args.drive_opening,
                         edge_grip=args.edge_grip,predictive=args.predictive,direct=args.direct_cameras,
                         continuous=args.continuous,reactive=args.reactive,record_drops=args.record_drops,
                         reactive7=args.reactive_7,reactive8=args.reactive_8))
    root.mainloop()


if __name__=="__main__":
    main()
