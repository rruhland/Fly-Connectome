"""Simulated clocks and issued feedback. Never read from a device or launch a player."""
import csv
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from statistics import median
import subprocess

import numpy as np

from . import ready_clock92 as active, ready_clock92_field as physics
from . import ready_transfer85_queue as pairing, release_optics_images as images
from .ready_clock92 import reader,TICK

SOURCE = "artifacts/real_bouncing/desk65/"
GAPS = {55:.0665,58:.0688}  # approximately reported in Desk 65, no successful exchange here
REGULAR = 1./30
STATUS = .010941
ORIGIN = -.25


def blob(path):
    return subprocess.check_output(["git","show",reader.PIN+":"+path])


@lru_cache(maxsize=1)
def clocks():
    """Only stage times from the public active samples and write vs retain status."""
    raw = blob(SOURCE+"readings.csv")
    samples = {j:[] for j in range(51,59)}
    for row in csv.DictReader(raw.decode().splitlines()):
        j = int(row["id"])
        if j in samples:
            values = [float(row[k])/1000. for k in
                      ("read_ms","read_duration_ms","sense_ms","choose_ms","convert_ms","ack_ms")]
            samples[j].append((*values,row["wrote"]=="1"))
    data = sum(samples.values(),[])
    assert len(data)==205 and all(sum(x[1:6])<.05 for x in data)
    medians = {w:tuple(median(x[i] for x in data if x[-1]==w) for i in range(2,6))
               for w in (False,True)}
    return samples,medians,sha256(raw).hexdigest()


class Cadence:
    def __init__(self,mode,j):
        if mode not in ("batch","roll","paced","receipt","ready","frozen","skip"):
            raise ValueError("unknown cadence")
        self.measured = mode in ("receipt","ready","frozen")
        self.paced = mode not in ("batch","roll","skip")
        self.gap = GAPS.get(j+51) if mode in ("ready","frozen") else None
        self.rows = clocks()[0][j+51]
        self.n = 0
        self.extended = self.replaced = 0
        self.start = None
        self.mode = mode
        self.first = 0. if mode=="batch" else -7*REGULAR
        self.now = self.first
        self.duration = STATUS
        self.history = []

    def stages(self,wrote):
        if not self.measured:
            return .0004,.0006,.00004,.006562
        if self.n>=len(self.rows):
            self.extended += 1
            return clocks()[1][wrote]
        row = self.rows[self.n]
        if row[-1]!=wrote:
            # Do not substitute a logged retention profile for a new write.
            self.replaced += 1
            return clocks()[1][wrote]
        return row[2:6]

    def next(self,frames,enabled):
        self.history.extend((f.stamp,f.processed) for f in frames)
        if enabled:
            if self.start is None:
                self.start = self.now
            self.n += 1
            if self.measured and self.n<len(self.rows):
                self.now = self.start+self.rows[self.n][0]
                self.duration = self.rows[self.n][1]
            elif self.gap and self.n==len(self.rows):
                self.now += self.gap
                return False
            else:
                self.now += REGULAR
                self.duration = STATUS
        else:
            interval = active.arrival(self.now,self.history) if self.paced and self.duration<=.014 else None
            if self.mode=="skip" and abs(self.now+6*REGULAR)<1e-8:
                interval = 2*REGULAR
            self.now += interval or REGULAR
        return True


class Rolling:
    """Clocked CL1954 streams. Renderer and protected physical state stay in the evaluator."""
    def __init__(self,camera,initial,*,batch,scene="drop"):
        self.queue = pairing.DeskQueue()
        self.side,self.arm = getattr(camera,"pair",camera)._streams
        for sensor in (self.side,self.arm):
            sensor.next -= .4
            if sensor.full is not None:
                first = images.cam.geometry(initial[0])
                hand = images.Hand(first.ball,camera.seed,scene)
                sensor.full = images._Exposure(sensor.full,sensor.cfg,hand,first)
            elif scene!="drop":
                raise ValueError("Hand scenes require paired images")
        self.start = -.45 if batch else ORIGIN
        self.blade = None
        if not batch:
            setup = list(self.side.read_until(self.start,initial,0.))[-4:]
            self.blade = self.reference(setup)
        self.history = []

    @staticmethod
    def reference(rows):
        faces = [f for t,done,f,b in rows if f and 45<f[2]<178]
        if len(faces)>=3:
            blade = np.median(faces,axis=0)
            if np.count_nonzero(np.linalg.norm(faces-blade,axis=1)<10.)>=3:
                return tuple(blade.tolist())
        return None

    def take(self,now,history):
        rows = [s for s in self.side.read_until(now,history,0.) if s[0]>self.start]
        if self.blade is None and self.start==-.45:
            self.blade = self.reference(rows)
        frames = [reader.Frame(t,done,face[:2] if face else None,ball,None,None,None,False,None)
                  for t,done,face,ball in rows[-12:]]
        arm = [(t,done,b) for t,done,_,b in self.arm.read_until(now,history,0.)]
        return self.queue.deliver(now,frames,arm)


def shift(frames,origin):
    return tuple(replace(f,stamp=f.stamp-origin,processed=f.processed-origin,
            wrist_stamp=None if f.wrist is None else f.wrist_stamp-origin,
            wrist_processed=None if f.wrist is None else f.wrist_processed-origin) for f in frames)


def envelope(home,blade,start):
    return dict(version=3,synthetic=True,active=None,start=start,home=home,limits=[[-4.,4.]]*5,
        drive=dict(joints=list(reader.JOINTS)),center=[0.]*3,samples=[],marks=[],exchanges=[],
        table_processing=[],survey=dict(profile="desk1",blade=list(blade)),
        onset=dict(profile="pause2",wrist=[]),terminal_feedback=None,
        wrist_relay=dict(profile="react1",holds=[],resumed=[],uses=[],bridges=[]))


def capture(d,frames,now):
    for f in frames:
        d["samples"].append(dict(sampled=now,stamp=f.stamp,point=None))
        d["marks"].append([None if x is None else list(x) for x in (f.face,f.ball,f.wrist)])
        d["table_processing"].append([f.stamp,f.processed,True])
        d["onset"]["wrist"].append(None if f.wrist is None else [f.wrist_stamp,f.wrist_processed])


def play(params,camera,mode,j,model,curve,scene="drop"):
    """One simulated trial. Source labels select the environment, never the policy."""
    cadence = Cadence(mode,j)
    world = physics.Field(params)
    view = Rolling(camera,world.start,batch=mode=="batch",scene=scene)
    actor = active.Actor(model,curve)
    ref = home = params[:5].tolist()
    record = None
    stop = "Time limit"
    expiry = 2.
    while cadence.now < 2.-1e-8:
        now = cadence.now
        encoder,history = world.read(max(0.,now))
        frames = view.take(now,history)
        if view.blade is None:
            return dict(record=None,end="missing registration",blocked=False,until=0.),curve
        if record is None:
            record = envelope(home,view.blade,view.start)
        idle_gap = bool(record["exchanges"] and now-record["exchanges"][-1]["sampled"]>.055)
        q = (params[:5]+np.r_[0.,np.rint(encoder),0.]*TICK).tolist()
        obs = reader.Observation(now-cadence.first,None,tuple(q),tuple(ref),None,None,
                                 view.blade,shift(frames,cadence.first),False,False,True)
        req = actor.predict(obs,idle_gap=idle_gap)
        if scene!="drop" and req.enabled:
            # A supported scene cannot authorize an issue. Stop before
            # any synthetic active exchange. No teacher reaches the actor.
            return dict(record=None,end="false cue",blocked=True,until=now),curve
        capture(record,frames,now)
        if req.ended:
            assert req.reason=="expired" and record["active"] is not None
            record["terminal_feedback"] = dict(sampled=now,q=q,ref=ref)
            stop = "Optical stream expired"
            expiry = now
            break
        step = [round(x/TICK) for x in req.change]
        issued = [v+n*TICK for v,n in zip(ref,step,strict=True)]
        first = req.enabled and record["active"] is None
        if first:
            assert now>=0.
            record["active"] = now
        wrote = bool(first or any(step))
        retained = req.enabled and not wrote
        delays = cadence.stages(wrote) if req.enabled else (.0004,.0001,.00004,.0001)
        sensed = now+delays[0]
        chosen = sensed+delays[1]
        before = chosen+delays[2]
        ack = before+delays[3]
        if req.enabled:
            world.receive(ack,active.base.counts(issued,home)[1:4])
        event = reader.Receipt(tuple(issued),ack-cadence.first,wrote,retained,False,False,True)
        actor.accept(event)
        line = dict(start=now-cadence.duration,sampled=now,sensed=sensed,chosen=chosen,before_write=before,
                    ack=ack,q=q+[0.],ref=ref+[0.],issued=issued+[0.],late=False,wrote=wrote,
                    request=[x/reader.STRIDE for x in req.change])
        if req.enabled:
            line.update(output_caps_raw=[0]*6,retained=retained)
        if idle_gap:
            line["idle_gap"] = True
        record["exchanges"].append(line)
        ref = issued
        if not cadence.next(frames,req.enabled):
            stop = "Timing discontinuity"
            expiry = cadence.now
            break
    record["summary"] = dict(demo=False,role="pan",cycles=len(record["exchanges"]),
            captures=len(record["samples"]),detected_release=record["active"] is not None,end=stop)
    if stop=="Timing discontinuity":
        record["summary"]["interval_fault"] = {"interval_ms":cadence.gap*1000}
    replay = active.replay(record,model,curve)
    verify(replay)
    learned = replay.memory if mode!="frozen" else curve
    if scene!="drop":
        assert record["active"] is None and learned==curve
        return dict(record=record,end="no cue",blocked=False,until=2.),curve
    result = grade(world,record,expiry)
    result["tail"] = tail(view,world,expiry) if record["active"] is not None else []
    result.update(record=record,end=stop,until=expiry,blocked=False,extended=cadence.extended,
                  substituted_timing=cadence.replaced,reasons=replay.reasons)
    return result,learned


def verify(replay):
    for step,p in zip(replay.attempt.steps,replay.proposals):
        o,r = step.observation,step.receipt
        assert p.enabled==o.active and tuple(x+y for x,y in zip(o.ref,p.change))==r.issued
        assert not p.ended
    assert len(replay.proposals)==sum(s.receipt is not None for s in replay.attempt.steps)


def grade(world,record,expiry):
    """Continue the retained reference through the next 500 ms. Scoring only."""
    c = physics.rig.c
    _,full = world.read(max(2.,expiry+.5))
    active_rows = [row for row in record["exchanges"] if row["wrote"] or row.get("retained")]
    end = expiry if active_rows else 0.
    measured = full[1:]
    dense = measured[measured[:,0]<=end]
    hits = c.contacts(dense) if len(dense) else []
    heights = physics.rig.play.lift.common_heights(dense,c)
    power = physics.rig.play.lift.streak(hits,heights,.045)
    t = np.arange(1,61)/30.
    index = full[:,0].searchsorted(t+1e-10,side="right")-1
    q = np.vstack([np.zeros(5),full[index,c.Q]])
    ref = np.array([active.base.counts(row["issued"][:5],record["home"]) for row in active_rows])
    acks = np.array([row["ack"] for row in active_rows])
    u = np.zeros_like(q)
    if len(ref):
        u[1:] = np.vstack([np.zeros(5),ref])[acks.searchsorted(t,side="right")]
    movement = physics.rig.play.s.audit.motion(np.array([u,q])).tolist()
    held = full[full[:,0].searchsorted(end+np.arange(16)/30.+1e-10,side="right")-1,c.Q]
    return dict(active=bool(active_rows),power=power,start=record["active"],contacts=len(hits),
        held=float(np.linalg.norm(np.diff(held,axis=0),axis=1).sum()),motion=movement,
        dense_hash=sha256(full.tobytes()).hexdigest(),markers=len(dense))


def tail(view,world,expiry):
    """Independent hold witness. These frames NEVER enter replay or a v3 capture."""
    trace = []
    for i in range(1,16):
        t = expiry+i/30.
        count = world.samples[:world.count+1,0].searchsorted(t,side="right")
        frames = view.take(t,world.samples[:count])
        for f in frames:
            if f.stamp>=expiry:
                trace.append([t,f.stamp,f.processed,None if f.face is None else list(f.face)])
    return trace
