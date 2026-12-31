"""Reissue in scalar arithmetic and reconstruct grades on the original clock."""
from collections import Counter
from math import tanh
import gzip
import json

import numpy as np

from . import first_rise142_panel as panel, clock_power132_verify as verify
from .first_rise142_panel import stage, source, relay, PROFILE
from .clock_power132_verify import shadow, TICK, reader


class Rates(shadow.Drive):
    def __init__(self,memory,weights):
        super().__init__(memory)
        self.weights = weights
        self.units = [0.]*12

    def read(self,h,v,y,t,fresh,ref,u,q,dq):
        def norm(a,scale):
            return shadow.clip(shadow.avg(a)/scale)
        z,vel = shadow.clip((h-.065)/.10),shadow.clip(v/1.4)
        gap = shadow.clip((shadow.avg(ref)-shadow.avg(q))/14.)
        rate,response = norm(u,6.),norm(dq,5.)
        signals = [z,vel,z*vel,gap,rate,response,shadow.clip(y/.014),abs(vel),
                   (u[0]-u[2])/10.,z*gap,vel*rate,vel*response]
        old = self.units
        self.units = [tanh(.63*old[k]+.37*old[(k+3)%12]-.52*old[k-3]+.64*x)
                      for k,x in enumerate(signals)]
        for j in range(3):
            bias = self.weights[16*j]
            for i,x in enumerate(self.units):
                bias += self.weights[48+12*j+i]*x
            self.memory.w[16*j] = bias
        return super().read(h,v,y,t,fresh,ref,u,q,dq)


class Independent(shadow.Actor):
    def _command(self, obs, ref, q, dq, cue):
        if not self.direct:
            return super()._command(obs,ref,q,dq,cue)
        fresh = False
        if cue.stamp!=self.stamp:
            mark = next((f for f in reversed(obs.frames) if f.stamp==cue.stamp
                         and f.face is not None and f.processed<=obs.time),None)
            if mark is not None:
                self.y = (obs.blade[1]-mark.face[1])*.076/obs.blade[2]
                self.stamp = cue.stamp
                fresh = True
        value = self.drive.read(cue.height,cue.speed,self.y,cue.stamp,fresh,ref,self.rate,q,dq)
        pitch = [shadow.base._bound(y,r,u)*TICK for y,r,u in zip(value,ref,self.rate,strict=True)]
        return (0.,*pitch,0.)

    def predict(self, obs, *, idle_gap=False):
        assert self.pending is None and obs.valid and not obs.hold and not obs.resumed
        if self.when is None:
            assert not idle_gap
            self.zero, self.home = obs.q,obs.ref
        else:
            dt = obs.time-self.when
            if idle_gap:
                assert .055<dt<=.085+1.e-8 and self.idle and not self.active
                assert obs.ref==self.home
            else:
                assert .016-1.e-8<=dt<=.055+1.e-8
            assert obs.ref==self.expected
        assert self.stop is None
        self.when,self.pending = obs.time,obs.ref
        vision = self.tracker.observe_frames(obs.time,obs.blade,obs.frames)
        cue,fresh = self.screen.read(obs.frames,obs.blade,vision.stamp,obs.time)
        trigger = False
        if not self.active:
            trigger,extra = self.input.observe(obs,cue,fresh,vision.stamp,self.allow(obs.time))
            if extra is not None:
                assert extra[0]==vision.stamp
                cue = self.screen.cue = source.feedback.Cue(*extra)
                fresh = True
            if trigger:
                self.trigger = self.input.gate.first
                self.active = True
        elif cue is None:
            self.stop = "expired"
        ref = shadow.counts(obs.ref,self.home)[1:4]
        q = shadow.counts(obs.q,self.zero)[1:4]
        assert max(map(abs,ref))<=34 and max(map(abs,self.rate))<=8
        change = (0.,)*5
        enabled = self.active and not self.stop
        if enabled:
            change = self._command(obs,ref,q,shadow.base._subtract(q,self.last_q),cue)
        self.last_q = q
        return shadow.base.Proposal(change, enabled, bool(self.stop), self.stop or "ok",
                                    cue, trigger, vision.rebound)


def reissue(k,models,prior,before,lesson,row,attempt):
    assert before==lesson["before"]
    w,mode,cue,delay,direct = panel.prescription(k,models)
    actor = Independent(dict(verify.frozen(),face=w[:48].tolist()),
                        shadow.Memory(face=tuple(before)), "face_only")
    actor.drive.memory.mode = mode
    actor.drive = Rates(actor.drive.memory,w.tolist())
    actor.direct = direct
    actor.input = relay.Input(cue,prior)
    actor.allow = stage.interlock(delay)
    exchanges = row["record"]["exchanges"]
    for n,step in enumerate(attempt.steps):
        obs,receipt = step.observation,step.receipt
        idle = bool(receipt and exchanges[n].get("idle_gap",False))
        request = actor.predict(shadow.public(obs),idle_gap=idle)
        if receipt is None:
            assert request.ended and request.reason=="expired" and not any(request.change)
            continue
        assert request.enabled==obs.active and not request.ended
        assert tuple(a+b for a,b in zip(obs.ref,request.change,strict=True))==receipt.issued
        actor.accept(receipt)
    assert actor.trigger==lesson["cue"] and actor.drive.errors==lesson["errors"]
    after = actor.drive.memory.save() if attempt.eligible and mode=="carry" else before
    assert after==lesson["after"]
    return after


def read(name,i,files):
    path = panel.path(name,i)
    files.add(path)
    blob = json.load(gzip.open(path))
    models,_,prior,pins = panel.materials()
    assert blob["name"]==name and blob["i"]==i and blob["pins"]==pins
    p,_,cfg = panel.room(name,i)
    roles = panel.roles(name)
    rows = {k:[] for k in roles}
    histories = {k:[0.]*9+[0] for k in roles}
    counters = Counter()
    assert len(blob["trials"])==8
    for j,case in enumerate(blob["trials"]):
        cache = {}
        for k in roles:
            entry = case["roles"][k]
            idx = entry["index"]
            row = case["paths"][idx]
            if idx not in cache:
                attempt = reader.parse(row["record"])
                cache[idx] = (attempt,verify.recover(p[j],cfg[j],j,row,attempt))
                counters["paths"] += 1
            attempt,measure = cache[idx]
            before = histories[k]
            histories[k] = reissue(k,models,prior,before,entry,row,attempt)
            counters["reads"] += len(attempt.steps)
            if measure["receipts"]:
                v = np.diff(measure["receipts"],axis=0,prepend=np.zeros((1,3)))
                assert np.max(abs(v))<=PROFILE[0]
                assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))))<=PROFILE[1]
            issue = next((z["ack"] for z in row["record"]["exchanges"] if any(z["request"])),None)
            changed = next((z["sampled"] for z in row["record"]["exchanges"]
                            if z["q"][:5]!=row["record"]["home"]),None)
            rows[k].append(dict(i=i,j=j,idx=idx,issue=issue,changed=changed,
                                cue=entry["cue"],updated=histories[k]!=before,**measure,
                                **{a:b for a,b in row.items() if a!="record"}))
        if not j:
            assert rows["carry"][-1]["idx"]==rows["reset"][-1]["idx"]
    return rows,counters,blob["cpu"]
