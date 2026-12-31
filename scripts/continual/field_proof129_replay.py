"""CL2129. Rebuild the independent stationary image history and reissue.

Use the numeric v3 observation and actual receipt stream to check all
post-start commands. Reintegrate the simulated arm and ball from receipts.
"""
from dataclasses import asdict
import json
import numpy as np

from . import field_proof129_play as play, pitch_field as lift
from .field_proof129_play import active, reader, second, sight, sim

c = sim.physics.rig.c


def plain(data):
    return json.loads(json.dumps(data,allow_nan=False))


class Waiting:
    """Cache only stationary observations. Earlier actors see only their prefix."""
    def __init__(self, room, j):
        name, i, scene = play.ROOMS[room]
        self.params, self.world, self.view = second.setup(name,i,j,scene)
        self.cad = sim.Cadence("ready",j)
        self.data = []

    def images(self, n, obs):
        if n == len(self.data):
            t = self.cad.now
            _, samples = self.world.read(max(0.,t))
            frames = self.view.take(t,samples)
            self.data.append((t-self.cad.first,sim.shift(frames,self.cad.first),
                              play.pilot.image_pair(self.view,frames,self.cad.first)))
            assert self.cad.next(frames,False)
        time, frames, pair = self.data[n]
        assert obs.blade==self.view.blade and obs.time==time and obs.frames==frames
        return pair


def reissue(row, model, key, curve, stream):
    actor = sight.Actor(model,curve,play.ROLES[key])
    trace = active.Trace()
    record = row["record"]
    assert plain(asdict(curve))==row["before"]
    n, count, moving, current = 0, 0, 0, 0
    cadence = sim.Cadence("ready",row["j"])
    for event in reader.iter_events(record):
        if isinstance(event, reader.Observation):
            obs = active.public(event)
            if not actor.active:
                actor.tracker.images = stream.images(n,obs)
            req = actor.predict(obs)
            assert req.ended == (event.start is None)
            assert actor.tracker.event == row["timings"][n][0]
            if event.start is None:
                assert req.reason=="expired"
                continue
            assert req.enabled==event.active
        elif isinstance(event,reader.Request):
            assert tuple(x/reader.STRIDE for x in req.change)==event.normalized
        elif isinstance(event,reader.Receipt):
            assert event.valid and tuple(x+y for x,y in zip(obs.ref,req.change))==event.issued
            a = record["exchanges"][n]
            expected = cadence.stages(event.wrote) if req.enabled else (.0004,.0001,.00004,.0001)
            assert a["sampled"]==cadence.now and a["start"]==cadence.now-cadence.duration
            assert a["sensed"]==a["sampled"]+expected[0]+play.charge(key,actor.tracker.event)
            assert a["chosen"]==a["sensed"]+expected[1]
            assert a["before_write"]==a["chosen"]+expected[2]
            assert a["ack"]==a["before_write"]+expected[3]
            frames = sim.shift(obs.frames,-cadence.first)
            # Restore exact unshifted times for the original idle scheduler.
            packet = record["samples"][count:count+len(frames)]
            times = record["table_processing"][count:count+len(frames)]
            count += len(frames)
            frames = [sim.replace(f, stamp=x["stamp"], processed=t[1])
                      for f,x,t in zip(frames,packet,times,strict=True)]
            if not cadence.next(frames,req.enabled):
                assert row["end"]=="Timing discontinuity" and n+1==len(record["exchanges"])
            actor.accept(event)
            trace.observe(obs,req,event)
            n += 1
    assert actor.tracker.checks==row["checks"] and actor.tracker.turn==row["turn"]
    assert n==len(record["exchanges"])
    learned, reasons = play.learn(record,curve,trace)
    assert reasons==row["reasons"]
    if key=="original":
        ref = active.replay(record,model,curve)
        sim.verify(ref)
        assert ref.memory==learned and ref.reasons==reasons
    if key=="frozen" or reasons:
        if reasons:
            assert learned==curve
        learned = curve
    assert plain(asdict(learned))==row["after"]
    for a, r, b in reader.parse(record).transitions():
        if r.retained:
            current += 1
            moving += any(active.base.counts(b.q,a.q))
    row.update(reads=n, retained=current, moved=moving)
    return learned


def movement(data):
    """All five joint axes, sampled on the same 30 Hz clock."""
    return [sim.physics.rig.play.s.audit.motion(np.asarray(data)[:,:,j:j+1]).tolist()
            for j in range(5)]


def restore(params,row):
    data = row["record"]
    field = sim.physics.Field(params)
    end = data["terminal_feedback"]
    rows = data["exchanges"]
    times, steps = [],[]
    for a in rows+([end] if end else []):
        enc,_ = field.read(max(0.,a["sampled"]))
        q = (params[:5]+np.r_[0.,np.rint(enc),0.]*sim.TICK).tolist()
        assert q==a["q"][:5]
        if a.get("wrote") or a.get("retained"):
            counts = active.base.counts(a["issued"][:5],data["home"])
            field.receive(a["ack"],counts[1:4])
            steps.append(counts)
            times.append(a["ack"])
    grade = sim.grade(field,data,row["until"])
    assert all(row[k]==v for k,v in grade.items())
    full = field.samples[:field.count+1]
    dense = full[1:1+grade["markers"]]
    hits = c.contacts(dense)
    heights = lift.common_heights(dense,c)
    values = {str(h):lift.streak(hits,heights,h*.001) for h in (25,45,50)}
    assert values["45"]==row["power"]
    t = np.arange(1,61)/30.
    q = np.vstack((np.zeros(5),full[full[:,0].searchsorted(t+1e-10,side="right")-1,c.Q]))
    u = np.zeros_like(q)
    if times:
        u[1:] = np.vstack((np.zeros(5), steps))[np.searchsorted(times,t,side="right")]
    after = (row["until"] if times else 0.)+np.arange(16)/30.
    tail = full[full[:,0].searchsorted(after+1e-10,side="right")-1,c.Q]
    first_moved = next((a["sampled"] for a in rows if a["q"][:5]!=data["home"]),None)
    row.update(issued=steps, hits=hits.tolist(), heights=heights, levels=values,
               ack=times[0] if times else None, axes=movement([u,q]),
               first_motion=first_moved, held_axes=np.abs(np.diff(tail,axis=0)).sum(axis=0).tolist())
    return dense[:,c.Q].copy()
