"""Withhold all permission and inspect the onset of each optical indication."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import first_rise142 as optics, clock_power132_panel as earlier
from .clock_power132_panel import source, clock

ROOT = Path("artifacts/cl2142_first_rise")
PLAN = ROOT/"PROTOCOL.md"
ARCHIVE = ROOT/"inhibited.json.gz"
RESULT = ROOT/"window.json"
delivery = source.delivery
# Seconds since modeled release. None represents no permission at all.
# A negative value represents an already permitted field before the first frame.
PRIOR = -1.
TIMES = (None,PRIOR,0.,.05,.10,.15,.20)


class BenchVision(source.app.play.live.replay.Optics):
    """Same public image acceptance as CL2111. Authorization belongs to the evaluator."""
    def __init__(self, mode, allow):
        super().__init__("paired")
        self.inhibit = optics.Inhibit(mode)
        self.screen = source.feedback.Screen()
        self.allow = allow
        self.first = None

    def observe(self,obs):
        info = super().observe(obs)
        cue,fresh = self.screen.read(obs.frames,obs.blade,info.stamp,obs.time)
        engage = self.inhibit.observe(obs,cue,fresh,self.allow(obs.time))
        self.first = self.inhibit.first
        return replace(info,engage=engage)


def interlock(t):
    """Only the bench converts between recording stamps and the external schedule."""
    if t not in TIMES:
        raise ValueError("not a registered permission condition")
    beginning = -7*clock.stream.REGULAR
    return lambda read: bool(t is not None and read+beginning>=t-1.e-10)


def measure(p,cfg,row):
    w = clock.physics.Field(p,law=cfg["law"],tool=cfg["tool"])
    _,full = w.read(1.1)
    a = clock.C.contacts(full)
    assert len(a)
    assert not row["active"] and row["power"]==0
    assert not any(v["wrote"] or v.get("retained") or any(v["request"]) for v in row["record"]["exchanges"])
    indications = {}
    for t in TIMES:
        gate = optics.Inhibit("descent")
        model = source.app.play.live.replay.Optics("paired")
        screen = source.feedback.Screen()
        auth = interlock(t)
        for step in clock.reader.parse(row["record"]).steps:
            obs = clock.active.public(step.observation)
            info = model.observe(obs)
            cue,fresh = screen.read(obs.frames,obs.blade,info.stamp,obs.time)
            if gate.observe(obs,cue,fresh,auth(obs.time)):
                break
        lead = None
        if gate.first is not None:
            first = gate.first
            lead = a[0,3]-(first[0]-7*clock.stream.REGULAR)
            assert first[0]-7*clock.stream.REGULAR>=max(0.,t)-1.e-9
        starts = [gate.evidence.side,gate.evidence.down,gate.evidence.turn]
        indications[str(t)] = dict(first=gate.first,lead=lead,lead_sensors=[
            float(a[0,3]-s+7*clock.stream.REGULAR) if s is not None else None for s in starts])
    assert indications[str(None)]["first"] is None
    return dict(impact=a[0].tolist(), second=a[1].tolist() if len(a)>1 else None,
                indications=indications)


def summarize(items):
    data = [v for v in items if v is not None]
    return dict(present=len(data),before=sum(v>0 for v in data),one=sum(v>=1/30. for v in data),
                two=sum(v>=2/30. for v in data),three=sum(v>=3/30. for v in data),
                lead_ms=np.quantile(np.array(data)*1000.,[.1,.5,.9]).tolist() if data else None)


def run():
    t = process_time()
    models,original,params,pins = earlier.materials()
    data,stats,results = {},{},{}
    for name in ("ordinary","higher"):
        rows,counts = [],[]
        for i in range(8):
            field,cam,cfg = earlier.room(name,i)
            for j,p in enumerate(field):
                player = source.Skill("original",models,original)
                actor = player.session(params)
                actor.vision = BenchVision("descent", interlock(None))
                row = clock.play(p,cam(j),j,actor,profile=player.profile,**cfg[j])
                evidence = measure(p,cfg[j],row)
                for tag, lead in zip(("side","down","turn"),
                     evidence["indications"]["None"]["lead_sensors"],strict=True):
                    observed = getattr(actor.vision.inhibit.evidence,tag)
                    if observed is None:
                        assert lead is None
                    else:
                        assert abs(lead-(evidence["impact"][3]-observed+7*clock.stream.REGULAR))<1.e-9
                rows.append(row)
                counts.append(evidence)
        data[name],results[name] = rows,counts
        s = {k:summarize([x["indications"]["None"]["lead_sensors"][j] for x in counts])
             for j,k in enumerate(("side","paired","upturn"))}
        s.update({str(v):summarize([x["indications"][str(v)]["lead"] for x in counts]) for v in TIMES})
        print(name,s,flush=True)
        stats[name] = s
    doc = dict(pins=pins,results=data)
    raw = json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if ARCHIVE.exists():
        assert gzip.decompress(ARCHIVE.read_bytes())==raw
    else:
        ARCHIVE.write_bytes(gzip.compress(raw,compresslevel=4,mtime=0))
    obj = dict(outcomes=results,stats=stats,cpu=process_time()-t,
                 pins=delivery.pins({Path(__file__),PLAN,ARCHIVE,Path(optics.__file__)}))
    payload = json.dumps(obj, sort_keys=True,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    if RESULT.exists():
        old = json.loads(RESULT.read_bytes())
        old["cpu"] = obj["cpu"]
        assert old==json.loads(payload)
    else:
        RESULT.write_text(payload)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    run()
