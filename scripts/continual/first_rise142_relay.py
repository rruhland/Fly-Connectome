"""Can a previously learned cross-view measurement supply the missing early cue?"""
from dataclasses import replace
from pathlib import Path
from time import process_time
import gzip
import json

from . import first_rise142_window as stage, wrist_entry106 as wrist
from .first_rise142_window import ROOT, source, clock, delivery, earlier

PLAN = ROOT/"WRIST.md"
PRIOR = Path("artifacts/cl2106_wrist_entry/prior.json")
SUMMARY = ROOT/"relay.json"
MODES = ("upturn","descent","linked")


class Input:
    """Causal indication followed by an external inhibit. No timing in the cue."""
    def __init__(self, mode, prior):
        if mode not in MODES:
            raise ValueError("unknown camera comparison")
        self.gate = stage.optics.Inhibit("descent" if mode=="linked" else mode)
        self.relay = wrist.Entry(wrist.Transfer(prior,"frozen")) if mode=="linked" else None

    def observe(self, obs, cue, fresh, accepted, permitted):
        if self.gate.first is not None:
            return False, None
        entry = self.relay.step(obs.frames,obs.blade,obs.time,accepted) if self.relay else None
        engaged = self.gate.observe(obs,cue,fresh,permitted)
        if permitted and entry is not None and not engaged:
            self.gate.first = [obs.time,"wrist",*entry[:4]]
            return True,entry
        return engaged,None


class Screen(source.feedback.Screen):
    replacement = None

    def read(self, frames, blade, accepted, now):
        cue,fresh = super().read(frames,blade,accepted,now)
        if self.replacement is None:
            return cue,fresh
        if self.replacement[0]!=accepted:
            raise ValueError("no matching side exposure")
        self.cue = source.feedback.Cue(*self.replacement)
        return self.cue,True


class Bench(source.app.play.live.replay.Optics):
    """Evaluator wrapper. The rate readout sees ordinary public cues only."""
    def __init__(self, mode, allow, prior, screen):
        super().__init__("paired")
        self.cues = Input(mode,prior)
        self.screen = source.feedback.Screen()
        self.destination = screen
        self.allow = allow
        self.first = None

    def observe(self, obs):
        info = super().observe(obs)
        cue,fresh = self.screen.read(obs.frames,obs.blade,info.stamp,obs.time)
        engage,external = self.cues.observe(obs,cue,fresh,info.stamp,self.allow(obs.time))
        self.first = self.cues.gate.first
        self.destination.replacement = external
        return replace(info,engage=engage)


def inputs(files):
    data = json.loads(PRIOR.read_bytes())
    assert data["pins"] == delivery.pins(map(Path,data["pins"]))
    window = json.loads(stage.RESULT.read_bytes())
    assert window["pins"] == delivery.pins(map(Path,window["pins"]))
    files.update({PRIOR,PLAN,Path(__file__),stage.RESULT,*map(Path,data["pins"]),*map(Path,window["pins"])})
    return data["prior"],window["outcomes"]


def pilot():
    t = process_time()
    files = set()
    prior,results = inputs(files)
    sample = json.load(gzip.open(stage.ARCHIVE))
    assert sample["pins"] == earlier.materials()[-1]
    records,stats = {},{}
    for name,rows in sample["results"].items():
        stats[name],records[name] = {},{}
        for delay in stage.TIMES:
            allowed = stage.interlock(delay)
            starts,leads = [],[]
            for row,passive in zip(rows,results[name],strict=True):
                interlock = Input("linked",prior)
                model = source.app.play.live.replay.Optics("paired")
                screen = source.feedback.Screen()
                for step in clock.reader.parse(row["record"]).steps:
                    obs = clock.active.public(step.observation)
                    info = model.observe(obs)
                    cue,fresh = screen.read(obs.frames,obs.blade,info.stamp,obs.time)
                    event,external = interlock.observe(obs,cue,fresh,info.stamp,allowed(obs.time))
                    if event:
                        break
                first = interlock.gate.first
                starts.append(first)
                if first is None:
                    assert delay is None
                    leads.append(None)
                else:
                    assert first[0]-7/30.>=max(0.,delay)-1.e-9
                    leads.append(passive["impact"][3]-(first[0]-7/30.))
            records[name][str(delay)] = starts
            stats[name][str(delay)] = dict(stage.summarize(leads),
                extra=sum(bool(r and r[1]=="wrist") for r in starts))
            print(name,delay,stats[name][str(delay)],flush=True)
    doc = dict(records=records,stats=stats,pins=delivery.pins(files),cpu=process_time()-t)
    payload = json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if SUMMARY.exists():
        old=json.loads(SUMMARY.read_bytes())
        old["cpu"]=doc["cpu"]
        assert old==json.loads(payload)
    else:
        SUMMARY.write_text(payload)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    pilot()
