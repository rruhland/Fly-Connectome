"""CL2046. Full simulated free drops with two stationary optical estimates."""
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import response_rate39_live as acquired, release_sight41_fit as optics
from .release_sight41_fit import scene,learner,archive
from .release_sight41_scene import setup,review
from .response_rate39_live import live,delivery,dev

ROOT = Path("artifacts/cl2046_sight_play")
LOCK = ROOT/"inputs.sha256"
PARAMS = acquired.ROOT/"unconditional.npz"
N, M = setup.N,setup.M
ROLES = ("paired","learned","frozen")


def inputs():
    deps = {Path(__file__).resolve().relative_to(Path.cwd()),ROOT/"PROTOCOL.md",
            PARAMS,optics.LOCK}
    for f in (optics.LOCK,acquired.ROOT/"files.sha256"):
        for line in f.read_text().splitlines():
            recorded,name = line.split(maxsplit=1)
            if not name.startswith("scripts/") and f!=optics.LOCK:
                continue
            path = Path(name)
            assert sha256(path.read_bytes()).hexdigest()==recorded
            deps.add(path)
    deps.update(Path(m.__file__).resolve().relative_to(Path.cwd())
                for m in (archive,acquired,acquired.motor,live,live.pilot,live.replay,live.s))
    deps.update(optics.ROOT/f"original-{i}.json.gz" for i in range(N))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(deps))


@lru_cache(maxsize=1)
def readout():
    return archive.load(optics.FILE)["models"]["both"]["spec"]


class Compare:
    """Only observed public marks, completed images and host clocks."""
    def __init__(self,mode):
        if mode not in ("paired","learned"):
            raise ValueError("Unknown optical contrast")
        self.mode = mode
        self.reference = scene.public.legacy.Observer()
        self.watch = scene.public.Observer()
        self.trace = learner.Evidence(learner.Readout(readout()))
        self.images = None
        self.rows = []

    def observe(self,obs):
        args = obs.time,obs.blade,obs.frames,self.images
        paired = self.reference.read(*args)
        evidence = self.watch.read(*args)
        assert evidence["paired"]==paired.paired
        results = self.trace.update(evidence)
        self.rows.append(dict(evidence=evidence,learned=results["learned"],
                              score=results["score"],hashes=review._digest(self.images)))
        cue = paired.paired if self.mode=="paired" else results["learned"]
        return replace(paired.strict,engage=cue)


@lru_cache(maxsize=1)
def weights():
    with np.load(PARAMS,allow_pickle=False) as fit:
        return fit["params"]


def session(actor,observer):
    steer,cues = live.coefficients("side")
    agent = acquired.Session(actor.weights(),steer,actor.estimate().values(),cues=cues,empty=None)
    agent.attach(weights(),0.)
    agent.noise = 0.
    agent.vision = observer
    return agent


def trial(p,law,i,j,actor,mode):
    agent = session(actor,Compare(mode))
    # Keep empty images for perception only. CL2039 had no initial angle fit.
    view = live.replay.Delivery(setup.sensor(i,j,"mjpg"),agent.vision)
    with patch.object(live.s,"c",delivery.Apparatus(law)):
        row,log,dense = live.s.run(p,agent,view,details=True)
    assert not agent.orientation.present
    live.replay.verify(row)
    dev.audit(p,law,row,dense)
    row.pop("decision_ms")
    trace = live.guard.Trace()
    journal = []
    for obs,proposal,receipt in log:
        trace.observe(obs,proposal,receipt)
        journal.append([obs.time,list(obs.q),obs.blade,[asdict(f) for f in obs.frames],
                        proposal.enabled,proposal.ended,proposal.reason,list(obs.ref)])
    result = dict(row,vision=agent.vision.rows,log=journal,mode=mode,
                  late=bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3]),
                  reading=live.records.bank.pack(trace.reading()),
                  reason=next((x.reason for _,x,_ in log if x.ended),
                              "timeout" if row["active"] else "waiting"))
    if j==0:
        name = "oblique" if i%M==0 else "drop"
        original = archive.load(optics.ROOT/f"original-{i}.json.gz")["trials"][name]["rows"]
        end = min(row["start"]+1,len(original))
        for cur,saved in zip(agent.vision.rows[:end],original[:end],strict=True):
            assert cur["hashes"]==saved["hashes"] and cur["evidence"]==saved["evidence"]
    return result


def room(i):
    start = process_time()
    response,kind,drops,law = setup.body(i)
    actors = {k:live.prior.player("curve") for k in ROLES}
    histories = {k:[] for k in ROLES}
    rows = []
    for j,p in enumerate(drops):
        reuse = {}
        for k,actor in actors.items():
            mode = "paired" if k=="paired" else "learned"
            identity = mode,actor.estimate().values().tobytes(),actor.weights().tobytes()
            if identity not in reuse:
                reuse[identity] = len(rows)
                rows.append(trial(p,law,i,j,actor,mode))
            index = reuse[identity]
            before = actor.save()
            if k!="frozen":
                actors[k] = live.prior.advance(actor,{"reading":rows[index]["reading"]})
            histories[k].append(dict(row=index,before=before,after=actors[k].save()))
        if j==0:
            assert histories["learned"][0]["row"]==histories["frozen"][0]["row"]
    return dict(i=i,histories=histories,rows=rows,response=response,kind=kind,
                cpu=process_time()-start,inputs=sha256(LOCK.read_bytes()).hexdigest())


def main():
    import cv2
    cv2.setNumThreads(1)
    current = inputs()
    if LOCK.exists():
        assert LOCK.read_text()==current
    else:
        with LOCK.open("x") as f:
            f.write(current)
    for i in range(N):
        path = ROOT/f"room-{i}.json.gz"
        if path.exists():
            data = archive.load(path)
            assert data["inputs"]==sha256(LOCK.read_bytes()).hexdigest() and data["i"]==i
        else:
            data = room(i)
            archive.save(path,data)
        print(i,len(data["rows"]),round(data["cpu"],2),flush=True)


if __name__=="__main__":
    main()
