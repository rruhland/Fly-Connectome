"""CL2036. Offline paired experiments with unchanged CL2032 public feedback."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import pitch_field_run as field, lateral_memory32_trial as base
from .lateral_memory32_trial import c,live,archive,motor

ROOT = Path("artifacts/cl2036_lateral_confirm")
LOCK = ROOT/"inputs.sha256"
ANGLES = ("absent","image","biased")
MODES = ("stock","drift","once","wrong","frozen")
SEED = 203640
SHIFT = SEED-field.STUDY
N = 16
BODIES = field.BODIES
assert SHIFT%4==0 and field.OFFERS==8


def pins():
    files = {Path(__file__),ROOT/"PROTOCOL.md"}
    for root in (field.ROOT,base.ROOT):
        for name in (("files.sha256",) if root==field.ROOT else ("files.sha256","inputs.sha256")):
            source = root/name
            files.add(source)
            for line in source.read_text().splitlines():
                digest,path = line.split("  ",1)
                f = Path(path)
                if f.suffix not in (".py",".cpp",".inc",".npz") and "cl2019_receipt_court/motions" not in path:
                    continue
                if sha256(f.read_bytes()).hexdigest()!=digest:
                    raise ValueError(path)
                files.add(f)
    files.update(field.delivery.sources())
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def empty(p,i,j):
    """One unoccupied exposure at the current installation for every offered drop."""
    lens = field.lenses(i+SHIFT,j)._streams[0]
    sensor = field.cameras._Stream(lens.cfg,False,lens.rig,"mjpg",6*((SEED+i)*100+j))
    initial = field.cameras.geometry(c.Court(p).start[0])
    return live.render.hand._Exposure(sensor.full,sensor.cfg,None,initial).ready


def bias(i,angle):
    if angle not in ANGLES:
        raise ValueError(angle)
    return 0. if angle!="biased" else np.deg2rad(1.5)*(1.-2.*((i+i//4)%2))


def held(p,law,row):
    """Face travel along 15 held reads, reconstructed from the same verified tape."""
    arm = c.Court(p) if law is None else field.delivery.sim.Court(p,law)
    u = np.asarray(row["command"],float)[None]
    tape = np.concatenate([u,np.repeat(u[:,-1:],15,axis=1)],axis=1)
    states = np.concatenate([arm.start,arm.advance(tape)[0]])
    end = row["end"]
    positions = states[end:end+16,c.FACE]
    return float(1000.*np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())


def episode(p,law,i,j,weights,state,offset,ready,error):
    session = base.Biased(weights,base.STEERING(),state,offset,empty=ready)
    session.bias = error
    session.vision = live.replay.Optics("paired")
    view = live.Camera(field.lenses(i+SHIFT,j),session)
    backend = nullcontext() if law is None else patch.object(live.s,"c",field.delivery.Apparatus(law))
    with backend:
        row,log,dense = live.s.run(p,session,view,details=True)
    row.pop("decision_ms")
    live.replay.verify(row)
    trace = motor.Trace()
    for args in log:
        trace.observe(*args)
    book = trace.reading()
    marks = trace.horizontal()
    signal = motor.evidence(marks,book)
    row.update(reading=live.records.bank.pack(book),sample=marks,signal=signal,
               angle=float(session.orientation.tilt) if session.orientation.present else None,
               late=bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3]),
               reason=next((q.reason for _,q,_ in log if q.ended),"timeout" if row["active"] else "waiting"))
    field.audit(p,law,row,dense)
    row["held_mm"] = held(p,law,row) if row["active"] else None
    if signal and len(row["hits"])>=2:
        x = dense.reshape(-1,26)
        at = np.flatnonzero(x[:,c.CLOSING]>0)[1]
        row["audit_signal"] = [signal["when"]-x[at,c.TIME],*x[[at-1,at],c.VELOCITY][:,1]]
    else:
        row["audit_signal"] = None
    return row


def rotated(records):
    valid = [i for i,r in enumerate(records) if r["signal"] is not None]
    return dict(zip(valid,valid[1:]+valid[:1])) if len(valid)>1 else {}


def update(role,records,agents,memories):
    perm = rotated(records)
    for i,row in enumerate(records):
        if role!="frozen":
            agents[i] = live.prior.advance(agents[i],dict(reading=row["reading"]))
        m = memories[i]
        origin = None
        if role=="wrong":
            origin = perm.get(i)
        elif role=="drift" or (role=="once" and m.count==0):
            if row["signal"] is not None:
                origin = i
        if origin is not None:
            m.update(records[origin]["signal"])
        row.update(source=origin,after=agents[i].save(),updated=m.value,updates=m.count)


def run(body,angle):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    if body not in BODIES or angle not in ANGLES or pins()!=LOCK.read_text():
        raise ValueError("Changed study")
    law = field.delivery.read(field.delivery.fit.FIT)["kernels"].get(body)
    assert (law is None)==(body=="desk")
    settings = [field.room(i+SHIFT,body) for i in range(N)]
    actors = {k:[live.prior.player("curve") for _ in settings] for k in MODES}
    def memory():
        return motor.Memory(motor.CANDIDATES["drift"])
    memories = {k:[memory() for _ in settings] for k in MODES}
    histories = {k:[] for k in MODES}
    calls = 0
    for j in range(field.OFFERS):
        rows = {k:[] for k in MODES}
        for i,offers in enumerate(settings):
            p = offers[j]
            ready = None if angle=="absent" else empty(p,i,j)
            cache = {}
            for k in MODES:
                a,m = actors[k][i],memories[k][i]
                w,state = a.weights(),a.estimate().values()
                offset = m.adjustment(state)
                token = (w.tobytes(),state.tobytes(),tuple(offset))
                if token not in cache:
                    cache[token] = episode(p,law,i,j,w,state,offset,ready,bias(i,angle))
                    calls += 1
                rows[k].append(dict(cache[token],i=i,j=j,before=a.save(),memory=m.value,
                                    count=m.count,offset=offset.tolist(),state=state.tolist()))
            assert len({(r["registered"],r["start"]) for r in cache.values()})==1
            if j==0:
                assert len(cache)==1
        for k in MODES:
            update(k,rows[k],actors[k],memories[k])
            histories[k].extend(rows[k])
        print(body,angle,j+1,calls,round(process_time()-start,1),flush=True)
    return dict(body=body,angle=angle,seed=SEED,histories=histories,calls=calls,
                lock=sha256(LOCK.read_bytes()).hexdigest(),cpu=process_time()-start)


def main():
    for key in sys.argv[1:]:
        if key=="lock":
            with LOCK.open("x") as f:
                f.write(pins())
            continue
        for body in BODIES:
            path = ROOT/f"{key}-{body}.json.gz"
            if not path.exists():
                archive.save(path,run(body,key))


if __name__=="__main__":
    main()
