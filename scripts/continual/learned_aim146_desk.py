"""Independent carried histories on the rolling public 51–58 clock schedule."""
from dataclasses import asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import learned_aim146_clock as rig, learned_aim146_panel as pilot
from . import keep_motion135_clock as reference
from .learned_aim146_lab import ROOT, delivery, PROFILES
from .learned_aim146_clock import reader, desk, clock, verify, physics

ROLES = ("carry","neutral","first","reverse","zero","requested","earlier","frozen")
PANELS = ("ordinary","higher","tilt")
PLAN = ROOT/"TRANSFER.md"


def ingredients(files):
    files.update({PLAN,Path(__file__),Path(rig.__file__),rig.CPP,
                  Path(reference.__file__),Path(verify.__file__),Path(verify.shadow.__file__),
                  pilot.REPORT, pilot.TAPE})
    screen = json.loads(pilot.REPORT.read_bytes())
    assert all(r["advance"] for r in screen["results"].values())
    assert screen["pins"] == delivery.pins(map(Path,screen["pins"]))
    files.update(map(Path,screen["pins"]))
    weights,fits,old = pilot.parameters(files)
    _,params = desk.inputs(files)
    pins = verify.panel.materials()[-1]
    files.update(map(Path,pins["files"]))
    files.update(map(Path,pins["ready"]["local"]))
    return weights,fits,old,params,pins["ready"]["upstream"]


def one(x,camera,j,cfg,target,name,mode,w,before,params):
    a = rig.Skill(w,name,mode)
    a.filter.restore(before)
    motor = a.session(params,target)
    home = rig.shifted(x,target)
    field = rig.Field(x,target,law=cfg["law"],tool=cfg["tool"])
    with desk.prior.simulated(a.profile), patch.object(physics,"Field",lambda *p,**k:field):
        result = clock.play(home,camera,j,motor,profile=a.profile,**cfg)
    record = result.pop("record")
    result.update(reads=0, preparation=field.summary(), receipt_hash=None,
                  before=before, after=before, optical=None)
    if record is None:
        assert not result["active"] and not result["eligible"]
        return result, None, None
    attempt = reader.parse(record)
    shadow = rig.Skill(w,name,mode)
    shadow.filter.restore(before)
    with desk.prior.simulated(a.profile):
        replica = rig.replay(record,attempt,shadow,params,target)
    assert motor.vision.first == replica.vision.first and motor.marks == replica.marks
    np.testing.assert_array_equal(motor.measured,replica.measured)
    assert a.filter.save() == shadow.filter.save() and motor.flow() == replica.flow()
    assert tuple(target) == verify.shadow.counts(record["home"],x[:5])[1:4]
    # Independent grade from the accepted absolute receipt sequence.
    with patch.object(physics,"Field",lambda p,**k:rig.Field(x,target,**k)):
        check = verify.recover(home,cfg,j,dict(result,record=record),attempt)
    if check["receipts"]:
        u = np.vstack((np.zeros(3),check["receipts"]))
        v = np.diff(u,axis=0)
        assert abs(u+target).max() <= 34 and abs(v).max() <= a.profile[0]
        assert abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))).max() <= a.profile[1]
    result.update(reads=len(attempt.steps),eligible=attempt.eligible,
                  receipt_hash=sha256(json.dumps(record,sort_keys=True,allow_nan=False).encode()).hexdigest(),
                  after=shadow.filter.save() if attempt.eligible else before,
                  optical=asdict(replica.flow()) if replica.flow() else None,
                  **{k:check[k] for k in ("duration","active_reads","commanded","rapid","lead")})
    return result, replica.flow() if attempt.eligible else None, replica.measured


def room(panel,i,weights,fits,old,params,name,roles,files,images=None):
    p, camera, configs = verify.panel.room(panel,i)
    if images is not None:
        camera = images(i,panel,p)
    learners = {r:pilot.memory(r,fits[name],old) for r in roles}
    baseline = None
    if images is None and name == "middle" and "neutral" in roles:
        file = reference.path(panel,i)
        files.add(file)
        baseline = delivery.read(file)["trials"]
    state = {r:[0.]*9+[0] for r in roles}
    rows = {r:[] for r in roles}
    calls = 0
    for j,x in enumerate(p):
        cache = {}
        for key,memory in learners.items():
            target = tuple(map(int,memory.propose()))
            mode = "frozen" if key=="frozen" else "carry"
            signature = (target,mode,tuple(state[key]))
            if signature not in cache:
                cache[signature] = one(x,camera(j),j,configs[j],target,name,mode,
                                       weights[name],state[key],params)
                calls += 1
            row,flow,measured = cache[signature]
            lesson = bool(measured is not None and memory.receive(flow,measured,target))
            rows[key].append(dict(row,i=i,j=j,lesson=lesson))
            state[key] = row["after"]
            if key=="neutral" and baseline:
                oldrow = baseline[j]["paths"][baseline[j]["roles"]["carry"]["index"]]
                for column in ("dense_hash","scores","power","hold","start","active"):
                    assert row.get(column)==oldrow.get(column), (panel,i,j,column)
            if j == 0 and mode=="carry":
                assert row["receipt_hash"] == rows["carry"][0]["receipt_hash"]
    return rows,calls


def run(name,panel,roles=ROLES,rooms=range(8),images=None,extra=()):
    if name not in PROFILES or panel not in PANELS:
        raise ValueError("unknown panel")
    tag = f"{name}-{panel}" + ("-pixels" if images else "")
    dst = ROOT/f"{tag}.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    files = set(extra)
    t = process_time()
    weights,fits,old,params,remote = ingredients(files)
    groups = {k:[] for k in roles}
    calls = 0
    for i in rooms:
        data,n = room(panel,i,weights,fits,old,params,name,roles,files,images)
        calls += n
        for k,rows in data.items():
            groups[k].extend(rows)
        counts = [pilot.counts(np.array([r["power"] for r in v]))[:3] for v in groups.values()]
        print(tag,i,round(process_time()-t,1),calls,counts,flush=True)
    data = dict(name=name,panel=panel,calls=calls,groups=groups,cpu=process_time()-t,
                pins=delivery.pins(files),commit=reader.PIN,remote=remote)
    with dst.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False,
                                         default=lambda v:v.item()).encode(),mtime=0))


if __name__ == "__main__":
    for arg in sys.argv[1:] or PROFILES:
        for key in PANELS:
            run(arg,key)
