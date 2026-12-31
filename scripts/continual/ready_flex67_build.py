"""Build and verify CL2067 using only archived public inputs. No simulator imports."""
import argparse
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import exp, sin
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import ready_flex67 as fit, ready_flex67_cli as cli
from .ready_flex67 import reader

ROOT = Path("artifacts/cl2067_ready_flex")
PROTOCOL = "a2c1284d7a77d6f1ee1025ccbf5d7ae1491c60cf538c3f02f4678f8bd1770fb0"
APP = ROOT/"ready-flex.pyz"
EXAMPLES = [Path("artifacts/cl1952_field_receipts/example")/f"{i:03}.json" for i in range(1,4)]
TAPES = [Path("artifacts/cl2049_desk_stress")/f"mjpg-same-{i}.json.gz" for i in range(8)]
PINS = Path("artifacts/cl2061_flex_read/files.sha256")
DESK = "artifacts/real_bouncing/desk65/"
UPSTREAM = [DESK+s+".csv" for s in ("optical", "readings", "attempts")]
UPSTREAM += ["scripts/bouncing/"+s+".py" for s in ("cameras","desk","ready_views","attempt","practice")]
UPSTREAM += ["scripts/continual/bounce_"+s+".py" for s in ("desk","edge_grip","scene","perspective")]


def digest(data):
    return sha256(data).hexdigest()


def serialize(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def sources():
    files = [ROOT/"PROTOCOL.md", ROOT/"SHORT.md", PINS, *TAPES, *EXAMPLES, Path(__file__),
             *(Path(x.__file__) for x in (fit, cli, reader))]
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p.read_bytes()) for p in files}
    assert pins[str(ROOT/"PROTOCOL.md")] == PROTOCOL
    assert pins[str(ROOT/"SHORT.md")] == "99a6ab34d94861e26cbf3b7c0f2d1f2acf2575ef11a97a82cb76fdf09ab33ecb"
    previous = {p: expected for expected,p in (line.split() for line in PINS.read_text().splitlines())}
    assert all(previous[str(p)] == pins[str(p)] for p in TAPES)
    raw = {p:subprocess.check_output(["git","show",reader.PIN+":"+p]) for p in UPSTREAM}
    return pins, raw


def envelope(row):
    """Wrap CL2049 measurements and issued steps in a synthetic CL1952 numeric record."""
    log = row["log"]
    home = log[0][2]
    d = dict(version=3, synthetic=True, active=None, home=home, limits=[[-4.,4.]]*5,
             drive=dict(joints=list(reader.JOINTS)), center=[0.]*3, samples=[], marks=[],
             exchanges=[], table_processing=[], survey=dict(profile="desk1", blade=log[0][3]),
             onset=dict(profile="pause2", wrist=[]), terminal_feedback=None,
             wrist_relay=dict(profile="react1", holds=[], resumed=[], uses=[], bridges=[]))
    prev = [0]*5
    for i, ((t,q,ref,blade,frames,enabled,*_), command) in enumerate(zip(log,row["command"],strict=True)):
        assert blade == d["survey"]["blade"]
        assert [round((a-b)/fit.TICK) for a,b in zip(ref,home)] == prev
        for f in frames:
            d["samples"].append(dict(sampled=t, stamp=f["stamp"], point=None))
            d["marks"].append([f["face"], f["ball"], f["wrist"]])
            d["table_processing"].append([f["stamp"], f["processed"], True])
            d["onset"]["wrist"].append(None if f["wrist"] is None else
                                        [f["wrist_stamp"], f["wrist_processed"]])
        if enabled and d["active"] is None:
            d["active"] = t
        change = [(a-b)*fit.TICK for a,b in zip(command,prev)]
        issued = [u+v for u,v in zip(ref,change)]
        if i+1 < len(log):
            assert issued == log[i+1][2]
        sample = dict(start=t-.010, sampled=t, sensed=t+.0002, chosen=t+.001, before_write=t+.002,
                      ack=t+.015, q=q+[0.], ref=ref+[0.], request=[x/reader.STRIDE for x in change],
                      issued=issued+[0.], wrote=any(change), late=False)
        if d["active"] is not None:
            sample.update(retained=not any(change), output_caps_raw=[0]*6)
        d["exchanges"].append(sample)
        prev = command
    d["summary"] = dict(demo=False, role="pan", cycles=len(log), captures=len(d["samples"]),
                        detected_release=d["active"] is not None, end="Time limit")
    return d


def load():
    rooms, models = [], []
    for p in TAPES:
        data = json.loads(gzip.decompress(p.read_bytes()))
        labels = data["condition"]
        kind = int(labels[4])
        models.append([data["model"],fit.NAMES[kind],int(labels[0])])
        records = []
        for h in data["histories"]["carry"]:
            row = data["rows"][h["row"]]
            for k, prototype in zip((128,133),fit.BENDS[kind]):
                assert max(abs(a-b) for a,b in zip(row["params"][k:k+3],prototype)) < 1e-15
            record = envelope(row)
            a = reader.parse(record)
            assert a.complete and a.eligible == row["active"]
            for step, (t,q,ref,blade,frames,*_) in zip(a.steps,row["log"],strict=True):
                o = step.observation
                assert (o.time,list(o.q),list(o.ref),list(o.blade)) == (t,q,ref,blade)
                assert [(f.stamp, f.processed, list(f.face) if f.face else None) for f in o.frames] == [
                    (f["stamp"], f["processed"], f["face"]) for f in frames]
            records.append(record)
        rooms.append(records)
    return rooms, models


def compare(m, memory, first, other):
    """No writes until after all scores from the current offer."""
    return dict(rigid=m.errors[fit.DEFAULT], frozen=m.frozen,
                lag=memory.error(m, rigid=True), first=first.error(m),
                carried=memory.error(m), exchanged=other.error(m))


def contrast(records):
    if not records:
        return dict(n=0)
    out = {}
    for role in ("rigid", "frozen", "lag", "first", "carried", "exchanged"):
        scores = [r["scores"][role] for r in records]
        delta = [x-r["scores"]["carried"] for x,r in zip(scores, records)]
        omitted = [mean(d for d,r in zip(delta, records) if r["i"] != i)
                   for i in {r["i"] for r in records}
                   if any(r["i"] != i for r in records)]
        out[role] = dict(mae=mean(scores), gained=sum(x>1e-9 for x in delta),
                         displaced=sum(x< -1e-9 for x in delta),
                         omit_min=min(omitted, default=None))
    return dict(n=len(records), **out)


def panel(rooms, models):
    memory = [fit.Memory() for _ in rooms]
    first = [fit.Memory() for _ in rooms]
    logs = []
    for j, offers in enumerate(zip(*rooms,strict=True)):
        observations = [fit.measure(reader.parse(record)) for record in offers]
        pending = []
        for i,m in enumerate(observations):
            scores = compare(m,memory[i],first[i],memory[(i+4)%8]) if m.frames else None
            pending.append(dict(i=i, j=j, prior=memory[i].count, **m.facts(), scores=scores))
        for i, (entry,m) in enumerate(zip(pending,observations)):
            if not first[i].count:
                first[i].add(m)
            memory[i].add(m)
            entry.update(after=memory[i].support())
            logs.append(entry)
    rows = [r for r in logs if not r["reasons"]]
    tests = {}
    for name, lo, hi in (("first",0,0),("next_five",1,5),("rest",6,7),("later",1,7)):
        eligible = [r for r in rows if lo <= r["prior"] <= hi]
        tests[name] = contrast(eligible) if eligible else None
    tests["by_setup"] = [contrast([r for r in rows if r["i"]==i and r["prior"]]) for i in range(8)]
    chosen = []
    for i, fit_state in enumerate(memory):
        status = fit_state.support()
        number, label, age = models[i]
        chosen.append(dict(model=number, label=label, age_ms=age, count=fit_state.count, support=status,
                           exact=cli.overlap(status, models, 0), within_5ms=cli.overlap(status, models, 5),
                           prototype_included=label in status["responses"],
                           age_error=abs(age-status["closest"][1]) if status["responses"] else None))
    totals = {k:sum(r[k] for r in logs) for k in ("quiet_pairs","apparent_motion","retained","compared","missing")}
    totals["moved"] = [sum(r["axes_moved"][j] for r in logs) for j in range(5)]
    totals.update(offers=len(logs), updates=len(rows), waits=sum("inactive" in r["reasons"] for r in logs))
    later = tests["later"]
    passed = (later is not None and all(later["carried"]["mae"] <= .90*later[k]["mae"] for k in ("lag","frozen","rigid"))
              and later["carried"]["mae"] < later["exchanged"]["mae"]
              and later["lag"]["omit_min"] > 0 and all(x["prototype_included"] for x in chosen))
    return dict(totals=totals, results=tests, final=chosen, passed=passed), logs


def direct(times, heights, t, modes):
    """Forward synthesis independent of the reader's recurrent state."""
    y = old = 0.
    for k, b in enumerate(times[1:]):
        s = t-times[k]
        if s <= 0:
            break
        speed = (heights[k+1]-heights[k])/(b-times[k])
        kernel = s-sum(g/w*exp(-d*s)*sin(w*s) for w,d,g in modes)
        y += (speed-old)*kernel
        old = speed
    return y


def r8(raw):
    tables = [list(csv.DictReader(raw[key].decode().splitlines())) for key in UPSTREAM[:3]]
    for key in range(51,59):
        images, reads, trial = [[r for r in records if int(r["id"])==key] for records in tables]
        t = [float(r["read_ms"])*.001 for r in reads]
        q = [[float(r[f"enc_{j}_deg"]) for j in ("shoulder","elbow","wrist")] for r in reads]
        # Use the archived five-joint derived lift in the synthetic sensor only.
        z = [float(r["lift_mm"]) for r in reads]
        m = [(float(r["read_ms"])*.001, float(r["frame_ms"])*.001, int(r["face"])) for r in images]
        yield t,q,z,m,trial[0]["end"]


def challenge(raw):
    """Only synthetic absolute face marks. Real Desk 65 did not publish them."""
    tapes = list(r8(raw))
    result = {}
    blend = tuple(tuple((x+y)*.5 for x,y in zip(a,b)) for a,b in zip(fit.BENDS[0],fit.BENDS[1]))
    for kind, modes in zip((*fit.NAMES,"intermediate"),(*fit.BENDS,(),blend),strict=True):
        data = {}
        for shift in ("clean","perturbed","misregistered","silent","stuck"):
            memory = fit.Memory()
            sequence = []
            rng = random.Random(206704)
            for n, (times, pitch, lift, marks, ending) in enumerate(tapes):
                check = fit.Check()
                missing_clock = sum(read>0 and read not in times for read,_,_ in marks)
                for t,q in zip(times,pitch):
                    observed = []
                    for read,stamp,present in marks:
                        if read != t:
                            continue
                        age, offset = .047, 0.
                        if shift == "perturbed":
                            age += rng.uniform(-.006,.006)
                            offset = rng.gauss(0.,.65)
                        if shift == "misregistered" and n >= 3:
                            offset += 12.
                        val = mean(direct(times,lift,stamp-age+dt,modes) for dt in fit.SHUTTER)+offset
                        if shift == "stuck":
                            val = 0.
                        observed.append((stamp, val if present and shift != "silent" else None))
                    check.observe(t,q,observed)
                m = check.finish(() if ending in reader.NORMAL else ("interrupted",))
                sequence.append(dict(n=n+51, unpaired=missing_clock, prior=memory.count,
                    reasons=list(m.reasons), frames=m.frames, missing=m.missing, error=memory.error(m),
                    lag=memory.error(m, rigid=True), frozen=m.frozen))
                memory.add(m)
                sequence[-1].update(after=memory.support())
            valid = [r for r in sequence if r["prior"] and not r["reasons"]]
            errors = {k:mean(r[k] for r in valid) for k in ("error","lag","frozen")} if valid else None
            data[shift] = dict(updates=memory.count, final=memory.support(), later=errors, steps=sequence)
        result[kind] = data
    return result


def shorter(rooms, models, *, noisy):
    """Remove or perturb observations on the same archived motions."""
    data = deepcopy(rooms)
    rng = random.Random(206705)
    for room in data:
        for record in room:
            t = record["active"]
            if t is None:
                continue
            radius = record["survey"]["blade"][2]
            for step, marks in zip(record["samples"],record["marks"],strict=True):
                if step["sampled"]-t > .6 + 1e-8:
                    marks[0] = None
                elif noisy and step["sampled"] >= t and marks[0] is not None:
                    if rng.random() < .20:
                        marks[0] = None
                    else:
                        marks[0][1] += rng.gauss(0.,.65)*radius/76.
    result, logs = panel(data, models)
    del result["passed"]
    return result


def witness(raw):
    residuals = []
    for times, pitch, lift, marks, ending in r8(raw):
        for read,stamp,present in marks:
            if not present or stamp < .093 or read not in times:
                continue
            rigid, flex = [mean(direct(times, lift, stamp-.047+dt, modes)
                                for dt in fit.SHUTTER) for modes in ((), fit.BENDS[3])]
            bias = rigid-flex
            assert abs((bias+flex)-rigid) < 1.e-10
            residuals.append(abs(bias))
    return dict(n=len(residuals), mean=mean(residuals), maximum=max(residuals))


def archive(demo, models):
    files = {"__main__.py": b"from review.ready_flex67_cli import main\nraise SystemExit(main())\n",
             "review/__init__.py":b"", "demo.json":serialize(demo), "models.json":serialize(models)}
    for module in (fit,reader,cli):
        p = Path(module.__file__)
        files["review/"+p.name] = p.read_bytes()
    assert set(files) == cli.FILES
    files["manifest.json"] = serialize({k:digest(v) for k,v in files.items()})
    buffer = BytesIO()
    with ZipFile(buffer,"w") as z:
        for name, data in sorted(files.items()):
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def isolated(payload):
    with TemporaryDirectory() as path:
        root = Path(path)
        def run(*extra):
            command = [sys.executable,"-I","-S","-B",APP.name,*extra,"--json"]
            return json.loads(subprocess.check_output(command,cwd=root))
        (root/APP.name).write_bytes(payload)
        demo = run("demo")
        assert list(root.iterdir()) == [root/APP.name]
        for p in EXAMPLES:
            (root/p.name).write_bytes(p.read_bytes())
        names = [p.name for p in EXAMPLES]
        local = run("review",*names)
        assert local["offers"][:2] == run("review",*names[:2])["offers"]
        assert {p.name for p in root.iterdir()} == {APP.name,*names}
    return demo,local


def write(p, payload, record):
    if record and not p.exists():
        with p.open("xb") as f:
            f.write(payload)
    if p.read_bytes() != payload:
        raise ValueError(f"Byte mismatch at {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Only write missing generated outputs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    start = process_time()
    pins, upstream = sources()
    rooms, models = load()
    core, logs = panel(rooms, models)
    stress = challenge(upstream)
    short = dict(nominal=shorter(rooms, models, noisy=False),
                 noisy=shorter(rooms, models, noisy=True), witness=witness(upstream))
    payload = archive(rooms[0], models)
    demo, local = isolated(payload)
    assert demo["support"] == core["final"][0]["support"]
    for row, historical in zip(demo["offers"], [r for r in logs if r["i"]==0],strict=True):
        assert row["after"] == historical["after"]
        if historical["scores"]:
            assert row["carried"] == historical["scores"]["carried"]
    assert local["offers"][2]["eligible"] is False
    for path, data in ((APP,payload), (ROOT/"records.json",serialize(logs)+b"\n"),
                       (ROOT/"stress.json",serialize(stress)+b"\n")):
        write(path,data,args.record)
        pins[str(path)] = digest(data)
    checks = {k:{s:{f:v for f,v in x.items() if f != "steps"} for s,x in d.items()}
              for k,d in stress.items()}
    result = dict(pins=pins, real_bouncing=reader.PIN,
                  upstream={p:digest(b) for p,b in upstream.items()},
                  history=core, short=short, stress=checks, demo=demo, synthetic=local)
    content = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    write(ROOT/"summary.json",content,args.record)
    print("Core",core["totals"],"passed",core["passed"])
    print("Demo",demo["updates"],"example",local["updates"],"archive bytes",len(payload))
    print("Parent process CPU seconds",round(process_time()-start,3))


if __name__ == "__main__":
    main()
