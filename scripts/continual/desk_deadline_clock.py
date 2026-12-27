"""CL1883. Regrade historical optical lows using side-camera exposure receipts."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1883_desk_deadline")
HOST = ROOT/"results.json.gz"
BANK = ROOT.parent/"cl1880_rim_authority/states.json.gz"
FRESH = ROOT.parent/"cl1882_depth_rescue/online"
PLAN = ROOT/"CLOCK.md"
TICK = 1000/30


def quad(a):
    return [len(a), *np.percentile(a, [25, 50, 75])] if len(a) else [0, None, None, None]


def index(receipts):
    out = {}
    for stamp, shift, low, high in receipts:
        if not np.isfinite([stamp, shift, low, high]).all() or not low <= high <= stamp:
            raise ValueError("Invalid sample timing")
        if stamp in out:
            raise ValueError("Duplicate frame stamp")
        out[stamp] = (low, high)
    return out


def lows(measured, transform):
    """The next frame's control read remains the first confirmation time."""
    out = []
    for stamp, read in measured["lows"]:
        lo, hi = transform(stamp)
        out.append(dict(host=stamp, read=read, first=lo, last=hi, mid=(lo+hi)*.5))
    return out


def simulation(row, film, receipts):
    if row["seed"] != film["seed"]:
        raise ValueError("Wrong offer")
    samples = index(receipts)
    gates = [d["gate"] for d in film["detections"]]
    start = next((g["read"] for g in gates if g["verified"]), None)
    if (start is not None) != row["activated"]:
        raise ValueError("Wrong origin")
    if not all(g["stamp"] in samples and g["stamp"] <= g["read"] for g in gates):
        raise ValueError("Unmatched side stamp")
    relative = {} if start is None else {
        1000*(g["stamp"]-start): [1000*(t-start) for t in samples[g["stamp"]]]
        for g in gates if g["read"] >= start}
    return dict(seed=row["seed"], local_ms=film["local_ms"], delay_ms=film["delay_ms"],
                actual=row["actual"], entered=row["entered"], origin=start,
                **{k: lows(row[k], relative.__getitem__) for k in ("kept", "raw")})


def desktop(rows, age):
    return [dict(seed=r["seed"], **{k: lows(r[k], lambda t: (t-age, t-age))
                                    for k in ("kept", "raw")}) for r in rows]


def summary(rows, mode, clock="mid"):
    pairs = [r for r in rows if len(r[mode]) >= 2]
    points = [r[mode] for r in pairs]
    period = [b[clock]-a[clock] for a, b, *_ in points]
    out = dict(offers=len(rows), pairs=len(pairs), period=quad(period),
               long=sum(p >= 8*TICK for p in period),
               lead=quad([b[clock]-a["read"] for a,b,*_ in points]),
               second=quad([b[clock] for _,b,*_ in points]),
               confirmation=quad([a["read"] for a,*_ in points]),
               age=quad([b["host"]-b[clock] for _,b,*_ in points]))
    if "actual" in rows[0]:
        has = [r for r in rows if len(r["actual"]) >= 2]
        matched = [r for r in pairs if len(r["actual"]) >= 2]
        good = [r for r in matched if max(abs(r[mode][j][clock]-r["actual"][j])
                                         for j in range(2)) <= 50]
        def leads(which):
            return quad([r["actual"][1]-r[mode][0]["read"] for r in which])
        out.update(available=len(has), missing=sum(len(r[mode]) < 2 for r in has),
                   no_contact=len(pairs)-len(matched), wrong=len(pairs)-len(good),
                   outside=len(matched)-len(good), lead_actual=leads(matched),
                   lead_verified=leads(good), local_ms=quad([r["local_ms"] for r in pairs]),
                   delay_ms=quad([r["delay_ms"] for r in pairs]),
                   agreement=[[sum((t >= 8*TICK) == long and r["entered"] == entry
                                   for t, r in zip(period, pairs, strict=True))
                               for entry in (False, True)] for long in (False, True)])
    return out


def audit():
    pins = {}
    def read(path, expected=None):
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if expected and digest != expected:
            raise ValueError(path)
        pins[str(path.resolve().relative_to(Path.cwd()))] = digest
        return gzip.decompress(raw) if path.suffix == ".gz" else raw
    read(PLAN, "ce0e3e467569fc30755e1996a873f1ca6a550cfe433cd1d2363952030762f672")
    read(Path(__file__))
    for k in ("desk_cameras", "setup_lesson_play", "desk_landmarks", "separation"):
        read(Path(__file__).with_name(k+".py"))
    old = json.loads(read(HOST, "2ad994eabdc06a01c80b6df5ace8f5d6219a92a9e20bed761c3c795448416854"))
    bank = json.loads(read(BANK, old["pins"][str(BANK)]))["records"]
    paths = dict(earlier=[Path(r["file"]) for r in bank],
                 fresh=[FRESH/f"active-{i}.json.gz" for i in range(24)])
    groups = {f"desk{age}": desktop(old["groups"]["desk"], age) for age in (10,40,70)}
    for name, files in paths.items():
        records = []
        for r, path in zip(old["groups"][name], files, strict=True):
            cost = json.loads(read(path.with_name("cost-"+path.name.removesuffix(".gz"))))
            digest = cost["pins"][str(path)]
            if digest != old["pins"][str(path)]:
                raise ValueError("Clock and optical record refer to different trajectories")
            film, = json.loads(read(path, digest))
            receipts, = cost["receipts"]
            records.append(simulation(r, film, receipts))
        groups[name] = records
    stats = {g: {mode: {clock: summary(rows, mode, clock)
                         for clock in ("mid","first","last","host")} for mode in ("kept","raw")}
             for g, rows in groups.items()}
    for g in ("earlier","fresh"):
        for mode in ("kept","raw"):
            for k in ("period","lead","second","wrong","missing","agreement"):
                np.testing.assert_allclose(stats[g][mode]["host"][k], old["stats"][g][mode][k])
    return dict(pins=pins, groups=groups, stats=stats)


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    navy, orange, teal, grey = "#16334B", "#B75724", "#00786B", "#536675"
    fig, ax = plt.subplots(figsize=(10, 4.45))
    fig.subplots_adjust(left=.21, right=.96, bottom=.28, top=.73)
    fig.text(.035,.90,"How much time remains after the first visible low is confirmed?",
             fontsize=15, weight="bold", color=navy)
    fig.text(.035,.822,"Milliseconds from the confirmation read to the next low in retained side-camera marks",
             fontsize=10.5, color=grey)
    labels = []
    for i, (g, label) in enumerate((("desk40","Desk"),("earlier","Earlier simulations"),
                                    ("fresh","New simulations"))):
        q = data["stats"][g]["kept"]
        n, lo, med, hi = q["mid"]["lead"]
        color = orange if not i else teal
        labels.append(f"{label}  ({n})")
        ax.plot([lo,hi],[i,i],color=color,lw=9,solid_capstyle="round",zorder=2)
        ax.scatter([med],[i],s=80,color=color,edgecolors="white",lw=1.6,zorder=4)
        ax.text(med,i-.27,f"{med:.0f} ms",fontsize=10,weight="bold",ha="center",color=color)
        host = q["host"]["lead"][2]
        ax.plot([med, host],[i,i],lw=1.2,ls="--",color=grey,zorder=1)
        ax.scatter([host],[i],s=80,marker="|",color=grey,lw=2.4,zorder=5)
    ax.set_yticks([0,1,2],labels,fontsize=10,color=navy)
    ax.set_ylim(2.5,-.72)
    ax.set_xlim(0,301)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#E4EBED")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.tick_params(axis="x",colors=grey)
    fig.text(.035,.105,"Dots mark median lead using exposure midpoints. Bars span the middle half. Grey ticks use host stamps.",
             fontsize=9.5,color=grey)
    fig.text(.035,.05,"Desk assumes a 40 ms frame age. Simulations use logged exposure samples. Counts show visible pairs.",
             fontsize=9.5,color=grey)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    data = audit()
    for name, d in data["stats"].items():
        print(name, d["kept"]["mid"], flush=True)
    raw = json.dumps(data, allow_nan=False, default=lambda x:x.tolist()).encode()
    for name, blob in (("exposure.json.gz",gzip.compress(raw,mtime=0)),("budget.png",plot(data))):
        p = ROOT/name
        if record:
            with p.open("xb") as f:
                f.write(blob)
        elif p.read_bytes() != blob:
            raise ValueError(p)
    print("CPU", round(process_time(), 3))
