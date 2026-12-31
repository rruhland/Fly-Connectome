"""CL1943. Causal first-read timing screen on archived public observations."""
from dataclasses import asdict
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median
from subprocess import check_output

from . import descent_origin as eye, wrist_descent, release_identity

ROOT = Path("artifacts/cl1943_descent_origin")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "34baf9ed46ef616aed9fd5eae7d27fc9d852d04e7e3ed2337a640ba50f9a1e10"
GRAVITY = Path("artifacts/cl666_motion_frame/results.json")
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"
PANELS = dict(weak="cl1909_motion_return/rehearsal", regular="cl1916_recognize_motion/rehearsal/constant",
              flex="cl1925_switch_evidence/rehearsal/constant", delay="cl1904_shaft_clock/control")
TIMING = ROOT/"timing.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def desk():
    data = check_output(["git","show",DESK])
    rows = list(csv.DictReader(data.decode().splitlines()))
    report = []
    for j in range(51,59):
        records = [r for r in rows if int(r["id"]) == j and float(r["read_ms"]) <= 0]
        gaps = [float(r["gap_r"]) for r in records if r["gap_r"]]
        report.append(dict(id=j, count=len(records), gaps=gaps, wrist_present=sum(int(r["wrist"]) for r in records),
                           span_ms=float(records[-1]["frame_ms"])-float(records[0]["frame_ms"]),
                           reads=[float(r["read_ms"]) for r in records]))
    return dict(source=DESK, sha256=sha256(data).hexdigest(), rows=report)


def estimate(film, gravity):
    first = next((t for t in film["trace"] if t["choice"]), None)
    if first is None:
        return None
    at = first["obs"]["now"]
    base = first["effect"]["request"]["time"]-.5
    h = first["choice"]["originalH"]
    assert first["effect"]["n"] == 0
    assert abs(h/30+at-(base-1.1*first["effect"]["request"]["incoming"]/gravity)) < 1.e-8
    frames = [wrist_descent.available(d) for d in film["detections"] if d["gate"]["read"] <= at]
    origin = eye.observe(frames,at,gravity)
    lost = eye.observe(frames,at,gravity,drop_side=True)
    lost_pred = eye.arrival(lost,at,base)
    estimates = eye.arrival(origin,at,base)
    estimates.update(lost_both=lost_pred["both"], lost_side=lost_pred["side"],
                     slow=eye.arrival(origin,at,base,.016)["both"], fast=eye.arrival(origin,at,base,-.016)["both"])
    return dict(now=at, origin=asdict(origin), lost_side_n=lost.side_n, estimates=estimates,
                phases=eye.phases(h,estimates))


def score(panel,i,film,gravity):
    size = 5 if panel == "delay" else 6
    result = estimate(film,gravity)
    row = dict(seed=film["seed"],panel=panel,i=i,group=f"{panel}-{i//size}",slot=i%size,forecast=result)
    if result is not None:
        contact = film["contacts"][0]["time"]
        row.update(impact=contact,lead_ms=(contact-result["now"])*1000,
                   errors={k:1000*(v-contact) for k,v in result["estimates"].items()})
    return row


def summarize(rows):
    seen = [r for r in rows if r["forecast"] is not None]
    groups = sorted({r["group"] for r in seen})
    stats = {}
    for k in seen[0]["errors"]:
        errors = [r["errors"][k] for r in seen]
        diff = [abs(r["errors"]["base"])-abs(r["errors"][k]) for r in seen]
        stats[k] = dict(mae=mean(map(abs,errors)), bias=mean(errors), worst=max(map(abs,errors)),
                        better=sum(x>1.e-6 for x in diff), worse=sum(x < -1.e-6 for x in diff),
                        omit_vs_both=min(mean(abs(r["errors"][k])-abs(r["errors"]["both"])
                                              for r in seen if r["group"]!=g) for g in groups))
    return dict(offers=len(rows), active=len(seen), late=sum(r["lead_ms"]<=0 for r in seen),
                lead_ms=median(r["lead_ms"] for r in seen),
                paired=sum(min(r["forecast"]["origin"][k] for k in ("side_n","wrist_n"))>0 for r in seen),
                lost_side_available=sum(r["forecast"]["lost_side_n"]>0 for r in seen),
                stats=stats)


def run():
    assert digest(PLAN) == LOCK
    files = [PLAN, GRAVITY, Path(__file__), *(Path(m.__file__) for m in (eye,wrist_descent,release_identity))]
    gravity = -json.loads(GRAVITY.read_text())["symmetric"][0][3]
    rows,holds = [],[]
    for name,folder in PANELS.items():
        for i in (*range(20 if name=="delay" else 24),24,25):
            path = ROOT.parent/folder/f"{'active' if i<24 else 'select'}-{i}.json.gz"
            files.append(path)
            film, = json.loads(gzip.decompress(path.read_bytes()))
            record = score(name,i,film,gravity)
            if i<24:
                rows.append(record)
            else:
                assert record["forecast"] is None and not any(t["started"] for t in film["trace"])
                holds.append(film["seed"])
    by_panel = {name:[r for r in rows if r["panel"]==name] for name in PANELS}
    main = [r for r in rows if r["panel"]!="delay"]
    by_panel.update(main=main,first=[r for r in main if r["slot"]==0],
                    shifted=[r for r in by_panel["delay"] if r["slot"] in (2,3)])
    return dict(rows=rows,holds=holds,report={k:summarize(v) for k,v in by_panel.items()},desk=desk(),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=="__main__":
    results = run()
    TIMING.write_text(json.dumps(results,sort_keys=True,indent=2,allow_nan=False)+"\n")
    for k,v in results["report"].items():
        print(k,v["active"],v["late"],v["paired"],{m:round(s["mae"],2) for m,s in v["stats"].items()})
