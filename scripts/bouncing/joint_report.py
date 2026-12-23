"""Compare the final controller request, rounded bus goal and physical encoder trace."""
import argparse
import csv
from datetime import datetime
import json
from math import degrees
from pathlib import Path


def trace(data,stride):
    """Use measured degrees for motion and a separate reference origin for goals."""
    start = data["active"]
    rows = [r for r in data["exchanges"] if r["sampled"]>=start]
    if not rows:
        return []
    terminal = data.get("terminal_feedback")
    if terminal and terminal["sampled"]>rows[-1]["sampled"]:
        rows.append(terminal)
    ref,q = rows[0]["ref"],rows[0]["q"]
    def ms(t):
        return round(1000*(t-start),3)
    def deg(v):
        return round(degrees(v),5)
    result = []
    for row in rows:
        writing = row.get("wrote",False)
        proposed = writing or row.get("retained",False)
        def duration(left,right):
            return round(1000*(row[right]-row[left]),4) if left in row and right in row else None
        for j,name in enumerate(data["drive"]["joints"]):
            if j>=len(row["q"]):
                continue
            r = row["ref"][j]
            angle = row["q"][j]
            step = row["request"][j]*stride[j] if proposed and j<5 else 0.
            issued = row["issued"][j] if writing else r
            result.append(dict(sample_ms=ms(row["sampled"]),joint=name,
                operation="write" if writing else ("retain" if proposed else "feedback"),
                read_duration_ms=duration("start","sampled"),
                observe_ms=duration("sampled","sensed"),choose_ms=duration("sensed","chosen"),
                convert_ms=duration("chosen","before_write"),bus_ms=duration("before_write","ack"),
                request_ms=ms(row["before_write"]) if proposed else None,
                write_ms=ms(row["before_write"]) if writing else None,
                ack_ms=ms(row["ack"]) if proposed else None,previous_goal_deg=deg(r),
                request_step_deg=deg(step) if proposed else None,
                request_deg=deg(r+step) if proposed else None,
                goal_deg=deg(issued),encoder_deg=deg(angle),
                requested_change_deg=deg(r+step-ref[j]) if proposed else None,
                goal_change_deg=deg(issued-ref[j]),motion_deg=deg(angle-q[j]),
                error_before_write_deg=deg(r-angle)))
    return result


def report(paths,output,*,speed=None):
    from .practice import CL694,replay_record
    model = CL694()
    runs = []
    for path in paths:
        data = json.loads(path.read_bytes())
        if (data.get("active") is None or data["summary"].get("demo")
                or speed is not None and data.get("speed_deg_s")!=speed):
            continue
        steps = []
        def collect(trial):
            if not steps:
                steps.append(trial.stride.copy())
        replay_record(model,data,audit=collect)
        if not steps:
            continue
        rows = trace(data,steps[0])
        if not rows:
            continue
        s = data["summary"]
        profile = data.get("wrist_relay",{}).get("profile","desk")
        reactive = "Reactive 3" if data.get("clearance") else "Reactive 2" if data.get("damping") else "Reactive"
        if data.get("clearance")=="rise2":
            reactive = "Reactive 4"
        if data.get("strong_wrist")=="measured2":
            reactive = "Reactive 5"
        if data.get("damping")=="glide1":
            reactive = "Reactive 6"
        if "lateral7" in data:
            reactive = "Reactive 7"
        if "stroke8" in data:
            reactive = "Reactive 8"
        alternative = {}
        if reactive=="Reactive 5" and data.get("damping")=="feedback1":
            from .glide_audit import proposal
            alternate,_ = proposal(model,data,"combined")
            if len(alternate):
                goals = alternate.cumsum(axis=0).round(5)
                alternative = {joint:goals[:,i].tolist() for i,joint in enumerate(data["drive"]["joints"][:5])}
        names = {"react1":reactive,"bridge2":"Predictive 3",
                 "bridge1":"Predictive 2" if data.get("strong_wrist")=="drive3" else "Predictive 1"}
        runs.append(dict(file=path.name,time=datetime.fromtimestamp(int(path.stem)/1e9).strftime("%H:%M:%S"),
            mode=names.get(profile,"Drive"),speed=data["speed_deg_s"],
            outcome=s["end"],arrival=s.get("interception",{}).get("arrival_ms"),
            alternative=alternative,
            rows=rows))
    if not runs:
        raise ValueError("No live drops with acknowledged exchanges")
    template = Path(__file__).with_name("joint_report.html").read_text(encoding="utf8")
    html = template.replace("/*DROPS*/[]",json.dumps(runs,allow_nan=False).replace("<",r"\u003c"))
    output.mkdir(parents=True,exist_ok=True)
    with (output/"joints.csv").open("w",newline="",encoding="utf8") as target:
        writer = csv.DictWriter(target,fieldnames=["file",*runs[0]["rows"][0]])
        writer.writeheader()
        for run in runs:
            for row in run["rows"]:
                writer.writerow(dict(file=run["file"],**row))
    (output/"index.html").write_text(html,encoding="utf8")
    print(len(runs),"verified drops at",output.resolve())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs="*",help="Specific logs, default runs/ready/drops/*.json")
    parser.add_argument("--speed",type=int,help="Select the logged servo speed in degrees per second")
    parser.add_argument("--out",type=Path,default=Path("runs/ready/joint_report"))
    args = parser.parse_args()
    report(args.paths or sorted(Path("runs/ready/drops").glob("*.json")),args.out,speed=args.speed)
