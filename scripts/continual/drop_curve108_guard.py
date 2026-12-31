"""Portable offline review with an additional apparent-size check across drops."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import zipfile

if __package__:
    from . import drop_curve108 as core
else:
    import drop_curve108 as core


def change(record,row):
    center = record["rows"][0]["stamp"]+row["peak_s"]
    near = [r["marks"][1][2] for r in record["rows"]
            if abs(r["stamp"]-center)<.045 and r["marks"][1] is not None]
    return median(near)*.076/record["blade"][2]/row["held_radius_m"] if near else None


def review(records):
    values = list(records)
    result = core.review(values)
    summary = result["summary"]
    if "slow_minus_fast" not in summary:
        return result
    bands = {k:[] for k in core.BANDS}
    for record,r in zip(values,result["rows"],strict=True):
        if r["status"]=="review":
            ratio = r["peak_hold_radius_ratio"] = change(record,r)
            if ratio is not None:
                bands[r["band"]].append(ratio)
    a,b = bands["slow"],bands["fast"]
    allowed = False
    if len(a)>=3 and len(b)>=3:
        x,y = median(a),median(b)
        summary["radius_change"] = dict(slow=x,fast=y,relative=y/x)
        allowed = .958<=x<=1.040 and .916<=y<=1.002 and .923<=y/x<=1.012
    if not allowed:
        for k in ("ideal_8_read_mm_s","slow_minus_fast","sensitivity","extra_motion_sensitivity"):
            summary.pop(k,None)
        summary["status"] = "inconsistent apparent size or insufficient peak support"
    return result


def main():
    parser = argparse.ArgumentParser(description=core.NOTICE)
    parser.add_argument("copies",nargs="*",type=Path,help="One independent wait1 copy or 640 x 480 side movie per release")
    parser.add_argument("--demo",action="store_true",help="Review two bundled sets of simulated marks")
    args = parser.parse_args()
    if args.demo:
        if args.copies:
            parser.error("Use demo or local copies separately")
        source = Path(sys.argv[0])
        if not zipfile.is_zipfile(source):
            parser.error("Use the packaged .pyz for the demo")
        with zipfile.ZipFile(source) as app:
            records = json.loads(app.read("demo.json"))
        data = dict(notice=core.NOTICE,simulated={k:review(r)["summary"] for k,r in records.items()})
    else:
        if not 1<=len(args.copies)<=60:
            parser.error("Supply 1–60 independent passive drops")
        try:
            data = review(core.parse(p) for p in args.copies)
        except (OSError,ValueError,OverflowError,RecursionError) as e:
            parser.error(str(e))
    print(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
