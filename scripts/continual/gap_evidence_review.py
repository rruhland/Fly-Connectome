"""Read saved Ready v3 files locally. No hardware, writes or actuator decisions."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import ready_optical_check as public, shaft_clock_review as clock
from . import gap_evidence as evidence

NOTICE = ("Offline optical proxies from saved observations. These do not verify contact, "
          "calibrate a real material or establish readiness to move.")


def sample(record):
    frames,survey = public.parse(record)
    anchor = public.anchor(frames,survey)
    if anchor is None:
        return None
    views,encoder = clock.inputs(record)
    start,_,_,radius = anchor
    chosen = views[start:]
    levels = evidence.reader.lesson(evidence.reader.contacts(chosen))
    times = np.array([t for t,q in encoder if t>=0])*1000.
    pitch = np.array([q for t,q in encoder if t>=0])
    marks = [(f.t*1000.,f.read*1000.,(f.face[1]-f.ball[1])/radius if f.ball and f.face else None)
             for f in frames[start:] if f.read>=-.1]
    if len(times)<2 or len(marks)<4:
        return None
    gap = {k:evidence.reduce_marks(marks,times,pitch,k) for k in ("10","40","70")}
    return dict(full=levels,**gap)


def report(records):
    memory = {k:evidence.reader.Memory() for k in ("full","10","40","70")}
    out = []
    for i,record in enumerate(records,1):
        signals = sample(record)
        if signals is None:
            out.append(dict(order=i,evidence="Missing anchor or sparse records"))
            continue
        estimates = {}
        for k,stat in signals.items():
            memory[k].update(stat)
            estimates[k] = None if stat is None else memory[k].predict()["carry"]
        v = signals["full"]
        out.append(dict(order=i,evidence="No usable first arc" if v is None else
                        "Initial arc only" if v["n"]==0 else "Visible differences",
                        first_proxy=v["r"] if v else None,contrasts=v["n"] if v else 0,
                        running_proxy=estimates.pop("full"),relative_proxy_by_age_ms=estimates))
    return dict(notice=NOTICE,records=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="+",help="Ready v3 JSON in chronological order from one setup")
    args = p.parse_args()
    try:
        readings = report(json.loads(f.read_bytes()) for f in args.files)
    except (OSError,ValueError,KeyError,TypeError,IndexError,OverflowError):
        p.error("Expected readable non-demo Ready v3 files with complete, aligned numeric observations")
    print(json.dumps(readings,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
