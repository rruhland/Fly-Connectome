"""Replay idle timing and compare release predictions to later public marks."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_intercept_live import forecast, intercept_interval


def read_opportunity(data,phase,scheduled):
    """First feedback sample able to read the logged release image.

    Hold image delivery times fixed and recycle this drop's idle read
    durations. Wrist histories are a subset of the original camera stream,
    so we measure availability, not whether the policy would have fired.
    """
    rows = data["exchanges"]
    active = data["active"]
    captures = data["table_processing"]
    samples = data["samples"]
    times = data["onset"]["wrist"]
    if len(captures)!=len(samples) or len(samples)!=len(times):
        return None
    idle = [r["sampled"]-r["start"] for r in rows if r["sampled"]<active and not r["wrote"]]
    if not idle:
        return None
    index = max(i for i,s in enumerate(samples) if s["sampled"]<=active)
    completion = captures[index][1]
    start = rows[0]["start"]+phase
    history,wrist = [],[]
    i = j = 0
    while start<active+.1:
        duration = idle[i%len(idle)]
        now = start+duration
        if now>=completion:
            gap = 1000*(now-completion)
            early = times[index] is not None and times[index][1]>now
            return gap,early
        while j<index and captures[j][1]<=now:
            history.append(captures[j])
            wt = times[j]
            wrist.append(wt if wt and wt[1]<=now else None)
            j += 1
        interval = intercept_interval(now,history,wrist) if scheduled and duration<=.014 else None
        start += interval or 1/30
        i += 1
    return None


def turning_point(data):
    """First clearly resolved low mark near the held plane, in image time.

    The mark is a proxy, not observed contact. Only the offline score sees
    the later heights. Both times use the same uncorrected image clock.
    """
    t = data["active"]
    z = data["center"][2]
    rows = [(s["stamp"],s["point"][2]-z) for s in data["samples"]
            if s["point"] is not None and 0<=s["sampled"]-t<.25]
    for (a,x),(b,y),(c,w) in zip(rows,rows[1:],rows[2:]):
        if c-a<.15 and x-y>.015 and w-y>.01 and -.03<y<.055:
            return b
    return None


def early_motion(samples,marks,wrist):
    """Offline candidate only. Hand-carried motion can pass these same checks."""
    if len(samples)<5 or wrist[-1] is None or wrist[-2] is None:
        return False
    if (wrist[-1][0]<=wrist[-2][0] or abs(samples[-1]["stamp"]-wrist[-1][0])>.030
            or wrist[-1][1]>samples[-1]["sampled"]
            or not .14<samples[-1]["stamp"]-samples[-5]["stamp"]<.32):
        return False
    for camera in (1,2):
        points = [row[camera] for row in marks[-5:]]
        if any(p is None for p in points):
            return False
        xy = np.asarray(points)
        x,y,r = np.median(xy[:-1],axis=0)
        if (np.ptp(xy[:-1,1])>.24*r or abs(xy[-1,0]-x)>.36*r
                or not .74*r<xy[-1,2]<1.28*r or xy[-1,1]-y<.22*r):
            return False
    return True


def audit(folder):
    arrivals,errors,schedules,early = [],[],[],[]
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if not data.get("table_processing") or data["summary"]["demo"] or data["active"] is None:
            continue
        active = data["active"]
        prefix = [s for s in data["samples"] if s["sampled"]<=active]
        for i,s in enumerate(prefix):
            window = slice(max(0,i-4),i+1)
            if s["sampled"]<active and early_motion(
                    prefix[window],data["marks"][window],data["onset"]["wrist"][window]):
                early.append(round(1000*(active-s["sampled"])))
                break
        result = forecast(prefix,data["center"],active)
        if result is not None:
            _,period,when = result
            arrivals.append(1000*(when-active-1.25*period))
            mark = turning_point(data)
            if mark is not None:
                errors.append(1000*abs(when-mark))
        for phase in np.arange(12)/360:
            pair = [read_opportunity(data,phase,scheduled) for scheduled in (False,True)]
            if all(pair):
                schedules.append(pair)
    out = dict(forecasts=len(arrivals),observed_minima=len(errors),early_motion_ms=early)
    if arrivals:
        out.update(eta_median_ms=round(float(np.median(arrivals)),1),
                   under_100ms=sum(0<t<100 for t in arrivals),
                   already_due=sum(t<=0 for t in arrivals))
    if errors:
        out.update(median_abs_error_image_ms=round(float(np.median(errors)),1),
                   max_abs_error_image_ms=round(max(errors),1))
    if schedules:
        gaps,early = np.asarray(schedules).T
        out.update(order=["fixed","scheduled"],paired_clocks=len(schedules),
                   mean_wait_ms=gaps.mean(axis=1).round(1).tolist(),
                   p95_wait_ms=np.percentile(gaps,95,axis=1).round(1).tolist(),
                   wrist_unavailable=early.sum(axis=1).astype(int).tolist(),
                   earlier=int((gaps[1]<gaps[0]).sum()),later=int((gaps[1]>gaps[0]).sum()))
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    print(json.dumps(audit(parser.parse_args().folder),indent=2))
