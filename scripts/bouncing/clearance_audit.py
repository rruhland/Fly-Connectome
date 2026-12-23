"""Read registered table marks from react1 drops. No contact or depth labels.

Times refer to frame stamps relative to release detection on the host.
Height is the vertical pixel separation between the ball and the moving
blade center scaled by the held 40 mm ball, minus the nominal 26 mm
center offset at the face. Tilt and perspective remain unobserved.
Missing marks do not distinguish occlusion from detector loss. The median
radius over the last three visible frames is a depth hint only. Blur or a
tracker retaining its previous size can also change the ratio. Sensitivity
ranges are not confidence intervals. Neither contact nor rolling is inferred.
"""
import argparse
import json
from pathlib import Path
from statistics import median


def measure(data):
    active = data["active"]
    rows = [(s["stamp"]-active,b,m) for s,(b,m,_) in
            zip(data["samples"],data["marks"],strict=True)]
    held = [m[2] for t,b,m in rows if -.36<=t<-.05 and m is not None]
    if not held:
        return None
    radius = median(held)
    scale = 20./radius
    frames = [(t,b,m) for t,b,m in rows if t>=-.05]
    def ms(t):
        return round(1000*t)
    def gap(i):
        _,face,ball = frames[i]
        return None if face is None or ball is None else face[1]-ball[1]
    def pair(i):
        if i<1 or gap(i) is None or gap(i-1) is None:
            return False
        return .015<=frames[i][0]-frames[i-1][0]<=.075
    # Count only simultaneous apparent ascent of the ball and separation
    # from the moving blade. A blade descending alone is insufficient.
    def rising(i):
        return (pair(i) and gap(i)-gap(i-1)>.22*radius and
                frames[i-1][2][1]-frames[i][2][1]>.22*radius)
    rises = [i for i in range(1,len(frames)) if rising(i)]
    first = None
    for i in rises:
        lo = i-1
        if not pair(lo) or gap(lo-1)-gap(lo)<.22*radius:
            continue
        hi = i
        while hi+1<len(frames) and pair(hi+1) and gap(hi+1)>gap(hi):
            hi += 1
        change = gap(hi)-gap(lo)
        if change<.5*radius:
            continue
        # Sensitivity only. Allow one pixel each on the face and ball
        # at both endpoints and compare independent local scale estimates.
        scales = [scale,76./data["survey"]["blade"][2],
                  20./frames[lo][2][2],20./frames[hi][2][2]]
        first = dict(trough_ms=ms(frames[lo][0]),peak_ms=ms(frames[hi][0]),
                     rise_mm=round(change*scale,1),
                     sensitivity_mm=[round((change-4)*min(scales),1),
                                     round((change+4)*max(scales),1)],
                     rising_pairs=sum(lo<j<=hi for j in rises),
                     closed=hi+1<len(frames) and pair(hi+1) and gap(hi+1)<gap(hi))
        break
    visible = [(t,m[2]) for t,_,m in frames if m is not None]
    tail = visible[-3:]
    def missing(k):
        return [ms(f[0]) for f in frames if f[k] is None]
    return dict(frames=len(frames),first=first,rising_ms=[ms(frames[i][0]) for i in rises],
                unobserved_ball_ms=missing(2),unobserved_blade_ms=missing(1),
                held_radius_px=round(radius,1),
                tail_radius_px=round(median(r for _,r in tail),1) if tail else None,
                tail_over_held=round(median(r for _,r in tail)/radius,2) if tail else None,
                clearance_mm=[[ms(t),round(gap(i)*scale-26.,1) if gap(i) is not None else None]
                              for i,(t,_,_) in enumerate(frames)])


def audit(folder):
    result = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if (data.get("wrist_relay",{}).get("profile")=="react1"
                and data.get("active") is not None and not data["summary"]["demo"]):
            result[path.name] = measure(data)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--summary",action="store_true")
    args = parser.parse_args()
    result = audit(args.folder)
    if args.summary:
        for entry in result.values():
            if entry:
                del entry["clearance_mm"]
    print(json.dumps(result,indent=2,allow_nan=False))
