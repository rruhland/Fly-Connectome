"""Offline measurement from one stationary setup. Python 3.10+, no device access."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import expm1, hypot, isfinite, sqrt
from pathlib import Path
from statistics import median
import sys

if __package__:
    from . import rebound_pair as wait
else:
    import rebound_pair as wait

G = 9.81
TARGET = G*8/60
CONTACT = .020
BANDS = ("slow","middle","fast")
NOTICE = ("Offline optical comparison only. Independently verify one freely released ball, "
          "a stationary blade and fixed camera in each recording. Compare the same ball and "
          "support, including impact depth. Powered speed assumes the same response in motion. "
          "No movement, safety, readiness or material identification decision.")


def require(valid,reason):
    if not valid:
        raise ValueError(reason)


def clip(path):
    """Read a regular local movie with positive, chronological presentation timestamps."""
    try:
        import cv2
        import numpy as np
        if __package__:
            from . import desk_marks as marks
        else:
            import desk_marks as marks
    except ImportError as e:
        raise ValueError("Local movies require OpenCV and NumPy. Numeric wait1 copies use Python alone.") from e
    with path.open("rb") as f:
        header = f.read(12)
    require(header[:4] in (b"RIFF",b"\x1aE\xdf\xa3") or header[4:8]==b"ftyp",
            "Expected a plain local AVI, MKV, MOV or MP4")
    cap = cv2.VideoCapture(str(path.resolve()),cv2.CAP_FFMPEG)
    tracker = marks.PersistentStreak()
    rows,blades = [],[]
    try:
        require(cap.isOpened(),"Could not decode local movie")
        while True:
            ok,image = cap.read()
            if not ok:
                break
            require(len(rows)<1200 and image.shape==(480,640,3),
                    "Expected original 640 x 480 side movie, at most 1200 frames")
            t = cap.get(cv2.CAP_PROP_POS_MSEC)*.001
            require(isfinite(t) and (not rows or t>rows[-1]["stamp"]),
                    "Missing or repeated frame timestamps")
            ball = tracker.locate(t,image)
            if ball is None:
                ball = marks.small_recovery(tracker,t,image)
            if ball is not None:
                ball = list(map(float,ball))
            center,shape = marks.black_face(image)
            face = None
            if center is not None:
                face = list(map(float,center))
                if len(rows)<12:
                    blades.append([*face,float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))])
            rows.append(dict(stamp=t,sampled=t,marks=[face,ball,None],wrist=None))
    finally:
        cap.release()
    require(len(blades)>=3,"Insufficient initial paddle marks")
    return dict(profile="wait1",blade=[median(x) for x in zip(*blades)],rows=rows)


def parse(path):
    require(path.is_file() and not path.is_symlink(),"Use a regular local file")
    size = path.stat().st_size
    if path.suffix.lower() in (".avi",".mkv",".mov",".mp4"):
        require(size<=128*1024**2,"Movie too large")
        return clip(path)
    require(path.suffix.lower()==".json" and size<=16*1024**2,"Expected wait1 JSON or side movie")
    def unique(items):
        d = dict(items)
        require(len(d)==len(items),"Duplicate JSON key")
        return d
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def crest(points):
    """Local gravity-constrained apex. A constant camera delay cancels out."""
    t0 = points[len(points)//2][0]
    t = [a-t0 for a,z,x in points]
    y = [z+.5*G*q*q for q,(_,z,x) in zip(t,points)]
    tm,ym = sum(t)/len(t),sum(y)/len(y)
    v = sum((q-tm)*a for q,a in zip(t,y))/sum((q-tm)**2 for q in t)
    b = ym-v*tm
    ta = v/G
    err = max(abs(z-b-v*q) for q,z in zip(t,y))
    require(t[0]<=ta<=t[-1] and err<.0045,"Unresolved peak")
    return t0+ta,b+.5*G*ta*ta


def observed(record):
    require(isinstance(record,dict) and "interval_fault" not in record,"Missing registration or timing fault")
    marks,faces,_ = wait.optical(record)
    require(len(marks)>=10,"Insufficient side observations")
    scale = .076/record["blade"][2]
    require(len(faces)>=8,"Insufficient support observations")
    # Check the whole record. Once the setup changes this is no longer one
    # known stationary recording. The independent stationary check is essential.
    require(max(v for _,v in faces)<.0045,"Paddle or camera movement")
    start = None
    for j in range(4,len(marks)-5):
        ts,zs,xs = zip(*marks[j-4:j])
        if (.065<=ts[-1]-ts[0]<=.21 and max(zs)-min(zs)<.0045 and max(xs)-min(xs)<.005
                and .068<median(zs)<.285):
            start = j
            break
    require(start is not None,"Missing stationary release reference")
    held = median(zs)
    require(abs(median(xs))<.025,"Off-center hold")
    held_t = set(ts)
    radii = [p["marks"][1][2]*scale for p in record["rows"] if p["stamp"] in held_t]
    require(.015<median(radii)<.026,"Unsupported held ball size")
    first = next((j for j in range(start,len(marks)) if marks[j][1]<held-.005),None)
    require(first is not None,"No descent")
    low = next((j for j in range(first,len(marks)-1)
                if marks[j][1]<.064 and marks[j+1][1]>marks[j][1]+.002),None)
    require(low is not None,"No visible first turn")
    require(marks[low][1]>.009 and abs(marks[low][2])<.022,"Uncertain contact location")
    before = [t-sqrt(2*(held-z)/G) for t,z,x in marks[first:low] if held-z>.004]
    require(len(before)>=2 and max(before)-min(before)<.024,"Uncertain free fall")
    release = median(before)
    fall = sqrt(2*(held-CONTACT)/G)
    contact = release+fall
    require(abs(marks[low][0]-contact)<.048,"Inconsistent impact clock")
    window = [(j,p) for j,p in enumerate(marks) if j>low and .017<=p[0]-contact<=fall*1.32]
    require(len(window)>=3,"Missing rise or descent")
    top,point = max(window,key=lambda v:v[1][1])
    require(top>low+1 and top+1<len(marks),"Peak lacks both sides")
    near = marks[top-1:top+2]
    require(near[0][0]-contact>.009 and near[-1][0]-near[0][0]<.113,"Peak overlaps an uncertain turn")
    t,peak = crest(near)
    span = marks[first-1:top+2]
    require(all(.006<=b[0]-a[0]<=.077 for a,b in zip(span,span[1:])),"Timing gap")
    require(max(abs(p[2]) for p in span)<.031,"Lateral drift")
    require(peak-marks[low][1]>.007 and .032<peak<held,"Unresolved rebound")
    require(abs(t-contact-sqrt(2*(peak-CONTACT)/G))<.023,"Inconsistent peak clock")
    evidence = [d for when,d in faces if release-.060<=when<=t+.035]
    require(len(evidence)>=6,"Missing paddle near impact")
    u,w = speeds(held,peak)
    require(1.0<u<2.29 and .35<w/u<.93,"Outside supported speed or rebound")
    return dict(held_m=held,peak_m=peak,u=u,w=w,ratio=w/u,
                band=BANDS[int(u>=1.445)+int(u>=1.795)],x_m=marks[low][2],
                held_radius_m=median(radii),blade=record["blade"],turn_s=contact-record["rows"][0]["stamp"],peak_s=t-record["rows"][0]["stamp"])


def speeds(held,peak,scale=1.,contact=CONTACT,drag=0.,bias=0.):
    h = held*scale-contact
    a = peak*scale-contact+bias
    if drag:
        return sqrt(-G*expm1(-2*drag*h)/drag),sqrt(G*expm1(2*drag*a)/drag)
    return sqrt(2*G*h),sqrt(2*G*a)


def assess(record):
    try:
        return dict(status="review",**observed(record))
    except (ValueError,OverflowError,TypeError,KeyError,ZeroDivisionError) as e:
        return dict(status=str(e))


def demand(pairs,coupling=1.,loss=0.):
    """Equal-height, equal-speed, vertical 8-read flight, no active drag or angle."""
    points = []
    for u,w in pairs:
        w -= loss*u
        if w<=0 or w>=u or points and (u<=points[-1][0] or w<=points[-1][1]):
            return None
        points.append((u,w,.5*(u+w),.5*(u-w)))
    for a,b in zip(points,points[1:]):
        if a[2]<=TARGET<=b[2]:
            weight = (TARGET-a[2])/(b[2]-a[2])
            return 1000*(a[3]+weight*(b[3]-a[3]))/coupling
    return None


def band_summary(samples):
    w = median(t["w"] for t in samples)
    return dict(n=len(samples),incoming_m_s=median(t["u"] for t in samples),
                outgoing_m_s=w,ideal_45_mm_same_closing_mm_s=max(50.,1000*(sqrt(2*G*.045)-w)),
                median_ratio=median(t["ratio"] for t in samples))


def monotone(pairs):
    if demand(pairs) is None:
        return None
    for (u,w),(v,x) in zip(pairs,pairs[1:]):
        if u+w<=2*TARGET<=v+x:
            return [1000*max(0.,u-TARGET,TARGET-x),1000*min(v-TARGET,TARGET-w)]


def leave_one(rows):
    """Independent deletion in each band, including the undeleted center."""
    return [rows]+[rows[:i]+rows[i+1:] for i in range(len(rows))]


def compare(rows):
    kept = [r for r in rows if r["status"]=="review"]
    bins = [[r for r in kept if r["band"]==band] for band in BANDS]
    counts = [len(b) for b in bins]
    out = dict(status="insufficient slow and fast observations",offered=len(rows),
               accepted=len(kept),counts=counts,
               bands={name:band_summary(b) for name,b in zip(BANDS,bins) if b})
    if min(counts[0],counts[2])<3:
        return out
    slow,_,fast = bins
    ratio = median(r["held_radius_m"] for r in fast)/median(r["held_radius_m"] for r in slow)
    blades = list(zip(*(r["blade"] for r in kept)))
    reference = median(blades[-1])
    if (not .977<=ratio<=1.096 or any(max(x)-min(x)>.045*reference for x in blades)
            or abs(median(a["x_m"] for a in slow)-median(a["x_m"] for a in fast))>.012):
        return dict(out,status="setup or placement differs between recordings")
    if median(r["u"] for r in fast)-median(r["u"] for r in slow)<.50:
        return dict(out,status="insufficient speed range")

    central = [(median(r["u"] for r in b),median(r["w"] for r in b)) for b in bins if b]
    out["slow_minus_fast"] = out["bands"]["slow"]["median_ratio"]-out["bands"]["fast"]["median_ratio"]
    span,shaken,demand_range = [],[],[]
    for scale in (.96,1.04):
        for contact in (.016,.024):
            for drag in (0.,.18):
                for sign in (-1.,1.):
                    ratios,altered = [],[]
                    for b,direction in ((slow,sign),(fast,-sign)):
                        pairs = [speeds(r["held_m"],r["peak_m"],scale,contact,drag,.001*direction)
                                 for r in b]
                        e = [median(w/u for u,w in group) for group in leave_one(pairs)]
                        ratios.append([min(e),max(e)])
                        motion = .020*direction
                        ep = [median((w+motion)/(u-motion) for u,w in group)
                              for group in leave_one(pairs)]
                        altered.append([min(ep),max(ep)])
                    for values,results in ((ratios,span),(altered,shaken)):
                        results.extend((values[0][0]-values[1][1],values[0][1]-values[1][0]))
                    if min(counts)>=3:
                        groups = [[speeds(r["held_m"],r["peak_m"],scale,contact,drag,.001*sign)
                                   for r in b] for b in bins]
                        nominal = [(median(a),median(b)) for a,b in (zip(*g) for g in groups)]
                        demand_range.append(demand(nominal))
    out.update(sensitivity=[min(span),max(span)],extra_motion_sensitivity=[min(shaken),max(shaken)])
    out["status"] = ("higher retention at lower speed" if min(span)>.015 else
                     "lower retention at lower speed" if max(span)<-.015 else "unresolved")
    if min(counts)>=3:
        out["ideal_8_read_mm_s"] = dict(estimate=demand(central),
            optical_sensitivity=[min(demand_range),max(demand_range)] if None not in demand_range else None,
            monotone_knots_only=monotone(central),
            retained_ratio_minus_05=demand(central,loss=.05),coupling_85=demand(central,coupling=.85))
    return out


def review(records):
    rows,seen,turns = [],set(),set()
    for record in records:
        result = assess(record)
        if result["status"]=="review":
            signature = sha256(json.dumps([[round(p["stamp"]-record["rows"][0]["stamp"],5),p["marks"][:2]]
                                          for p in record["rows"]]).encode()).digest()
            # Rolling wait1 exports can contain exactly the same event with a
            # longer stationary prefix or a different end. Match its raw clock.
            event = tuple((p["stamp"],*p["marks"][1]) for p in record["rows"] if
                           p["marks"][1] and abs(p["stamp"]-record["rows"][0]["stamp"]
                                                 -result["turn_s"])<.065)
            if signature in seen or len(event)>=2 and event in turns:
                result = dict(status="duplicate observation")
            seen.add(signature)
            turns.add(event)
        rows.append(result)
    return dict(notice=NOTICE,summary=compare(rows),rows=rows)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("copies",nargs="*",type=Path,help="One passive release per wait1 JSON or movie")
    parser.add_argument("--demo",action="store_true",help="Use the two bundled simulated comparisons")
    args = parser.parse_args()
    if args.demo:
        if args.copies:
            parser.error("Use demo or local copies separately")
        import zipfile
        source = Path(sys.argv[0])
        if not zipfile.is_zipfile(source):
            parser.error("Use the bundled .pyz for the demo")
        with zipfile.ZipFile(source) as app:
            records = json.loads(app.read("demo.json"))
        data = dict(notice=NOTICE,simulated={k:review(r)["summary"] for k,r in records.items()})
    else:
        if not 1<=len(args.copies)<=60:
            parser.error("Supply 1–60 local copies of independent passive drops")
        try:
            data = review(parse(p) for p in args.copies)
        except (OSError,ValueError,OverflowError,RecursionError) as e:
            parser.error(str(e))
    print(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
