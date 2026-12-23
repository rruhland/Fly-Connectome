"""Review saved Ready table tracks locally. No camera, model or motor access."""
import argparse
import json
from pathlib import Path

from scripts.continual.bounce_drift import displacement, early_drift


def reversal(rows,marks,active):
    """Describe a large downward to upward turn, even in older unscaled clips."""
    if active is None:
        return None
    seen = [(row["stamp"]-active,ball,face) for row,(face,ball,_) in zip(rows,marks,strict=True)
            if ball is not None and row["point"] is not None and -.16<=row["stamp"]-active<=.45]
    for i in range(1,len(seen)-2):
        t,(x,y,r),face = seen[i]
        prev,(_,py,_),_ = seen[i-1]
        if t<-.04 or t>.235 or not 0<t-prev<=.10 or y-py<.25*r or seen[i+1][1][1]>y:
            continue
        window = []
        last = t
        for stamp,ball,blade in seen[i+1:]:
            if stamp>t+.18 or not 0<stamp-last<=.08 or not .65*r<ball[2]<1.45*r:
                break
            window.append((stamp,ball,blade))
            last = stamp
        if len(window)<2 or last-t<.08:
            continue
        rise = y-min(ball[1] for _,ball,_ in window)
        if rise<.8*r:
            continue
        return dict(low_ms=round(t*1000),span_ms=round(1000*(last-t)),
                    rise_px=round(rise,1),dx_px=round(window[-1][1][0]-x,1),
                    blade_marks=int(face is not None)+sum(b is not None for _,_,b in window))
    return None


def review(data):
    rows,marks,active = data["samples"],data["marks"],data["active"]
    survey = data["survey"]
    turn = reversal(rows,marks,active)
    result = dict(profile=survey.get("profile"),turn=turn,decision_ms=None,
                  projected_radii=None,drift_radii=None)
    # Legacy calibration residuals are not blade radii.
    if survey.get("profile")=="desk1":
        blade = survey["blade"]
        result["drift_radii"] = displacement(rows,marks,active,blade)
        guess = early_drift(rows,marks,active,blade)
        if guess is not None:
            result["decision_ms"] = round(1000*(guess[0]-active))
            result["projected_radii"] = guess[1]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=Path("runs/ready/drops"))
    folder = cli.parse_args().folder
    if not folder.is_dir():
        cli.error("Expected a directory of Ready drop records")
    for path in sorted(folder.glob("*.json")):
        print(json.dumps(dict(file=path.name,**review(json.loads(path.read_text(encoding="utf-8")))),
                         allow_nan=False))


if __name__=="__main__":
    main()
