"""CL1947. Carry only the chosen motor's visible startup evidence."""
from pathlib import Path

import numpy as np

from . import joint_sequence_fit as fit, recognize_motion_report as score
from .joint_sequence_fit import pair, actor, films, sessions, teacher, RESULT, ROOT, ROLES

OUT = ROOT/"history.json.gz"
NAMES = (*ROLES,"carry","first","reverse","family","hindsight")


def role(name,prior,r,other="issued"):
    options = ("broad",other)
    if name in ROLES:
        return name
    if name=="family":
        return options[int(r["arm"]!="original")]
    if name=="hindsight":
        return options[int(r[other]["n"]>r["broad"]["n"])]
    if name not in ("carry","first","reverse"):
        raise ValueError(name)
    if prior is None:
        return "broad"
    return options[prior^int(name=="reverse")]


def run(rows,name,other="issued"):
    items,path = [],[]
    for r in rows:
        if r["i"]%6==0:
            prior = None
        key = role(name,prior,r,other)
        v = r[key]
        items.append(dict(rehearsal=r["broad"],mixed=r[other]))
        # For single controls outside the two-movement choice, compute metrics separately.
        if key not in ("broad",other):
            items[-1]["mixed"] = v
        path.append(dict(i=r["i"],arm=r["arm"],j=int(key!="broad"),key=key,n=v["n"],cue=v["cue"]))
        if name!="first" or prior is None:
            prior = v["cue"]
    stats = score.summarize(items,path)
    y = np.array([t["n"] for t in path])
    base = np.array([[r[k]["n"] for r in rows] for k in ("broad",other)])
    diff = (y-base).reshape(2,4,6).sum(2)
    stats["actual_omit"] = diff.sum(1)-diff.max(1)
    stats["actual_lost"] = ((y==0)&(base>0)).sum(1)
    stats["correct"] = sum(t["cue"]==int(t["arm"]!="original") for t in path)
    stats["matched"] = sum(t["key"]==role("family",None,r,other) for r,t in zip(rows,path,strict=True))
    return path,stats


def main():
    data = pair.read(RESULT)
    files = [Path(__file__),RESULT,Path(fit.__file__),Path(score.__file__),Path(actor.__file__)]
    out,paths = {},{}
    for wave in (True,False):
        for mode in ("original",*teacher.ARMS,*["switch_"+v for v in teacher.ARMS]):
            for material in ("ordinary","soft"):
                rows = []
                for i in range(24):
                    arm = mode if not mode.startswith("switch_") else (mode[7:] if i%6 in (2,3,4) else "original")
                    key = arm if wave else arm+"_plain"
                    v = data["rows"][key][2*i+int(material=="ordinary")]
                    assert v["i"]==i and v["panel"]==material
                    rows.append(dict(v,arm=arm))
                label = mode+("_wave_" if wave else "_plain_")+material
                series = {k:run(rows,k) for k in NAMES}
                series.update({"alt_"+k:run(rows,k,"proposal") for k in NAMES[4:]})
                out[label] = {k:a[1] for k,a in series.items()}
                paths[label] = {k:a[0] for k,a in series.items()}
    sessions.base.write(OUT,dict(report=out,paths=paths,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
