"""CL1931. First-rebound evidence is available for the next release only."""
from pathlib import Path
import numpy as np
from . import first_material as test, early_recoil as cue, recognize_motion_report as report
from .first_material import ROOT, RESULT, exp, films, pair, sessions

OUT = ROOT/"history.json.gz"
NAMES = ("latest","mean","ema","first","reverse","broad","rehearsal","material","hindsight")


def action(memory,name):
    if name in ("rehearsal","broad"):
        return int(name=="broad")
    if name not in NAMES[:5]:
        raise ValueError("Diagnostic or unsupported")
    if not memory:
        return 1
    if name=="mean":
        f = np.mean(memory)
    elif name=="ema":
        f = memory[0]
        for r in memory[1:]:
            f = .5*(f+r)
    elif name=="first":
        f = memory[0]
    else:
        f = memory[-1]
    return int(f<.58)^int(name=="reverse")


def run(rows,name):
    path = []
    for i,r in enumerate(rows):
        if i%6==0:
            memory = []
        if name=="material":
            j = int(r["level"]<.58)
        elif name=="hindsight":
            j = int(r["mixed"]["n"]>r["rehearsal"]["n"])
        else:
            j = action(memory,name)
        s = r[report.ROLES[j]]
        q = s["cue"]
        path.append(dict(i=i,j=j,n=s["n"],floor=s["floor"],cue=q,retained=len(memory)))
        if q is not None:
            memory.append(q)
    return path


def main():
    files = [Path(__file__),RESULT,exp.RESULT,Path(test.__file__),Path(cue.__file__),
             Path(cue.camera.__file__),Path(report.__file__),Path(test.audit.grade.__file__)]
    before,after = pair.read(exp.RESULT),pair.read(RESULT)
    assert len(after["proofs"])==26 and len(after["rows"])==24
    rows = []
    for i,(a,b) in enumerate(zip(before["rows"],after["rows"],strict=True)):
        assert i==a["i"]==b["i"] and a["seed"]==b["seed"]
        r = dict(i=i,level=a["level"],first=b["first_command"])
        actions = (a["rehearsal"],b["broad"])
        tapes = [exp.path(i,test.NAME),ROOT/test.NAME/f"active-{i}.json.gz"]
        stop = min(s["stop"] for s in actions)
        for k,s,p in zip(report.ROLES,actions,tapes,strict=True):
            files.append(p)
            film, = pair.read(p)
            t,q = cue.cue(film["detections"])
            motion = None
            if s["start"] is not None:
                u = np.rint(np.array([v["issued"] for v in film["trace"][16:]])/(360./4096.))
                np.testing.assert_array_equal(u[:,1:4],s["pitch"])
                measured = np.array([v["measured"][1:4] for v in film["trace"][16:]])
                motion = test.audit.grade.prior.verifier.quality.movement(u,measured,s["start"],stop,film)
            r[k] = dict(s,cue=q,read=t,motion=motion)
        rows.append(r)
    paths = {k:run(rows,k) for k in NAMES}
    scores = {}
    for k,path in paths.items():
        s = report.summarize(rows,path)
        v = np.array([p["n"] for p in path])
        l = np.array([r["level"] for r in rows])
        first = np.arange(len(rows))%6
        scores[k] = dict(s,by_level=[v[l==g].sum() for g in (.54,.62)],by_setup=v.reshape(4,6).sum(1),
                         switches=[v[first==i].sum() for i in (2,4)],observed=sum(p["cue"] is not None for p in path))
    sessions.base.write(OUT,dict(paths=paths,report=scores,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
