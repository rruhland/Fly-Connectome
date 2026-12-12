"""Measure the size of the late-bounce population with an optical cue before the stroke."""
from pathlib import Path
import sys
import numpy as np

from . import tt704_next_coach as M, tt695_outbound_stance as O, tt644_effect_learning as E
from .tt4_transfer_trial import _read,_write,_hash

T = M.T
ROOT = Path("artifacts/tt705_late_bounce")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    M.check()
    files = [Path(__file__),Path(O.__file__),Path(E.__file__),E.T.PLAN,M.PLAN,T.PLAN,
             M.ROOT/"summary.json",T.ROOT/"summary.json",*[E.T.path(g) for g in _read(E.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="All four TT704 teacher failures bounced five or more control clocks after the "
        "public cue. From that first sight only, estimate time for a descending ball to reach "
        "0.78 m by constant gravity. A rising ball or one with predicted bounce sooner than "
        "4.5 clocks is ordinary. Test whether the delayed group accounts for a large share of "
        "TT553 faults. Report stock and first stroke coached TT582 continuations, then two TT643 "
        "historical panels separately. TT643 includes some parent games in TT582, with different "
        "draws and prior exposure in other experiments. Separate actual bounce clocks are for "
        "retrospective checks only.",
        gate="Pursue a new skill specifically for the slow descending family only if it accounts "
        "for >=6/24 stock arm faults with >=2x the ordinary fault rate in each of TT568 and TT571. "
        "Otherwise do not spend a curriculum fitting this specialized skill. No qualification."))


def remaining(x):
    if x[5]>=0.:
        return 0.
    return 60.*(x[5]+np.sqrt(x[5]**2+19.62*max(x[2]-.78,0.)))/9.81


def summarize(rows):
    def count(test):
        return dict(n=sum(test),faults=sum(v["fault"] and b for v,b in zip(rows,test)))
    a = [v["ticks"]>=4.5 for v in rows]
    left,right = count(a),count([not b for b in a])
    return dict(late=left,ordinary=right,physical=count([r["bounce"]>=5 for r in rows]),
                correct=sum(b==(r["bounce"]>=5) for b,r in zip(a,rows)),
                passes=bool(left["faults"]>=6 and left["faults"]*right["n"]>=2*right["faults"]*left["n"]))


def entry(h,d,t,paid):
    x = h["x"]
    assert O.B.onset(x)
    return dict(ticks=float(remaining(x)),bounce=d["near_bounce"]["step"]-t,fault=not paid)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    source = _read(T.ROOT/"summary.json")
    data = dict(stock=[],coach=[],practice=[],transfer=[])
    for c in T.check()["cases"]:
        for j in range(4):
            for role,f in (("stock",T.N.file(c,"stock",j)),("coach",T.file(c,j))):
                if role=="coach":
                    assert _hash(f)==source["files"][f.name]
                z = _read(f)
                if not z["target"]["powered"]:
                    continue
                h = z["public_suffix"]
                cue = h[O.clocks(h)[2]]
                d = z["placements"]["delivered"][c["leg"]+1]
                data[role].append(entry(cue,d,cue["t"],z["target"]["next_legal"]))
    for mode in ("practice","transfer"):
        games = {}
        for v in E.records(mode):
            c = v["case"]
            if c["origin"] not in games:
                games[c["origin"]] = _read(Path(c["origin"]))["points"]
            d = games[c["origin"]][c["point"]]["placements"]["delivered"][c["leg"]]
            data[mode].append(entry(v["history"][14],d,v["onset"],c["paid"]))
    results = {k:summarize(v) for k,v in data.items()}
    advance = all(results[k]["passes"] for k in ("practice","transfer"))
    print(results,advance)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),results=results,advance=advance,data=data))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
