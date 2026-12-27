"""CL1925. Chronological release histories without physics or rejected observations."""
from pathlib import Path
from hashlib import sha256
import itertools
import numpy as np
from . import switch_evidence as test
from .switch_evidence import history, ROOT, RESULT
from .recognize_motion import pair, sessions, films, LAWS, ROLES

OUT = ROOT/"history.json.gz"
NAMES = (*history.MODES,*ROLES,"carry","latest","oracle")


def sequence(initial,cut,end):
    return [initial^int(cut<=i%6<end) for i in range(24)]


def run(lookup,signature,models,seq,name):
    offers = [lookup[LAWS[j],i] for i,j in enumerate(seq)]
    trace = []
    for i in range(0,24,6):
        group = offers[i:i+6]
        if name in history.MODES:
            trace.extend(history.run(group,name,signature,models))
        else:
            trace.extend(history.score.run(group,name))
    v = history.score.summarize(offers,trace)
    right = np.array([s["j"] for s in trace])==seq
    v.update(correct=right.sum(),accuracy=right.reshape(4,6).sum(0))
    if name in ("context","raw","last"):
        v["after"] = ((np.array([t["update"] for t in trace])>.5)==seq).sum()
    n = np.array([s["n"] for s in trace])
    v["by_setup"] = n.reshape(4,6).sum(1)
    v["by_drop"] = n
    return trace,v


def main():
    assert sha256(history.RESULT.read_bytes()).hexdigest()=="b5e5a5ba71b2bc7df2b93c84f794560e04c62ee2e6f22ad5ea9fcf5def1b8864"
    models = pair.read(history.RESULT)["models"]
    data = pair.read(RESULT)
    lookup = {(r["panel"],r["i"]):r for r in data["rows"]}
    assert len(lookup)==48 and len(data["proofs"])==100
    files = [*test.inputs(),Path(__file__),RESULT,Path(history.model.prior.__file__),
             Path(history.model.arc.__file__),Path(history.model.prior.arc_balance.__file__)]
    obs = {}
    for (law,i),r in lookup.items():
        for k in ROLES:
            s = r[k]
            np.testing.assert_allclose(np.array(s["params"][128:138]).reshape(2,5)[:,:3],
                                       test.TOOLS[i//6],atol=1.e-14,rtol=0.)
            path = ROOT/k/law/f"active-{i}.json.gz"
            files.append(path)
            film, = pair.read(path)
            assert s["lesson"]==history.model.prior.lesson(history.model.prior.contacts(film["detections"]))
            obs[law,i,k] = history.model.observe(film["detections"])
    def signature(row,j):
        return obs[row["panel"],row["i"],ROLES[j]]
    report,paths,robust = {},{},{}
    for cut,end in [(0,0),*itertools.combinations(range(1,6),2)]:
        totals = robust[f"{cut}-{end}"] = {}
        for j in (0,1):
            series = LAWS[j]+("_first" if cut else "")
            seq = sequence(j,cut,end)
            if (cut,end) in ((0,0),(2,4)):
                report[series],paths[series] = {},{}
            for name in NAMES:
                trace,v = run(lookup,signature,models,seq,name)
                if (cut,end) in ((0,0),(2,4)):
                    report[series][name] = v
                    paths[series][name] = trace
                totals[name] = totals.get(name,0)+v["by_setup"]
    sessions.base.write(OUT,dict(report=report,paths=paths,robust=robust,pins=films.src.pins(files),
                        cpu=pair.cpu()))


if __name__=="__main__":
    main()
