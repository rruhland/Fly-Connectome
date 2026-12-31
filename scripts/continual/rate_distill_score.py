"""CL1944. Reissue realized-rate practice and equal-exposure controls."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import opening_memory_score as replay, steady_sessions as steady, rate_distill_fit as fit
from .rate_distill_fit import pair, actor, train, base, body, study, RESULT, films, sessions, old

NAMES = ("base","carry","reset","reverse","first","broad","constant","imitation","fixed")


def additional(files):
    screen = train.source.bench.governor.screen.weights()
    files.append(steady.RESULT)
    w = np.array(pair.read(old.prior.fitpath("rehearsal"))["w"])
    for row in pair.read(steady.RESULT)["rows"]:
        i,k = row["i"],row["panel"]
        s = row["rehearsal"]
        path = steady.path(i,"rehearsal",k)
        files.append(path)
        film, = pair.read(path)
        with steady.config(i,"rehearsal",k):
            e = train.source.bench.prepare(i,film,np.array(s["params"]),np.array(s["state"]),
                                           steady.exp.study.law("online"),screen)
        e["horizon"] = e["frames"][0]["choice"]["originalH"]
        e["control"] = old.prior.actor.rates(e["x"],e["horizon"],w[None])[0]
        yield k,i,film,e,s


def report(rows,name):
    s = replay.report(rows,name)
    n = np.array([r[name]["n"] for r in rows])
    ref = np.array([[r[k]["n"] for r in rows] for k in ("broad","reset","constant")])
    diff = (n-ref).reshape(3,4,6).sum(2)
    weak = np.array([r["panel"]=="soft" for r in rows])
    return dict(s,vs=diff,omit_vs=diff.sum(1)-diff.max(1),weak=n[weak].sum(),ordinary=n[~weak].sum(),
                lost_vs=[((n<k)&(ref>=k)).sum(1) for k in (1,2)])


def episode(ex,curve,wave,engine,memory,pre,w,ref):
    def control(broad,h,weights,previous):
        x = actor.apply(broad,h,weights,previous)
        x[0] = ex[3]["control"]
        x[5] = broad
        return x
    with patch.object(replay.actor,"apply",control),patch.object(replay,"NAMES",NAMES):
        return replay.episode(ex,curve,wave,engine,memory,pre,w,ref)


def main():
    files = [Path(__file__),Path(replay.__file__),Path(steady.__file__),study.RESULT,
             *(fit.model(k) for k in fit.ROLES),*fit.inputs()]
    model = {k:pair.read(fit.model(k))["model"] for k in fit.ROLES}
    w = np.repeat(np.array(model["adaptive"]["w"])[None],len(NAMES),axis=0)
    w[6] = model["constant"]["w"]
    w[7] = model["constant"]["pool"][0]
    np.testing.assert_array_equal(w[7],model["adaptive"]["pool"][0])
    assert not w[6:8,-2*actor.N:].any()
    pre = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    data = pair.read(study.RESULT)
    examples = list(old.challenge(old.weak,files))
    addition = list(additional(files))
    curves = dict(original=None,**{k:np.array(a) for k,a in data["curves"].items()})
    results,stats = {},{}
    cpp,probe = pair.run.CPP,pair.probe
    with ExitStack() as stack:
        engines = {}
        for k,z in curves.items():
            stack.enter_context(patch.object(pair.run,"CPP",cpp))
            stack.enter_context(patch.object(pair,"probe",probe))
            engines[k] = stack.enter_context(body.runtime(z))
        for name in (*curves,"switch_delay","switch_lead","soft","ordinary"):
            extra = name in steady.MATERIALS
            inputs = [v for v in addition if v[0]==name] if extra else examples
            for wave in ((True,) if extra else (True,False)):
                suffix = "" if wave else "_plain"
                key = name+suffix
                rows = results[key] = []
                assert len(inputs)==24
                for ex in inputs:
                    i = ex[1]
                    if i%6==0:
                        memory = None
                    k = "original" if extra else replay.response(name,i)
                    ref = ex[4] if extra else data["rows"][k+suffix][i]["rehearsal"]
                    row,memory = episode(ex,curves[k],wave,engines[k],memory,pre,w,ref)
                    if not extra:
                        np.testing.assert_array_equal(row["broad"]["pitch"],data["rows"][k+suffix][i]["broad"]["pitch"])
                    rows.append(row)
                stats[key] = {k:report(rows,k) for k in NAMES}
                print(key,[int(s["n"]) for s in stats[key].values()],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=results,report=stats,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
