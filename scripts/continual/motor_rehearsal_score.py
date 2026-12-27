"""CL1908. Reuse all CL1907 mechanical checks, including missing starts."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import motor_rehearsal as fit
from .motor_rehearsal import study,train,transfer,pair,films,sessions,RESULT

ROLES = ("base",*fit.ROLES,"fixed","clock","neutral")
MENU = ("base","imitate","zero",*fit.ROLES)


def opportunities(before,after):
    cases = []
    for a,b in zip(before,after,strict=True):
        assert (a["panel"],a["i"])==(b["panel"],b["i"])
        np.testing.assert_array_equal(a["base"]["pitch"],b["base"]["pitch"])
        r = dict(a,**b)
        eligible = [k for k in MENU if study.protected(r["base"],r[k])]
        tail = [k for k in eligible if r[k]["complete"]<=r["base"]["complete"]+1.e-10]
        cases.append(dict(index=a["i"],panel=a["panel"],eligible=eligible,tail=tail,
                          n=[r[k]["n"] for k in MENU]))
    return cases


def paired(cases):
    by_key = {(r["panel"],r["index"]):r for r in cases}
    assert len(by_key)==len(cases)
    out = []
    for i in sorted({c["index"] for c in cases}):
        a,b = (by_key[k,i] for k in ("constant","speed"))
        report = {}
        for k in ("eligible","tail"):
            allow = np.array([[role in r[k] or role=="base" for role in MENU] for r in (a,b)])
            n = np.array([r["n"] for r in (a,b)])
            grouped = n[:,allow.all(0)].sum(0).max()
            free = (n*allow).max(1).sum()
            report[k] = dict(base=n[:,0].sum(),shared=grouped,separate=free)
        out.append(dict(i=i,**report))
    return out


def main():
    files = [*train.inputs(),train.RESULT,Path(study.__file__),Path(__file__),Path(fit.__file__),
             Path(transfer.__file__),Path(transfer.earlier.__file__),fit.ROOT/"PROTOCOL.md",
             *[fit.fitpath(k) for k in fit.ROLES]]
    prior = pair.read(train.RESULT)
    examples = {name:list(train.examples(files,name=="practice")) for name in ("practice","later")}
    for t in transfer.examples(files):
        if t[-1] is not None:
            examples.setdefault(t[0],[]).append(t)
    print("Prepared",pair.cpu(),flush=True)
    model = dict(results={k:pair.read(fit.fitpath(k)) for k in fit.ROLES},selected="rehearsal")
    rows,report,cases,common = {},{},{},{}
    with pair.runtime() as (play,sim),patch.object(study,"ROLES",ROLES):
        for name,samples in examples.items():
            rows[name] = [study.evaluate(*t,model,play,sim) for t in samples]
            report[name] = {k:study.stats(rows[name],k) for k in ROLES}
            cases[name] = opportunities(prior["rows"][name],rows[name])
            if name in ("practice","later"):
                common[name] = paired(cases[name])
            print(name,pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=rows,report=report,cases=cases,common=common,
                                    cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
