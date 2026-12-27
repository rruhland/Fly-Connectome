"""CL1915. Subtract blade velocity at the second collision, holding geometry fixed."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import velocity_match_follow as follow
from .velocity_match_follow import ROOT, io, exp, pair, films

PLAN = ROOT/"CONTACT.md"
LOCK = "9674cdd398eea01fbb7fe95f00f1741004dd28c533cad5baf8b576e6848da60c"
RESULT = ROOT/"contact.json.gz"
SUMMARY = ROOT/"contact_summary.json"
KINDS = ("observed","impulse","rigid","settled")


def source(intervene):
    """Modify a private in-memory copy of CL1909's collision scorer."""
    text = pair.probe()
    override = "if(count==1)lift-=bending;" if intervene else ""
    for old,new in (
        ("Q q=s.ready;", "Q q=s.ready; V priorFlex{};"),
        ("double approach=dot(v,n)-lift;",
         "double bending=dot(n*flex-priorFlex,n)/dt;"+override+"double approach=dot(v,n)-lift;"),
        ("hit[5]=off[1]; hit[6]=v[1];", "hit[5]=bending; hit[6]=approach;"),
        ("face=next; n0=n;", "priorFlex=n*flex; face=next; n0=n;")):
        assert text.count(old)==1
        text = text.replace(old,new)
    return text


@contextmanager
def runtime(intervene):
    code = source(intervene)
    with patch.object(pair.fit.law,"source",lambda _:code), pair.fit.law.runtime(pair.fit.fork) as sim:
        yield sim


def run(prev,tape,standard,substitute):
    p = np.array(prev["params"])
    e = dict(deadline=prev["deadline"],setup=pair.fit.law.calibration("constant",p[109],2.,0.))
    result = {}
    for kind in KINDS:
        config = p.copy()
        if kind=="rigid":
            # CL1277's two Mode records have fields w,d,g,x,v.
            assert np.all(config[[130,135]]>0.)
            config[[130,135]] = 0.
        elif kind=="settled":
            config[106] = 0.
        sim = substitute if kind=="impulse" else standard
        h = sim(config,tape,e["setup"])[0]
        h = h[h[:,3]>0]
        a,b = pair.common.grade(sim,dict(e,p=[config]),tape)
        if kind=="observed":
            np.testing.assert_allclose(h[:,:5],prev["hits"],rtol=0.,atol=1.e-7)
            np.testing.assert_array_equal(a[:,0],prev["shifts"])
            np.testing.assert_array_equal(b[:,0],prev["upper"])
        if kind=="impulse":
            base = result["observed"]["hits"]
            np.testing.assert_array_equal(h[0],base[0])
            if len(base)>1:
                np.testing.assert_array_equal(h[1,2:6],base[1,2:6])
                assert h[1,0]==base[1,0]-base[1,5]
        if kind=="rigid":
            assert (h[:,5]==0).all()
        result[kind] = dict(hits=h,shifts=a[:,0],upper=b[:,0],n=a[6,0],high=b[6,0],
                            floor=a[:,0].min(),strong=b[:,0].min())
    return result


def report(rows,k):
    n = np.array([r[k]["n"] for r in rows])
    base = np.array([r["observed"]["n"] for r in rows])
    powers = np.array([sum(x[k]["n"]-x["observed"]["n"] for x in rows if x["i"]//6==g) for g in range(4)])
    matched = [r for r in rows if r["active"] and all(len(r[j]["hits"])>1 and
               r[j]["hits"][1,3]<r["deadline"] for j in KINDS)]
    def values(j):
        return np.array([r[j]["hits"][1] for r in matched])
    a,b = values(k), values("observed")
    return dict(**{j:sum(r[k][j] for r in rows) for j in ("n","high","floor","strong")},
                reach=(n[:,None]>=np.arange(1,9)).sum(0),by_history=powers,omit=powers.sum()-powers.max(),
                saved=[int(((n>=d)&(base<d)).sum()) for d in (1,2)],
                lost=[int(((n<d)&(base>=d)).sum()) for d in (1,2)],
                missing=sum(r["active"] for r in rows)-len(a),
                contact=dict(n=len(a),speed=np.mean(a[:,0])*1000.,rise=np.mean(a[:,1])*1000.,
                             time_change=np.mean(abs(a[:,3]-b[:,3]))*1000.,
                             slower=np.sum(a[:,0]<b[:,0]-1.e-9),faster=np.sum(a[:,0]>b[:,0]+1.e-9)))


def predict(rows):
    later = [r for r in rows if r["i"]%6 and r["active"]]
    correction = np.asarray([r["predicted"] for r in later])
    actual = np.asarray([r["observed"]["hits"][1,5]*1000. for r in later])[:,None]
    return dict(n=len(later),zero=np.mean(abs(actual)),mae=np.mean(abs(actual-correction),axis=0),
                reverse=np.mean(abs(actual+correction),axis=0),sign=(actual*correction>0).sum(axis=0))


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    files = [PLAN,Path(__file__),exp.RESULT,follow.RESULT,Path(io.__file__),Path(exp.__file__),
             *(Path(m.__file__) for m in (pair,pair.common,pair.fit.law,pair.fit.motor,pair.fit.fork))]
    parent = pair.read(exp.RESULT)["rows"]
    feedback = pair.read(follow.RESULT)["rows"]
    records,summary = {},{}
    with runtime(False) as standard,runtime(True) as substitute:
        for role in exp.ROLES:
            rows = []
            for i,r in enumerate(parent):
                film,_ = io.load(exp.path(i,role),files)
                assert r["seed"]==film["seed"]
                tape = np.asarray([t["issued"] for t in film["trace"][16:]])/follow.replay.TICK
                prev = r[role]
                np.testing.assert_array_equal(tape[:,1:4],prev["pitch"])
                test = run(prev,tape[None],standard,substitute)
                if role==follow.ROLE and feedback[i]["detail"]:
                    pred = feedback[i]["detail"]["predicted"]
                    test["predicted"] = np.subtract(pred["face"],pred["body"])
                rows.append(dict(i=i,seed=r["seed"],active=prev["start"] is not None,level=r["level"],
                                 deadline=prev["deadline"],**test))
            records[role] = rows
            summary[role] = {label:{k:report([r for r in rows if r["level"]==level],k) for k in KINDS}
                             for label,level in (("soft",.54),("firm",.62))}
    summary["predictions"] = predict(records[follow.ROLE])
    io.save(RESULT,dict(records=records,pins=films.src.pins(files)))
    io.save(SUMMARY,summary)
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
