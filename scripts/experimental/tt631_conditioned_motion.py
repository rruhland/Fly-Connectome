"""Condition a learned trajectory distribution on a later public observation."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt629_joint_projection as J
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt631_conditioned_motion")
PLAN = ROOT/"protocol.json"
ROLES = ("committed","fresh","ball","body")
SOURCE = J.representation.SOURCES
NOISE = .025


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    paths = list(map(Path,_read(SOURCE)["demos"]))
    pins = [Path(__file__),Path(J.__file__),SOURCE,J.PLAN,
            J.A.receipts.rails.CALIBRATION,*paths]
    out = dict(files=list(map(str,paths)),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
               reference="Paraschos, Daniel, Peters and Neumann (2013), Probabilistic Movement Primitives, "
                         "conditional mean eq. 5. DFKI movement_primitives/promp.py, SHA "
                         "9ab997d285d741559c12cb401ce10d1131e1187b. Use a discrete reference trajectory, "
                         "local Gaussian and measured observation as an additional random variable.",
               method="TT476 paid strokes. Hold out each complete release. At first search+5 commit to fifteen "
                      "reference positions. At +10 condition remaining motion on current stereo alone or that "
                      "and the encoder state. Compare to prediction from scratch using the same current packet, "
                      "bank and affine solve. Same retained examples with both inputs available for all roles. "
                      "Score the next five commanded references before touch and the first requested signed rate "
                      "at +10 on the actually observed state. Equal release weight. No physical outcomes inferred.",
               gate="To warrant live movement conditioning, require >=10% lower equal-release reference RMSE vs "
                    "the initial prediction and lower than the new prediction, wins on at least 8/12 releases "
                    "vs fresh and no increase in first signed command absolute error vs fresh. Prefer ball if "
                    "both pass to avoid relying on the teacher's previous motor choices.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def load(p):
    rows = []
    for path in map(Path,p["files"]):
        src = _read(path)
        r = src["record"]
        obs = r["public_demonstration"]
        for d in r["placements"]["delivered"]:
            if not d["near_contact"] or not d["far_contact"] or not d["near_landed"]:
                continue
            stop = d["near_contact"]["step"]
            ticks = [v["tick"] for v in r["searches"] if d["far_contact"]["step"]<=v["tick"]<stop]
            if not ticks:
                continue
            t = ticks[0]+5
            if t+J.N>=len(obs) or stop<=t+5:
                continue
            if any(obs[j]["x"] is None or obs[j]["x"][4]>=-.85 for j in (t,t+5)):
                continue
            k,k2 = [J.key(obs[j]["x"],obs[j]["q"],obs[j]["ref"],obs[j-1]["q"]) for j in (t,t+5)]
            path = np.array([s["ref"][:5] for s in obs[t+1:t+1+J.N]])
            rows.append(dict(release=src["id"],k=k,k2=k2,anchor=obs[t]["q"][:5],
                             ref=obs[t+5]["ref"][:5],q=obs[t+5]["q"][:5],cmd=obs[t+5]["u"][:5],
                             future=path[5:10],n=min(5,stop-t-5)))
    return {k:np.array([v[k] for v in rows]) for k in rows[0]}


def posterior(x,y,z,k,late,tree):
    # Conditional covariance in a local Gaussian over the context, motion and
    # later public packet. The first conditioning is the TT629 local affine solve.
    d,ix = tree.query(k,k=80)
    w = 1./np.maximum(d,.12)**2
    w /= w.sum()
    b = np.column_stack([x[ix],y[ix],z[ix]])
    m = w@b
    cov = ((b-m).T*w)@(b-m)
    a = len(k)
    gain = np.linalg.solve(cov[:a,:a]+NOISE*np.eye(a),cov[:a,a:]).T
    mu = m[a:]+gain@(k-m[:a])
    post = cov[a:,a:]-gain@cov[:a,a:]
    n = y.shape[1]
    values = [mu[:n]]
    for size in (6,len(late)):
        sel = slice(n,n+size)
        adjustment = np.linalg.solve(post[sel,sel]+NOISE*np.eye(size),late[:size]-mu[sel])
        values.append(mu[:n]+post[:n,sel]@adjustment)
    return values


def evaluate():
    p = check()
    start = process_time()
    data = load(p)
    stride,lo,hi = [np.array(x)[:5] for x in _read(J.A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"]]
    results = []
    for group in sorted(set(data["release"])):
        train = data["release"]!=group
        x,z = data["k"][train],data["k2"][train]
        y = (data["future"][train]-data["anchor"][train,None,:]).reshape(len(x),-1)
        first = J.Prior(x,y)
        fresh = J.Prior(z,data["future"][train]-data["q"][train,None,:])
        errors = {r:[] for r in ROLES}
        commands = {r:[] for r in ROLES}
        for i in np.flatnonzero(~train):
            k,late = data["k"][i],data["k2"][i]
            pre,ball,body = posterior(x,y,z,k,late,first.tree)
            np.testing.assert_allclose(pre,first.predict(k),rtol=0.,atol=1e-10)
            predictions = dict(committed=pre,ball=ball,body=body,fresh=fresh.predict(late))
            for name,v in predictions.items():
                anchor = data["q"][i] if name=="fresh" else data["anchor"][i]
                n = data["n"][i]
                path = v.reshape(5,5)[:n]+anchor
                errors[name].append(float(np.mean(((path-data["future"][i,:n])/stride)**2)))
                cmd = np.clip((np.clip(path[0],lo,hi)-data["ref"][i])/stride,-.8,.8)
                commands[name].append(float(np.mean(abs(cmd-data["cmd"][i]))))
        assert errors["fresh"]
        results.append(dict(id=int(group),n=len(errors["fresh"]),roles={name:dict(
            rmse=float(np.sqrt(np.mean(errors[name]))),mae=float(np.mean(commands[name]))) for name in ROLES}))
    assert len(results)==12
    stats = {name:{key:float(np.mean([v["roles"][name][key] for v in results])) for key in ("rmse","mae")} for name in ROLES}
    advanced = []
    for name in ("ball","body"):
        d = stats[name]
        d["wins"] = sum(v["roles"][name]["rmse"]<v["roles"]["fresh"]["rmse"] for v in results)
        if (d["wins"]>=8 and d["rmse"]<=.9*stats["committed"]["rmse"] and d["rmse"]<stats["fresh"]["rmse"]
              and d["mae"]<=stats["fresh"]["mae"]):
            advanced.append(name)
    out = dict(n=len(data["release"]),stats=stats,advanced=advanced,cpu=process_time()-start)
    print(out)
    _write(ROOT/"summary.json",dict(out,protocol=_hash(PLAN),results=results))


if __name__=="__main__":
    if not PLAN.exists():
        design()
    evaluate()
