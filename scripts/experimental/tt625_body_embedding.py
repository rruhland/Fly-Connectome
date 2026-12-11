"""Learn a direct five-command motor representation from public encoder transitions.

The body readout is trained separately from the reward labels. No simulation,
trajectory search or teacher is required to encode a movement.
"""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt624_demonstration_value as X, tt624_report as audit
from . import tt395_optical_board as board, tt602_motion as motion
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt625_body_embedding")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"body.npz"
SOURCES = Path("artifacts/tt503_factored_servo/protocol.json")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = X.check()
    sources = [Path(f) for f in _read(SOURCES)["demos"]]
    files = [Path(__file__),Path(audit.__file__),Path(board.__file__),motion.BODY,SOURCES,
             X.PLAN,X.ROOT/"summary.json",*sources,*sorted(X.ROOT.glob("train-*.json"))]
    out = dict(sources=list(map(str,sources)),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               prior=[c["id"] for c in p["cases"]],
               hypothesis="A general learned body response can express current action differences in terms of "
                          "their effect on a tool. Encode five upcoming reference commands with a direct affine map "
                          "from pre-contact command/measurement history to encoder displacement and terminal rate. "
                          "Fit on prior TT476 public movements. Separately regress visible ball change. Use the "
                          "stereo-calibrated body map to encode relative speed, position and face at +5. "
                          "Same TT624 folds, regressor, reward and candidates. No physics or new training labels.",
               gate="Require at least 40/55 nominal legal (equal to previous value fit), >=4 more than shuffled, "
                    ">=65% parent-averaged pair ordering and at least 5 percentage points over TT624. "
                    "Otherwise stop this embedding. This is development on known nominal labels.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    X.check()
    return p


def body_input(q,prev,ref,targets):
    n = len(targets)
    # Project requested positions onto feasible command-space displacement using
    # the actual rate rail. This is command clipping only, with no body rollout.
    u = np.broadcast_to(ref[:5],(n,5))
    steps = []
    for r in targets.transpose(1,0,2):
        v = np.clip(r-u,-LIMIT,LIMIT)
        steps.append(v)
        u = u+v
    return np.column_stack([np.tile(np.r_[q[:5],q[:5]-prev[:5],ref[:5]-q[:5]],(n,1)),*steps])


def limit():
    return .8*np.asarray(_read(X.A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"][0])[:5]


LIMIT = limit()


def affine(x,y):
    mu = x.mean(0)
    scale = np.maximum(x.std(0),1e-6)
    z = np.column_stack([np.ones(len(x)),(x-mu)/scale])
    beta = np.linalg.solve(z.T@z+.001*len(z)*np.eye(z.shape[1]),z.T@y)
    return np.vstack([beta[0]-mu/scale@beta[1:],beta[1:]/scale[:,None]])


def fit(p):
    start = process_time()
    data = []
    for f in p["sources"]:
        src = _read(Path(f))
        assert src["id"] not in p["prior"]
        r = src["record"]
        obs = r["public_demonstration"]
        for d in r["placements"]["delivered"]:
            if not d["near_contact"] or not d["far_contact"]:
                continue
            stop = d["near_contact"]["step"]
            for t in range(max(stop-14,d["far_contact"]["step"],1),stop-5):
                first,last = obs[t],obs[t+5]
                if first["x"] is None or last["x"] is None or first["x"][4]>=-.85 or last["x"][4]>=-.85:
                    continue
                x = np.array(first["x"])
                q = np.array(first["q"])
                marks = np.array([v["ref"][:5] for v in obs[t+1:t+6]])
                inp = body_input(q,np.array(obs[t-1]["q"]),np.array(first["ref"]),marks[None])[0]
                end = np.array(last["q"])
                out = np.r_[end[:5]-q[:5],end[:5]-np.array(obs[t+4]["q"][:5])]
                data.append((inp,out,x,np.array(last["x"])-x))
    a,b,c,d = [np.asarray(v) for v in zip(*data)]
    np.savez(MODEL,body=affine(a,b),ball=affine(c,d),n=len(data),limit=LIMIT)
    print(len(data),round(process_time()-start,2),flush=True)


def features(bank,ids,x,q,ref,prev,weights,mapper):
    targets = np.array([bank.ref[[ids[k] for k in group]].mean(0) for group in X.GROUPS])
    z = body_input(q,prev,ref,targets)
    y = weights["body"][0]+z@weights["body"][1:]
    end = q[:5]+y[:,:5]
    p,before = np.split(mapper.predict(np.vstack([end,end-y[:,5:]])),2)
    face = p[:,3:]*np.sign(p[:,4:5])
    turn = (face-before[:,3:]*np.sign(before[:,4:5]))*60
    rate = (p[:,:3]-before[:,:3])*60
    ball = x+np.r_[1.,x]@weights["ball"]
    rel = ball[:3]-p[:,:3]
    gap = (rel*face).sum(1)
    off = rel-gap[:,None]*face
    speed = ((rate-ball[3:])*face-rel*turn).sum(1)
    impulse = speed[:,None]*face
    return np.column_stack([rel,off,np.linalg.norm(off,axis=1),gap,face,rate,turn,speed,
                            impulse,impulse+ball[3:],rate-ball[3:],y])


if __name__=="__main__":
    if not PLAN.exists():
        design()
    fit(check())
