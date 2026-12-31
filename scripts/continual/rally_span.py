"""CL1967. Physical variation audit against the recorded source of launches."""
from pathlib import Path
import sys
import json
import numpy as np
from . import fresh_effort as prior

ROOT = Path("artifacts/cl1967_rally_span")
PUBLIC = Path("/workspace/.cache/tt-data/deepmind-54cf18e-rallies.json")
HASH = "300f4bf19556dd8eb69663f46de7f642008048b746321cc98754150a4e0e1237"
KEYS = ("speed","spin","lateral","vertical","elevation","side_angle","baseline",
        "width","height","top_axis","vertical_spin")
FIELDS = [prefix+axis for prefix in ("pos_","vel_","w_vel_") for axis in "xyz"]
PROBS = (0,5,10,25,50,75,90,95,100)


def measure(x):
    norm = np.linalg.norm
    p,v,w = np.split(np.asarray(x),3,axis=1)
    angle = lambda a,b: np.degrees(np.arctan2(a,b))
    side = abs(v[:,0])
    return np.stack((norm(v,axis=1),norm(w,axis=1),side,v[:,2],
                     angle(v[:,2],norm(v[:,:2],axis=1)),angle(side,abs(v[:,1])),
                     abs(p[:,1]),abs(p[:,0]),p[:,2],abs(w[:,0]),abs(w[:,2])),axis=1)


def separation(game):
    first,subsequent,arm = [],[],[]
    for p in game["points"]:
        seq = [e for e in p["events"] if e["kind"]=="separation" and
               e["collider"] in ("rival_racket","learner_racket")]
        j = 0
        for event in seq:
            if event["collider"]=="learner_racket":
                group = arm
            else:
                group = first if j==0 else subsequent
                j += 1
            x = event["ball"]+event["velocity"]+event["spin"]
            x[2] -= .76
            group.append(x)
        assert j==p["offers"]
    return first,subsequent,arm


def summarize(m):
    table = np.percentile(m,PROBS,axis=0)
    return dict(n=len(m),values=dict(zip(KEYS,table.T.tolist(),strict=True)))


def coverage(real,sim):
    """Reported fractions are empirical comparisons, not measures of arm reach."""
    lo,hi = sim.min(0),sim.max(0)
    short,far = (real<lo).mean(0),(real>hi).mean(0)
    # Fixed tolerances for three coordinates. Also match count to a random public subset.
    def covered(left,right):
        error = np.abs(left[:,:3,None]-right.T[None,:3,:])
        near = (error<=np.array([.5,12.,.35])[None,:,None]).all(axis=1)
        return float(near.any(axis=1).mean())
    rng = np.random.default_rng(196701)
    sample = rng.permutation(len(real))
    split = sample[:len(sim)]
    test = real[sample[len(sim):]]
    return dict(below=dict(zip(KEYS,short.tolist(),strict=True)),above=dict(zip(KEYS,far.tolist(),strict=True)),
                sample=len(sim),test=len(test),matched=covered(test,sim),control=covered(test,real[split]))


def audit(path=PUBLIC):
    if prior.digest(path)!=HASH:
        raise ValueError("incorrect public source")
    raw = json.loads(Path(path).read_bytes())
    lookup = {row["id"]:row for row in raw}
    assert len(lookup)==len(raw)==13088
    x = np.array([[row[k] for k in FIELDS] for row in raw])
    source = dict(all=measure(x),incoming=measure(x[x[:,4]<0]),outgoing=measure(x[x[:,4]>0]))
    files = [prior.path("original",i) for i in range(24)]
    groups = {"first":[],"later":[],"arm":[]}
    launches=[]
    for file in files:
        g = prior.read(file)["game"]
        prior.audit.judge(g)
        for p in g["points"]:
            row = p["shot"]
            original = lookup[row["id"]]
            # Opening launches start on the learner side, so turn the recording
            # half a rotation about the vertical if it originated on the far side.
            rotation = [-1.,-1.,1.]*3 if original["vel_y"]<0 else [1.]*9
            np.testing.assert_array_equal([row[k] for k in FIELDS],
                                    np.array([original[k] for k in FIELDS])*rotation)
            launches.append(row["id"])
        a,b,c = separation(g)
        groups["first"].extend(a)
        groups["later"].extend(b)
        groups["arm"].extend(c)
    sim = {k:measure(g) for k,g in groups.items()}
    assert len(sim["first"])==24 and len(sim["later"])==130
    tables = {k:summarize(y) for k,y in {**source,**sim}.items()}
    pairs = {k:coverage(source["outgoing" if k=="arm" else "incoming"],y) for k,y in sim.items()}
    files += [Path(__file__),ROOT/"PROTOCOL.md",Path(prior.__file__),Path(prior.audit.__file__)]
    return dict(tables=tables,coverage=pairs,percentiles=PROBS,launches=len(launches),unique=len(set(launches)),
                public_sha256=HASH,pins=prior.pins(files))


if __name__=="__main__":
    result = audit(*sys.argv[1:])
    result["cpu"] = prior.cpu()
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")
    for k,r in result["tables"].items():
        print(k,r["n"],np.round([x[4] for x in r["values"].values()],2))
    print(result["coverage"]["later"])
