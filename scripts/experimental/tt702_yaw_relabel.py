"""Rotate demonstrations about the observed base, relabeling the attained far-side position."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt660_flight_transfer as L, tt686_continual_repair as B
from .tt4_transfer_trial import _read,_write,_hash

T,D,F = B.T,B.D,B.F
ROOT = Path("artifacts/tt702_yaw_relabel")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"bank.npz"
CAL = Path("artifacts/tt413_skill_transport/optical-yaw.json")
ANGLES = np.array([0.,-.10,.10,-.20,.20])
ROLES = ("original","keys","rotation","goal_only","rotation_goal")
WIDTH = .45


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    games = T.check()["games"]
    paths = [Path(__file__),Path(B.__file__),Path(L.__file__),T.PLAN,T.MODEL,L.PLAN,CAL,F.F.CPP,
             D.T.PLAN,F.PLAN,*[Path(g["file"]) for g in games]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Apply the measured TT413 yaw transform jointly to public ball position, velocity, "
        "base angle and integrated reference. Add K[:,0] times the yaw increment to each donor drive "
        "to preserve its rates on the transformed posture. Five yaw angles including zero. Keep just "
        "the nearest copy of each demonstration and fit the usual TT655 local affine map on 80 unique "
        "donors. Compare original, rotated sights with unchanged drive, rotated with changed drive, "
        "and two extra controls using signed optically achieved far width as task input scaled by "
        "0.45 m. Rotate this width along with each sight, query the centerline. Use only training "
        "demonstrations with visible outgoing position for the two goal fits. TT568 actual inputs and "
        "body unchanged. All grades nominal.",
        gate="Require rotation to exceed original and keys alone, >=140/148 legal, >=47/51 oblique, "
        "<=3 losses and >=83 setups. Rotation_goal must additionally beat goal_only. Only if passing "
        "take the better such role to TT571, requiring >=6 net gains, <=3 losses, >=108 setups and "
        "beating controls again. No native or online claims."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return T.check()


def rotate(x,phi,pivot):
    c,s = np.cos(phi),np.sin(phi)
    return (x-pivot)@np.array([[c,s],[-s,c]])+pivot


def augment(x,far,y,gain,cal):
    p = np.array(cal["pivot"][:2])
    keys,goal,drive = [],[],[]
    for angle in ANGLES:
        v = x.copy()
        v[:,:2] = rotate(x[:,:2],angle,p)
        v[:,3:5] = rotate(x[:,3:5],angle,0.)
        keys.append((v-L.CENTER)/L.SCALE)
        goal.append(rotate(far,angle,p)[:,0]/WIDTH)
        drive.append(y+angle/cal["radians_per_encoder_rad"]*gain[:,0])
    return np.stack(keys,1),np.stack(goal,1),np.stack(drive,1)


def attained(history,t):
    last = [np.nan,np.nan]
    for a in history[t:t+90]:
        x = a["x"]
        if x is None:
            continue
        if x[4]>.85 and x[1]>0.:
            last = x[:2]
        if np.isfinite(last[0]) and x[4]<-.85:
            break
    return last


def fit():
    plan = check()
    start = process_time()
    far,keys = [],[]
    for g in plan["games"]:
        for obs,t,j,k,path in D.E.T.examples(g):
            far.append(attained(obs,t))
            keys.append(k[:6])
    with np.load(T.MODEL) as z:
        np.testing.assert_array_equal(keys,z["x"][:,:6])
        x = np.array(keys)*L.SCALE+L.CENTER
        k,g,y = augment(x,np.array(far),z["values"][:,2],z["gain"],_read(CAL)["selected"])
    np.testing.assert_allclose(k[:,0],keys,rtol=0.,atol=1.e-12)
    np.savez_compressed(MODEL,k=k,g=g,y=y)
    _write(ROOT/"fit.json",dict(visible=int(np.isfinite(g[:,0]).sum()),cpu=process_time()-start,
                                model=_hash(MODEL),protocol=_hash(PLAN)))


def nearest(k,query):
    dist = np.linalg.norm(k-query,axis=2)
    a,b = L.aligned(np.where(np.isfinite(dist),dist,np.inf))
    a,b = a[:80],b[:80]
    assert len(set(a))==80 and np.isfinite(dist[a,b]).all()
    return a,b,float(dist[a[0],b[0]])


def read(bank,query):
    k,g,y = bank
    a,b,d = nearest(k,query)
    a0,b0,d0 = nearest(k[:,:1],query)
    kg = np.concatenate([k,g[:,:,None]],axis=2)
    qg = np.r_[query,0.]
    c0,e0,_ = nearest(kg[:,:1],qg)
    c,e,_ = nearest(kg,qg)
    return np.stack([L.affine(k[a0,b0],query,y[a0,b0]),L.affine(k[a,b],query,y[a,0]),
                     L.affine(k[a,b],query,y[a,b]),L.affine(kg[c0,e0],qg,y[c0,e0]),
                     L.affine(kg[c,e],qg,y[c,e])]),[d0,d]


def report(mode,grades,dist,wing):
    ok = grades[:,:,1].astype(bool)
    n = ok.sum(0)
    lost = (~ok&ok[:,:1]).sum(0)
    high = (grades[:,:,2]>=1.).sum(0)
    wide = ok[wing].sum(0)
    if mode=="practice":
        assert (n[0],wide[0],high[0])==(133,43,83)
        passed = [i for i in (2,4) if n[i]>=140 and n[i]>n[1] and wide[i]>=47 and lost[i]<=3
                  and high[i]>=83 and (i==2 or n[i]>n[3])]
    else:
        i = _read(ROOT/"practice.json")["winner"]
        passed = [i] if n[i]>=n[0]+6 and n[i]>n[1] and lost[i]<=3 and high[i]>=108 and (i==2 or n[i]>n[3]) else []
    return dict(roles=ROLES,legal=n.tolist(),lost=lost.tolist(),high=high.tolist(),wide=wide.tolist(),
                median=np.median(dist,axis=0).tolist(),oblique=np.median(dist[wing],axis=0).tolist(),
                winner=max(passed,key=lambda i:(n[i],high[i])) if passed else None)


def run(mode):
    check()
    assert mode in ("practice","transfer")
    if mode=="transfer":
        assert _read(ROOT/"practice.json")["winner"] is not None
    meta = _read(ROOT/"fit.json")
    assert meta["model"]==_hash(MODEL) and meta["protocol"]==_hash(PLAN)
    with np.load(MODEL) as f:
        bank = f["k"],f["g"],f["y"]
    actor,stride = T.Policy(),D.prior.limits()[0]
    samples = list(D.prior.records(mode))
    grades,dist,wing = [],[],[]
    F.F.compiled()
    with D.E.grade_environment() as g:
        start = process_time()
        for row in samples:
            x,body = B.prepare(g,row)
            k = D.packet(row)[0][:6]
            drives,d = read(bank,k)
            np.testing.assert_allclose(drives[0].ravel(),actor.opt.predict(k)[-50:],atol=1.e-10,rtol=0.)
            grades.append(B.grade(g,actor,body,stride,drives))
            dist.append(d)
            wing.append(abs(x[3])>.5)
        cpu = process_time()-start
    result = dict(report(mode,np.stack(grades),np.array(dist),np.array(wing)),cpu=cpu)
    print(result)
    _write(ROOT/(mode+".json"),dict(result,model=_hash(MODEL),protocol=_hash(PLAN),grades=np.stack(grades).tolist()))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        run(sys.argv[1])
