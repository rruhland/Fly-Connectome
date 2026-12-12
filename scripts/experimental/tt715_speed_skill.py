"""Learn timed changes of impact speed while penalizing changes to paddle location and angle."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt713_early_offset as P, tt714_repair_fidelity as Q
from .tt4_transfer_trial import _read,_write,_hash

H,M,G,E = P.H,P.M,P.G,Q.E
ROOT = Path('artifacts/tt715_speed_skill')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'pulses.npz'
GRID = np.arange(2,11)
AXES = np.eye(50)
DOSE = .16


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    paths = [Path(__file__),Path(P.__file__),Path(G.__file__),Path(E.F.__file__),E.F.CPP,
             P.R.BANK,P.PLAN,H.PLAN,M.C.O.MAP,M.C.S.MODEL,M.F.MODEL,M.BANK,Q.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method='Independent Sol impulse proposal. From 620 earlier TT678 receipts, teach one '
        'shared change in TT655 feedback drive for each remaining impact time. In TT691 training '
        'only perturb each motor and clock in both directions and estimate a common pulse to raise '
        'predicted forward exit speed by 0.6 m/s while preserving contact offset, normal and time. '
        'At execution round the TT697 forecast time, look up one pulse and add it to the drive. '
        'TT656 nominal test on all 32 TT708 risk receipts and both signs. No native selection or '
        'rehearsal in play. Use actual awards only for later evaluation.',
        gate='Require both signs to keep >=90% of prior contacts, forward separation >0.15 m/s on '
        '>=75% of triples with three departures, median absolute change in contact radius <=5 mm '
        'and >=4 distinct prior modeled faults recovered between the two signs. Otherwise stop. '
        'Require TT714 as well for use as a training label.'))


def check():
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())


def effect(z):
    return np.c_[G.tangent(z)/.005,z[:,5:8]/.025,z[:,0]/.002,z[:,19]/.6]


def solve(a,b):
    # Opposite signs of this one drive change should leave face pose approximately fixed.
    g = np.linalg.solve(a+1.2*np.eye(50),b)
    return g*min(1.,.28/max(1.e-10,np.max(abs(g))))


def readout(model,h):
    x,q,ref = [np.asarray(h[24][k]) for k in ('x','q','ref')]
    prev = np.asarray(h[23]['q'])
    k = M.D.E.T.J.key(x,q,ref,prev)
    return M.F.B.body(q,prev,ref),x,model.actor.opt.predict(k[:6])[-50:]


def projection(model,s,x,d):
    return G.projection(s,x,d,model.actor,model.limits,model.body,model.mapper)


def fit():
    check()
    start = process_time()
    rows = _read(P.R.BANK)['rows']
    with np.load(M.BANK) as z:
        model = M.Model(z)
    times,maps = [],[]
    shifts = DOSE*np.vstack([AXES,-AXES])
    for i in range(0,len(rows),12):
        s,x,d = [np.stack(b) for b in zip(*(readout(model,r['history']) for r in rows[i:i+12]))]
        times.extend(projection(model,s,x,d)[:,0]*60)
        z = projection(model,s.repeat(100,0),x.repeat(100,0),(d[:,None,:]+shifts).reshape(-1,50))
        a = effect(z).reshape(len(s),2,50,-1)
        maps.extend((a[:,0]-a[:,1])/(2*DOSE))
    u = np.stack(maps)
    time = np.array(times)
    pulses = []
    for t in GRID:
        w = np.exp(-.5*((time-t)/.65)**2)
        w /= w.sum()
        a = u.transpose(0,2,1).reshape(-1,50)
        b = a*w.repeat(u.shape[2])[:,None]
        pulses.append(solve(a.T@b,w@u[:,:,-1]))
    np.savez_compressed(MODEL,pulses=np.stack(pulses))
    _write(ROOT/'fit.json',dict(protocol=_hash(PLAN),model=_hash(MODEL),cpu=process_time()-start,
                                practice=len(rows),trials=len(rows)*100))


def stats(ok,fb):
    hit = fb[:,:,1]>0
    common = hit.all(1)
    count = int(sum(common))
    retain = float(count/max(1,hit[:,0].sum()))
    enough = int(sum((fb[:,1,3]-fb[:,2,3]>.15)&common))
    change = abs(fb[common,1:,8]-fb[common,:1,8])
    dist = float(np.median(change)) if count else None
    gain = int(sum(ok.any(1)&~ok[:,0]))
    return dict(legal=ok.sum(0).tolist(),touch=hit.sum(0).tolist(),common=count,retain=retain,
                increased=enough,radius_change=dist,rescued=gain,
                pass_pulse=retain>=.9 and count>0 and enough>=.75*count and dist<=.005 and gain>=4)


def run():
    check()
    hist = H.ROOT/'summary.json'
    src = Q.ROOT/'summary.json'
    assert _read(ROOT/'fit.json')['model']==_hash(MODEL)
    rows,meta = H.collect('practice')
    assert meta['files']==_read(hist)['results']['practice']['files']
    with np.load(M.BANK) as z,np.load(MODEL) as p:
        model = M.Model(z)
        pulses = p['pulses']
    E.F.compiled()
    samples = []
    with E.D.E.grade_environment() as grader:
        start = process_time()
        for r in rows:
            if not r['rim']:
                continue
            h = r['history'][:25]
            s,x,d = readout(model,h)
            t = projection(model,s[None,:],x[None,:],d[None,:])[0,0]*60
            move = pulses[np.argmin(abs(GRID-t))]
            drives = np.stack([d,d+move,d-move]).reshape(3,10,5)
            E.D.T.fast.load_state(grader,h,24)
            _,ok,_,fb = E.F.score(grader,drives,model.actor.gain,np.array(h[24]['q']),
                                    np.array(h[23]['q']),np.array(h[24]['ref']),model.limits[0])
            samples.append(dict(arrival=r['case']['arrival'],time=t,ok=ok.astype(bool).tolist(),fb=fb.tolist()))
    oracle = _read(src)
    prior = dict(zip(oracle['arrivals'],oracle['grades'],strict=True))
    assert len(samples)==32 and all(r['ok'][0]==bool(prior[r['arrival']][0][1]) for r in samples)
    summary = stats(np.array([v['ok'] for v in samples]),np.array([v['fb'] for v in samples]))
    print(summary)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),history=_hash(hist),model=_hash(MODEL),
        fidelity=_hash(src),stats=summary,samples=samples,cpu=process_time()-start,
        advance=summary['pass_pulse'] and oracle['stats']['advance']))


if __name__=='__main__':
    {'design':design,'fit':fit,'run':run}[sys.argv[1]]()
