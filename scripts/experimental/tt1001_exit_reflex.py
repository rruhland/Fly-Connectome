"""Fit continuous joint effects in calibrated physical units and issue one edit.

Training uses TT1000 teacher outcomes. At prediction, no outcome or native state
is passed to the response. One direct drive supplies the contact estimate.
"""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1000_velocity_practice as B, tt969_mixed_offset as V
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1001_exit_reflex')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'reflex.npz'
NAMES = ('original', 'learned', 'geometry', 'reverse')


def anticipate(p):
    t = p['z'][0]
    x = np.array(p['x'])
    z = np.array(p['z'])
    pos = x[:3]+x[3:]*t - [0.,0.,4.905*t*t]
    # The provisional response is displacement on the face plus exit velocity.
    rel = np.array(p['rel'])
    nominal = np.r_[rel[[0,2]],z[18:21]]
    joint = B.SCALE[:,None]*p['effect']
    f = np.r_[1., (t-.10)/.04, (pos-[0.,-1.55,1.05])/[.25,.10,.08],
              rel[[0,2]]/.04, (z[5:8]-[0.,.93,.35])/[.12,.10,.16],
              z[8:11]/3.,(z[11:14]-[0.,.85,.8])/.6,
              (z[14:17]-[0.,-3.6,-.25])/[.65,.65,.9],
              (nominal[2:]-[0.,4.,2.9])/[.75,.8,.8]]
    return np.clip(f,-3.,3.), nominal, joint, pos


def observed(r):
    a = np.array(r['approach'])
    response = np.array(r['feedback'])
    rel, axis = a[:,1:4]-a[:,4:7], a[:,7:10]
    off = rel - np.sum(rel*axis,axis=1,keepdims=True)*axis
    usable = (response[:,1] > 0) & (response[:,8] < .082)
    return np.c_[off[:,[0,2]],response[:,2:5]], usable


def ridge(x, y, reg):
    return np.linalg.solve(x.T@x + np.diag(reg),x.T@y)


def fit(rows):
    absolute, slope = [], []
    for r in rows:
        f, nominal, joint, _ = anticipate(r['packet'])
        a, valid = observed(r)
        if valid.sum()<3:
            continue
        # Pair-average so perturbation directions cancel to first order.
        # Clip residuals to avoid fitting the discontinuity on edge hits.
        delta = a[valid] - nominal - np.array(r['coeff'])[valid] @ joint.T
        absolute.append((f,np.clip(np.median(delta,axis=0),
                                   [-.025,-.025,-1.,-1.,-1.],[.025,.025,1.,1.,1.])))
        for j in range(5):
            if valid[j+1] and valid[j+6]:
                obs = (a[j+1]-a[j+6])*.5/B.SCALE
                pred = joint[:,j]/B.SCALE
                slope.append((np.r_[pred,np.eye(5)[j]],
                              np.clip(obs-pred,-.65,.65)))
    x,y = map(np.array,zip(*absolute))
    bias = ridge(x,y,np.r_[1.,np.full(x.shape[1]-1,18.)])
    x,y = map(np.array,zip(*slope))
    response = ridge(x,y,np.full(10,18.))
    return bias,response


def target(p, models):
    f,y,j,pos = anticipate(p)
    if models is not None:
        b,c = models
        y += f@b
        j += B.SCALE[:,None]*(np.vstack((j/B.SCALE[:,None],np.eye(5))).T @ c).T
    # Compensate the mean separation delay and approximate drag over one flight.
    pos = pos + [.0,.03,.015]
    v = y[2:]
    root = np.sqrt(max(.01,v[2]**2+19.62*(pos[2]-.78)))
    t = (v[2]+root)/9.81
    denom = 1.+.08*max(0.,v[1])*t
    travel = t/denom
    landing = pos[:2]+travel*v[:2]
    dtravel = np.array([0.,-.08*t*t,t/root])/denom**2
    flight = (np.eye(2,3)*travel + np.outer(v[:2], dtravel))@j[2:]
    radius = np.linalg.norm(y[:2])
    # Move toward an interior flight and strike. Avoid touching central responses.
    alert = radius>.068 or abs(landing[0])>.45 or not .32<=landing[1]<=1.12
    note = dict(pred=y.tolist(), landing=landing.tolist(), radius=float(radius), change=bool(alert))
    if not alert:
        return np.zeros(5), note
    radial = y[:2]/max(.002,radius)
    dxy = np.clip(landing,[-.25,.64],[.25,.85])-landing
    rhs = np.r_[min(0.,.047-radius)/.016, dxy/[.30,.27], np.zeros(3)]
    op = np.vstack([radial@j[:2]/.016, flight/np.array([.30,.27])[:,None], j[2:]/1.2])
    coeff = np.linalg.solve(op.T@op+.26**2*np.eye(5),op.T@rhs)
    edit = np.einsum('i,ijk->jk',coeff,p['basis'])
    coeff /= max(1.,np.max(np.abs(edit))/.64,np.linalg.norm(coeff)/2.65)
    return coeff,note


def proposals(models):
    def make(p):
        learned,n = target(p,models)
        physical,w = target(p,None)
        return np.stack([np.zeros(5),learned,physical,-learned]),[n,w]
    return make


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(B.ROOT/'summary.json')
    assert s['advance']
    train,record = B.read()
    assert s['files']==record['files']
    files = [Path(__file__),Path(B.__file__),B.PLAN,B.ROOT/'summary.json',
             V.PLAN,V.ROOT/'prior.json']
    ids = {pt['card']['id'] for f in _read(B.PLAN)['games'] for pt in _read(Path(f))['points']}
    games = []
    for i,h in enumerate(_read(files[-1])['files']):
        f = V.ROOT/f'prior-{i:02}.json.gz'
        assert h==_hash(f)
        assert all(pt['card']['id'] not in ids for pt in _read(f)['points'])
        games.append(str(f))
    bias, response = fit(train)
    np.savez_compressed(MODEL,bias=bias,response=response)
    files += [MODEL] + [Path(f) for f in games] + [B.path(i) for i in range(len(s['files']))]
    pins = _read(B.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(games=games,pins=pins,names=NAMES,
        method='All TT969 prior historical approaches from other launch ids. '
        'Reconstruct the carried TT934 player and use only its public tenth-tick '
        'camera estimate, encoder history and first committed ten-step drive. '
        'Fit the absolute contact offset and exit velocity residual on TT957 '
        'paired perturbations, then calibrate a linear response to the analytic '
        'contact displacement and restitution differential. Closed-form damped '
        'inverse to an interior ballistic range and paddle radius. Compare '
        'with no learned calibration and reversed correction. Isolated teacher '
        'grading. Memory follows the original point, no counterfactual streaks.',
        gate='Require >=98% award agreement, >=4 net gains, <=2 losses, '
        'no lost opening and better than reversed for live testing. '
        'Report geometry-only outcome and ablate learning. No tuning on TT969.'))


def path(i):
    return ROOT/f'game-{i:02}.json.gz'


def run():
    with np.load(MODEL) as f:
        models = f['bias'],f['response']
    B.collect(PLAN,path,proposals(models))
    rows, info = B.read(PLAN,path)
    y = np.array([r['legal'] for r in rows],bool)
    paid = np.array([r['paid'] for r in rows],bool)
    opening = np.array([r['opening'] for r in rows])
    agreement = int(sum(y[:,0]==paid))
    saves = (y & ~paid[:,None]).sum(0)
    losses = (~y & paid[:,None]).sum(0)
    first = (~y & (paid & opening)[:,None]).sum(0)
    valid, pred = [], []
    for r in rows:
        a,ok = observed(r)
        if ok[0]:
            valid.append(a[0])
            pred.append([z['pred'] for z in r['note']])
    mae = np.mean(abs(np.array(pred)-np.array(valid)[:,None]),0)
    ok = agreement>=.98*len(y) and saves[1]-losses[1]>=4 and losses[1]<=2 and first[1]==0 and y[:,1].sum()>y[:,3].sum()
    stats = dict(eligible=len(y),agreement=agreement,original=int(paid.sum()),wins=y.sum(0).tolist(),
                 changes=np.any(np.array([r['coeff'] for r in rows])!=0,axis=2).sum(0).tolist(),
                 saves=saves.tolist(),losses=losses.tolist(),first=first.tolist(),n_velocity=len(valid),
                 mae=mae.tolist(),advance=bool(ok))
    print(stats,info['cpu'])
    _write(ROOT/'summary.json',dict(**info,stats=stats))


if __name__=='__main__':
    globals()[sys.argv[1]]()
