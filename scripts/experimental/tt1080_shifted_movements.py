"""Label alternative ten-beat strokes under a grid of translated arrivals in TT969."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1040_shared_swing as X, tt1000_velocity_practice as B
from . import tt1001_exit_reflex as T
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1080_shifted_movements')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'movements.npz'
F = X.F.F


def games(source):
    # Use only the pre-edit packet from historical public camera/body prefixes.
    return {(f,r['j'],r['k']):r['packet'] for i,f in enumerate(_read(source.PLAN)['games'])
            for r in _read(source.path(i))['rows']}


def files(source):
    return [source.PLAN]+[source.path(i) for i,_ in enumerate(_read(source.PLAN)['games'])]


def featuresources():
    rows = []
    for job in _read(F.PLAN)['jobs']:
        key = job['f'],job['j']
        launch = _read(Path(key[0]))['points'][key[1]]['card']['id']
        for case in job['cases']:
            rows.append(((*key,case['k']),launch))
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(__file__),Path(X.__file__),X.CPP,Path(B.__file__),Path(B.K.__file__),
             X.PLAN,X.ROOT/'summary.json',Path(X.F.__file__),Path(X.B.T.__file__),F.PLAN,
             F.FIXTURE,F.TEST,B.K.O.MAP,Path(B.Y.__file__),*files(T)]
    paths.extend(Path(k[0]) for k,_ in featuresources())
    assert _read(X.ROOT/'summary.json')['advance']
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in paths},
        method='Only TT969 optically unusual +6 cases with a committed ten-beat drive at +10. '
        'TT1001 before edits provides only the public packet and intended action, never '
        'its TT957-fitted model, proposed change or labels. Issue the same first four '
        'feedback commands. Apply zero plus 52 opposite perturbations in the calibrated '
        'displacement and exit-speed basis. Screen 49 arrivals per drive with TT1040 '
        'and record their public-model anticipated strikes separately. Validate every '
        'center drive and 6 off-center wins per case if available in full TT951. '
        'These are synthetic practice examples, not launches or extra real games.',
        gate='Require agreement of all original awards, >=95% teacher agreement and '
        '>=95% precision, plus at least six legal rescues in center TT951 before fitting.'))


def probes():
    rng = np.random.default_rng(1080)
    u = rng.normal(size=(16,5))
    u *= rng.uniform(1.25,2.75,(16,1))/np.linalg.norm(u,axis=1)[:,None]
    a = np.vstack([1.15*np.eye(5),2.35*np.eye(5),u])
    return np.vstack([np.zeros(5),a,-a])


def cap(p,coeff):
    effect = np.einsum('ij,jkl->ikl',coeff,p['basis'])
    return coeff/np.maximum(1.,np.max(abs(effect),axis=(1,2))/.68)[:,None]


def drives(prior,p,coeff):
    d = np.zeros((len(coeff),32,5))
    d[:,:4] = prior[:4]
    d[:,4:14] = np.array(p['drive']) + np.einsum('ij,jkl->ikl',coeff,p['basis'])
    return d


def public_strikes(m,p,d,xy):
    # Predict only from the actor's public state and movement, with the ball
    # shifted by the same amount as the teacher. No teacher trajectory is read.
    s = B.K.T.B.body(p['q'],p['prev'],p['ref'])
    q = B.K.anticipate(np.repeat(s[None],len(d),axis=0),d[:,4:14],m.limits,m.actor.gain,m.motor)
    poses = m.mapper.predict(q.reshape(-1,5)).reshape(len(d),11,6)
    x = np.repeat(np.array(p['x'])[None],len(xy),axis=0)
    x[:,:2] += xy
    z = B.K.strike(np.tile(x,(len(d),1)),np.repeat(poses,len(xy),axis=0))
    return x,z.reshape(len(d),len(xy),-1)


def run():
    cfg = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in cfg['pins'].items())
    start = process_time()
    a = X.F._world(0)
    X.compiled()
    cuts,packets,m = X.F._tt991_cuts(),games(T),B.Y.motor('early')
    with np.load(F.FIXTURE) as f:
        prior,paid = f['prior'],f['legal']
    xy = np.array([(i,j) for i in range(-3,4) for j in range(-3,4)])*.015
    mid = len(xy)//2
    rows,audit = [],[]
    rng = np.random.default_rng(8100)
    with X.F.H.U.Y.course(a),X.F.H.S.C.NEAR.local.partner.enabled([]):
        env = X.F._env(a)
        for i,(key,launch) in enumerate(featuresources()):
            if key not in packets:
                continue
            p = packets[key]
            cut = cuts[i]
            cut.restore(a)
            coeff = cap(p,probes())
            d = drives(prior[i],p,coeff)
            x,z = public_strikes(m,p,d,xy)
            np.testing.assert_allclose(z[0,mid],p['z'],rtol=0.,atol=1e-8)
            screen = X.measure(env,cut.args,d,xy)[:,:,0]>0
            center = X.reference(env,cut.args,d,xy[mid])['legal']
            off = np.argwhere(screen & (np.arange(len(xy))!=mid))
            for j,k in rng.permutation(off)[:6]:
                y = X.reference(env,cut.args,d[j:j+1],xy[k])['legal'][0]
                audit.append([i,j,k,int(y)])
            rows.append(dict(index=i,launch=launch,x=x,z=z,coeff=coeff,
                             screen=screen,center=center,paid=paid[i]))
            print(i,launch,center.sum(),screen.sum(),round(process_time()-start,2),flush=True)
    data = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(DATA,**data,xy=xy,audit=np.array(audit))
    actual = data['center']
    y = data['screen']
    pred = y[:,:,mid]
    offwin = int(np.sum(np.array(audit)[:,-1]))
    checked = actual.size+len(audit)
    agreement = ((pred==actual).sum()+offwin)/checked
    precision = ((pred&actual).sum()+offwin)/(pred.sum()+len(audit))
    same = (actual[:,0]==data['paid'])
    rescues = (~actual[:,0]&actual.any(1))
    s = dict(protocol=_hash(PLAN),data=_hash(DATA),roots=len(rows),
             launches=len(set(data['launch'])),labels=y.size,checked=checked,
             extra_audit=len(audit),offwin=offwin,agreement=float(agreement),
             precision=float(precision),archive_agreement=int(same.sum()),
             center_wins=int(actual.sum()),shifted_wins=int(y.sum()),paid=int(data['paid'].sum()),
             center_rescues=int(rescues.sum()),shift_only=int((~actual.any(1)&y.any((1,2))).sum()),
             advance=bool(same.all() and agreement>=.95 and precision>=.95 and rescues.sum()>=6),
             cpu=process_time()-start)
    _write(ROOT/'summary.json',s)
    print(s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
