"""Preassigned TT302 optical forecast check. Never advances the game simulation."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt302_original_stereo_replay as optical
from .tt29_rally_physics import BladeIK
from .tt31_ready import centered
from .tt37_opponent import arena
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt305_weak_choice_calibration')
PLAN = ROOT/'protocol.json'
DT = 1/60
SIMPLE = np.array([1.84189, .23353])  # TT231 own-only prediction, frozen.
SCALES = np.array([1., 1., 1.])


def split(release):
    return 'held' if int(sha256(f'305021226/{release}'.encode()).hexdigest(), 16) % 3 == 0 else 'train'


def seal():
    if PLAN.exists():
        spec = _read(PLAN)
        if any(_hash(Path(k)) != v for k, v in spec['hashes'].items()):
            raise ValueError('A fixed archive or prediction implementation changed')
        return spec
    docket = _read(optical.PLAN)
    rows = [dict(**c, split=split(c['id']), receipt=str(optical.ROOT/(optical.key(c)+'.json.gz')))
            for c in docket['roster'] if c['source'].endswith('-live')]
    if len(rows) != 29 or len({r['id'] for r in rows}) != 29:
        raise ValueError('Changed original optical roster')
    files = [Path(__file__), optical.PLAN, Path(optical.__file__),
             *optical.SOURCES.values(), *(Path(r['receipt']) for r in rows)]
    spec = dict(schema='tt305-held-contact-slip-v1', rows=rows,
                hashes={str(p): _hash(p) for p in files},
                split='Fixed hash of original release identifier only, about 1/3 held. All public causal inward gates from 29 archived ordinary courses. No paid/fault/nominal or spatial filter; omit known two-root counterfactuals from learning.',
                context='TT302 precontact RGB fit and encoder-derived achieved geometry. Last two q samples available strictly before public inferred cut. Gate, cut, incoming arc and outgoing echo from RGB and own encoders only. Attained contact phase is an offline diagnostic, never supplied to a live choice. No game step or synthetic reward.',
                fitting='Ridge bounded normal/tangent impulse coefficients, with only radial gap and tangential slip magnitudes as contextual predictors. Balance by release. Fair baselines identical training using a constant pair, and independent TT231 frozen own-only normal/tangent pair. No optimization of model or threshold on held.',
                gate='At least 8 train and 6 held releases with jointly observed signed input and outcome, at least 2 native audited optical touched faults per partition. Held release-weighted vector MAE at least 10% better than both constants, no increase in p90, and no increase in either backward-sign or lateral-direction errors for absolute outbound component >= .25 m/s. A fit at attained contact cannot rank an alternative until alternative consequences actually vary; if unsupported offer a separate randomized eligible-slate practice, no held physical claims.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, spec)
    return spec


def components(receipt, observation, ik):
    """Return only public components at an optically inferred event."""
    t = observation['time_s']
    x = np.asarray([[row['tick']*DT, *row['point']]
                    for row in receipt['stereo_exposures']
                    if row['tick'] in observation['before_ticks']], float)
    if len(x) < 3:
        return None
    u = x[:, 0]-x[-1, 0]
    echo = optical.prior_echo
    acc = echo.acceleration(echo.velocity(x[:, 0], x[:, 1:]))
    p, v = echo.linear(u, x[:, 1:]-.5*u[:, None]**2*acc)
    at = t-x[-1, 0]
    ball = p+at*v+.5*at*at*acc
    incoming = np.asarray(observation['incoming'])
    k = int(np.ceil(t/DT))-1
    enc = receipt['encoder_blade']
    if k < 1 or k >= len(enc) or not (enc[k][0]*DT < t+1e-12):
        return None
    q = np.array(enc[k][1:6]); rate = (q-np.array(enc[k-1][1:6]))/DT
    c, n, jac, _ = ik.pose(q+rate*(t-k*DT), jacobian=True)
    wrist_omega = ik.angular[:, ik.dofs]@rate
    dist = ball-c
    tangent = dist-n*np.dot(dist, n)
    radius = float(np.linalg.norm(tangent))
    if np.linalg.norm(dist) > .145:
        return None
    surface = jac@rate+np.cross(wrist_omega, tangent)
    rel = incoming-surface
    normal = np.dot(rel, n)*n
    tangent_v = rel-normal
    context = [float(np.clip((radius-.045)/.043, -1.1, 2.)),
               float(np.clip((np.linalg.norm(tangent_v)-1.2)/1.6, -1., 2.))]
    return dict(context=context, radius_m=radius, incoming=incoming.tolist(),
                normal=normal.tolist(), tangent=tangent_v.tolist(), outgoing=observation['outbound'],
                image_time_s=t, encoder_tick=k, label_available_s=observation['available_s'])


def sample(ik, spec):
    docs = {k: _read(p) for k, p in optical.SOURCES.items() if k.endswith('-live')}
    data=[]
    census = Counter()
    for run in spec['rows']:
        r = _read(Path(run['receipt']))
        if r['source']['id'] != run['id'] or r['exact_original_search_outputs'] != r['original_search_clocks']:
            raise ValueError('Optical provenance or public parity mismatch')
        source = docs[run['source']]['rows'][run['i']]
        for episode in optical.classify(r):
            obs = episode['observer']
            census[f'{run["split"]}/{obs["kind"]}'] += 1
            if obs['kind'] != 'observed_deflection':
                continue
            got = components(r, obs, ik)
            if got is None:
                census[f'{run["split"]}/insufficient_own_geometry'] += 1
                continue
            # Mechanical truth is attached as a post-fit grading field only.
            grades = []
            for m in source['placements']['delivered']:
                c = m['near_contact']
                if c is not None and abs(c['time']-obs['time_s']) < .05:
                    grades.append(bool(m['near_landed']))
            data.append(dict(**got, release=run['id'], split=run['split'], gate=episode['gate'],
                             evaluation_paid=grades[0] if len(grades)==1 else None))
    return data, dict(census)


def rowscale(data):
    seen=Counter(r['release'] for r in data)
    return np.asarray([1/seen[r['release']] for r in data])


def features(r, design):
    basis = np.r_[1.,r['context']] if design == 'conditioned' else np.ones(1)
    return -np.stack((r['normal'], r['tangent']), axis=1)[:, :, None]*basis[None, None, :]


def parameters(data, design):
    x = np.asarray([features(r, design) for r in data]); k=x.shape[-1]
    y = np.asarray([np.subtract(r['outgoing'],r['incoming'])/SCALES for r in data])
    w = np.sqrt(rowscale(data))[:, None, None, None]
    z = np.r_[np.eye(k)[0]*SIMPLE[0],np.eye(k)[0]*SIMPLE[1]]
    regular = np.diag(np.tile(np.r_[.70, np.full(k-1, 3.4)],2))
    flat = (w*x/SCALES[None,:,None,None]).reshape(-1,2*k)
    target=(y*w[:,0,:,0]).reshape(-1)
    return np.linalg.lstsq(np.vstack((flat, regular)), np.r_[target,regular@z],rcond=None)[0].reshape(2,k)


def guess(r, coeff):
    b = np.r_[1.,r['context']] if coeff.shape[1]==3 else np.ones(1)
    a = np.clip(coeff@b,[.45,0.],[2.9,.92])
    return np.asarray(r['incoming'])-a[0]*np.asarray(r['normal'])-a[1]*np.asarray(r['tangent'])


def metrics(data, coeff):
    p=np.asarray([guess(r,coeff) for r in data]); y=np.asarray([r['outgoing'] for r in data]); w=rowscale(data)
    e=np.linalg.norm(p-y,axis=1)
    by={}
    for tag in (True,False,None):
        selected=[i for i,r in enumerate(data) if r['evaluation_paid'] is tag]
        by[str(tag)]=dict(n=len(selected),releases=len({data[i]['release'] for i in selected}),
                          mean_mps=None if not selected else float(np.mean(e[selected])))
    return dict(n=len(p), releases=len(set(r['release'] for r in data)),
                mean_mps=float(np.average(e,weights=w)),p90_mps=float(np.percentile(e,90)),
                axis_mae=np.average(np.abs(p-y),axis=0,weights=w).tolist(),
                signed_wrong_xy=np.sum((np.sign(p[:,:2])!=np.sign(y[:,:2]))&(np.abs(y[:,:2])>=.25),axis=0).tolist(),
                audit=by)


def evaluate():
    spec=seal(); ready=_read(optical.SOURCES['tt287-live'])['ready']
    with centered(ready),closing(arena()) as a:
        data,census=sample(BladeIK(a),spec)
    train=[r for r in data if r['split']=='train']; held=[r for r in data if r['split']=='held']
    coeff={'own231':SIMPLE[:,None], **{k:parameters(train,k) for k in ('constant','conditioned')}}
    result={side:{name:metrics(d,c) for name,c in coeff.items()} for side,d in (('train',train),('held',held))}
    got=result['held']['conditioned']; support=(result['train']['conditioned']['releases']>=8 and got['releases']>=6
              and min(got['audit']['False']['n'],result['train']['conditioned']['audit']['False']['n'])>=2)
    advance=support and all(got['mean_mps']<=.90*v['mean_mps'] and got['p90_mps']<=v['p90_mps']
          and all(a<=b for a,b in zip(got['signed_wrong_xy'],v['signed_wrong_xy'],strict=True))
          for k,v in result['held'].items() if k!='conditioned')
    _write(ROOT/'public-fit-results.json',dict(plan_sha256=_hash(PLAN),archive_census=census,results=result,
            coefficients={k:v.tolist() for k,v in coeff.items()},support=support,passes=advance,eligible_action_proof=False,
            limitation='One observed action per contact. No alternative motor consequence or estimated native control change.' ))
    _write(ROOT/'optical-fit-receipts.json.gz',dict(plan_sha256=_hash(PLAN),rows=data))
    return result,advance


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('step',choices=('seal','check'));a=p.parse_args()
    if a.step=='seal':
        d=seal();print(Counter(r['split'] for r in d['rows']),flush=True)
    else:
        print(evaluate(),flush=True)
