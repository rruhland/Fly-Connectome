"""Archive-only feasibility test for learning a new impact-space feedback skill."""
import gzip
import hashlib
import json
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np

from . import tt495_contact_corpus as geometry

ROOT = Path('artifacts/tt531_impact_contract')
TEACHER = Path('artifacts/tt476_teacher_capacity/teacher')
PAIRS = Path('artifacts/tt495_signed_contact/public-corpus.json.gz')
SHADOW = Path('artifacts/tt527_shadow_replication')
TILTS = Path('artifacts/tt516_recurring_error/contrasts')


def load(f):
    with gzip.open(f, 'rt') as handle:
        return json.load(handle)


def cue(g, early=-.49):
    # Every value is from the current stereo packet; far strike only locates
    # the recorded receipt, and actual contact clips its future when auditing.
    t, end, rows = g
    return next((v for v in rows if t <= v['t'] < end and v['t'] % 2 == 0
                 and v['x'] is not None and -1.25 < v['x'][1] < early and v['x'][4] < -1.10), None)


def target(p, x):
    # Use a level transverse/forward basis for blade targets. It does not angle
    # sharply with vertical velocity on a single noisy optical frame.
    vx, vy = np.asarray(x)[3:5]
    f = -np.asarray((vx, vy, 0.)) / np.hypot(vx, vy)
    transforms = np.asarray([(f[1], -f[0], 0.), f, (0., 0., 1.)])
    n = transforms @ p['normal']
    yaw, pitch = np.arctan2(n[0], n[1]), np.arctan2(n[2], np.hypot(n[0], n[1]))
    return np.r_[yaw, pitch, transforms @ p['body_speed']]


def receipts(path, g, domain, release, source):
    pub = g['public_demonstration']
    D = g['placements']['delivered']
    if not pub:
        return []
    results = []
    for i, d in enumerate(D):
        start = d['far_contact']['time'] * 60
        end = D[i+1]['far_contact']['time'] * 60 if i+1 < len(D) else len(pub)
        contact = d['near_contact']
        ct = contact['time'] * 60 if contact is not None else end
        # Clip to this receipt before selecting any cue; a late cue can
        # never look past the arm's collision or paid departure.
        onset = max(0, int(start))
        bounds = (start, min(end, ct), pub[onset:int(end)+1])
        a, b = cue(bounds), cue(bounds, -1.06)
        out = dict(path=str(path), mode=domain, group=release, source=source, leg=i,
                   legal=d['near_landed'], contact=contact is not None,
                   incoming_x=None if d['receive_line'] is None else d['receive_line']['xyz'][0])
        if a is not None and contact is not None:
            j = int(np.floor(ct-1.e-7))
            # Forecast target, not input: the proxy is reconstructed from
            # actual preimpact encoder samples without post-impact velocity.
            p = geometry.mapper().predict(np.array([v['q'] for v in pub[j-2:j+1]]))
            n = p[-1, 3:] * np.sign(p[-1, 4])
            after = p[-1, :3]
            achieved = dict(normal=n, body_speed=(after-p[0, :3])*30.)
            est = geometry.vicinity(pub[onset:int(end)+1], a['t'], end)
            out.update(early=a['x'], early_ticks=float(ct-a['t']), cpos=after.tolist(),
                       impact=target(achieved, a['x']).tolist(),
                       center_error_m=float(np.linalg.norm(after-np.array(contact['racket']))),
                       proxy_summary=None if est is None else
                           dict(radial_m=est['radial'], tick_error=est['clock']-ct,
                                impact=target(est, a['x']).tolist()))
            if b:
                out.update(late=b['x'], late_ticks=float(ct-b['t']),
                           late_impact=target(achieved, b['x']).tolist())
        results.append(out)
    return results


def predict(x, y, groups, query, degree):
    # Equal influence per whole release, even when it supported 250 shots.
    sizes = {v: np.sum(groups==v) for v in set(groups)}
    w = np.array([1. / sizes[v] for v in groups])
    w /= w.sum()
    center = w @ x
    scale = np.maximum(.02, np.sqrt(w @ ((x-center)**2)))
    def transform(z):
        z = np.clip((z-center)/scale, -4., 4.)
        v = [np.ones((len(z), 1))]
        if degree:
            v.append(z)
        if degree == 2:
            v.append(np.column_stack([z[:,i]*z[:,j] for i,j in combinations_with_replacement(range(z.shape[1]), 2)]))
        return np.concatenate(v, axis=1)
    a, b = transform(x), transform(query)
    d = np.eye(a.shape[1])*.06
    d[0,0] = 0.
    coef = np.linalg.solve(a.T@(w[:,None]*a)+d, a.T@(w[:,None]*y))
    return b @ coef


def fit_loo(rows, version='early', outcome='impact'):
    enabled = [z for z in rows if version in z and z['legal'] and z.get(outcome) is not None]
    y = np.array([z[outcome] for z in enabled])
    x = np.array([z[version] for z in enabled])
    g = np.array([z['group'] for z in enabled])
    n = np.array([abs(z['incoming_x']) > .17 if z['incoming_x'] is not None else False for z in enabled])
    ps, report = {}, {}
    for k in (0,1,2):
        p = np.empty_like(y)
        for a in set(g):
            p[g==a] = predict(x[g!=a], y[g!=a], g[g!=a], x[g==a], k)
        delta = p-y
        delta[:,:2] *= 180./np.pi
        per = np.array([np.mean(delta[g==a]**2,axis=0) for a in sorted(set(g))])
        report[k] = dict(equal_release_RMS=np.sqrt(np.mean(per,axis=0)).tolist(),
                         lateral_RMS=np.sqrt(np.mean(delta[n]**2,axis=0)).tolist(),
                         abs_median=np.median(np.abs(delta),axis=0).tolist())
        ps[k] = p
    return dict(count=len(y), n_lateral=int(n.sum()), releases=len(set(g)),
                cue_lead_ticks=np.quantile([z[version+'_ticks'] for z in enabled],[.1,.5,.9]).tolist(),
                results=report), (x,y,g,ps)


def auc(y,s):
    a,b=np.array(s)[y],np.array(s)[~y]
    return float(np.mean((a[:,None]>b) + .5*(a[:,None]==b))) if len(a) and len(b) else None


def matched(train):
    X,Y,G,ps=train
    # Scale by errors seen in independent teacher points, not by examples
    # selected at terminal faults or by degree-two output confidence.
    scales = np.sqrt(np.mean((ps[2]-Y)**2,axis=0))
    signed=load(PAIRS)['signed']; out=[]
    for branch in signed:
        a=branch['control']
        if str(branch['id']) in set(G):
            continue
        options=[a,*branch['options']]
        x = np.asarray(a['start']['x'])
        want = predict(X,Y,G,x[None],2)[0]
        for r in options:
            if r['impact_proxy'] is None:
                continue
            z = target(r['impact_proxy'], x)
            out.append(dict(id=branch['id'], phase=branch['phase'],leg=branch['leg'],legal=r['legal'],
                            option=r.get('option'), scores=[-float(np.linalg.norm((z[:,]-want)/scales)),
                            -float(np.linalg.norm((z[:2]-want[:2])/scales[:2])),
                            -float(r['impact_proxy']['radial'])]))
    return concordance(out, ['target_all', 'target_normal_only', 'radial_only'])


def concordance(out, labels):
    same=[[] for _ in labels]
    per=[]; ranks=[]
    groups=sorted(set((z['id'],z['phase'],z['leg']) for z in out))
    for key in groups:
        a=[z for z in out if (z['id'],z['phase'],z['leg'])==key]
        cases=[z for z in a if z['legal']]
        faults=[z for z in a if not z['legal']]
        if not cases or not faults:
            continue
        v=[]
        for k in range(len(same)):
            p=np.asarray([c['scores'][k] for c in cases])
            q=np.asarray([c['scores'][k] for c in faults])
            wins=(p[:,None]>q)+.5*(p[:,None]==q)
            same[k].extend(wins.ravel().tolist())
            v.append(float(np.mean(wins)))
        per.append(v)
        ranks.append(dict(id=key[0],phase=key[1],leg=key[2],paid=len(cases),faults=len(faults),concordance=v))
    release=np.array([r['id'] for r in ranks])
    if len(release):
        rng=np.random.default_rng(53110)
        per_release=np.array([np.mean(np.asarray(per)[release==r],axis=0) for r in np.unique(release)])
        samples=per_release[rng.integers(len(per_release),size=(6000,len(per_release)))]
        boot=np.quantile(samples.mean(axis=1),[.025,.975],axis=0).T.tolist()
    else:
        boot=None
    return dict(rows=out, n_covered_groups=len(groups),
                mixed_groups=ranks, group_equal_concordance=np.mean(per,axis=0).tolist() if per else None,
                n_mixed_releases=len(set(release)), equal_release_bootstrap_95=boot,
                pair_counts=[len(l) for l in same], pair_mean=[float(np.mean(l)) if l else None for l in same],
                columns=labels)


def paired_current(train, optical_train, files):
    X,Y,G,ps=train
    O,P,H,ops=optical_train
    scales=np.sqrt(np.mean((ps[2]-Y)**2,axis=0))
    optical_scales=np.sqrt(np.mean((ops[2]-P)**2,axis=0))
    out=[]
    available=0
    for file in files:
        d=load(file)
        group=d['case']
        if str(group['id']) in set(G) or not d.get('cut'):
            continue
        available+=1
        x=np.asarray(d['cut']['x'])
        want=predict(X,Y,G,x[None],2)[0]
        optical_want=predict(O,P,H,x[None],2)[0]
        states=d['branches']
        if len({a['incoming'] for a in states}) != 1 or any(a['incoming']!=a['expected'] for a in states):
            raise ValueError('Not an actually matched received ball')
        for s in states:
            c=s['target_contact']
            near=s['native_geometry_audit_only']
            if not (c and near):
                continue
            at=c['time']
            prior=[a for a in near if a['time']<at-1.e-6]
            if len(prior)<7:
                continue
            before,now=prior[-7],prior[-1]
            blade=np.asarray(now['center'])
            normal=np.asarray(now['normal'])*np.sign(now['normal'][1])
            speed=(blade-np.asarray(before['center']))/(now['time']-before['time'])
            # Optimistic achieved-pose audit only, never learned from the
            # TT516 rewards. Independently apply the teacher optical target.
            actual=target(dict(normal=normal,body_speed=speed),x)
            offset=np.asarray(c['location'])-blade
            radial=np.linalg.norm(offset-(offset@normal)*normal)
            pub=s['public']
            p=geometry.vicinity(pub,d['cut']['t'],pub[-1]['t']+1)
            if p is not None:
                o=(target(p,x)-optical_want)/optical_scales
                public_scores=[-float(np.linalg.norm(o)),-float(np.linalg.norm(o[:2])),-float(p['radial'])]
            else:
                public_scores=None
            out.append(dict(id=group['id'],leg=group['leg'],phase=group['key'],legal=s['target']['legal'],
                            option=s['amount'],public_scores=public_scores,
                            scores=[-float(np.linalg.norm((actual-want)/scales)),
                                    -float(np.linalg.norm((actual[:2]-want[:2])/scales[:2])),
                                    -float(radial)]))
    cols=['native_attained_target_all','native_attained_target_normal_only','native_contact_radial']
    full=concordance(out,cols)
    public=[dict(z,scores=z['public_scores']) for z in out if z['public_scores'] is not None]
    pub=concordance(public,['public_attained_target_all','public_attained_target_normal_only','public_radial'])
    pub.pop('rows')
    return dict(full=full,public_geometry=pub,files=len(files),source_disjoint_with_cut=available)


def external(rows, fit):
    x,y,g,ps=fit
    z=[r for r in rows if 'impact' in r and r['group'] not in set(g)]
    if not z:
        return None
    X=np.array([r['early'] for r in z]); Y=np.array([r['impact'] for r in z])
    pred=predict(x,y,g,X,2)
    sig=np.sqrt(np.mean((ps[2]-y)**2,axis=0))
    dist=np.abs(Y-pred)/sig
    scores=np.c_[-np.linalg.norm(dist,axis=1), -np.linalg.norm(dist[:,:2],axis=1)]
    grade=np.array([r['legal'] for r in z])
    wide=np.array([r['incoming_x'] is not None and abs(r['incoming_x'])>.17 for r in z])
    group=np.array([r['group'] for r in z])
    def table(use):
        return dict(n=int(use.sum()),paid=int(grade[use].sum()),releases=len(set(group[use])),
                    auc=[auc(grade[use],s[use]) for s in scores.T])
    return dict(all=table(np.ones(len(z),dtype=bool)),wide=table(wide),compact=table(~wide))


def main():
    teach, stock, shadow, paths = [], [], [], []
    for f in sorted(TEACHER.glob('*.json.gz')):
        d=load(f)
        teach+=receipts(f,d['record'],d['field'],str(d['id']),'teacher')
        paths.append(f)
    for role, rows in [('stock',stock),('shadow',shadow)]:
        for f in sorted(SHADOW.glob(f'streak-*-{role}.json.gz')):
            d=load(f)
            for p in d['points']:
                rows+=receipts(f,p['record'],p['card']['mode'] if 'mode' in p['card'] else 'unknown',
                               str(d['points'][0]['card']['id']),role)
            paths.append(f)
    for t in teach:
        t['public_proxy'] = None if t.get('proxy_summary') is None else t['proxy_summary']['impact']
    a,tr=fit_loo(teach)
    b,_=fit_loo(teach,'late','late_impact')
    c,proxy=fit_loo(teach,'early','public_proxy')
    cover=[]
    for rows in (teach,stock,shadow):
        body=[r for r in rows if 'impact' in r]
        e=np.array([r['center_error_m'] for r in body])
        center=np.array([r['cpos'] for r in body])
        public=[r['proxy_summary'] for r in body if r['proxy_summary'] is not None]
        cover.append(dict(source=rows[0]['source'],receipts=len(rows),paid=sum(r['legal'] for r in rows),
                          touched=sum(r['contact'] for r in rows),aligned=len(body),
                          center_rig_marker_error_m=np.quantile(e,[.5,.9]).tolist(),
                          contact_blade_center_XYZ_quantile_m=np.quantile(center,[.1,.5,.9],axis=0).tolist(),
                          public_proxy_rows=len(public),
                          public_proxy_abs_clock_difference=np.quantile([abs(p['tick_error']) for p in public],[.5,.9]).tolist()))
    tilt_files=sorted(TILTS.glob('*.json.gz'))
    result=dict(coverage=cover, release_held_early=a, release_held_late=b, release_held_early_proxy=c,
                paired=matched(proxy), independent_stock=external(stock,tr), independent_shadow=external(shadow,tr),
                paired_current=paired_current(tr,proxy,tilt_files),
                archives={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*paths,PAIRS,*tilt_files]})
    ROOT.mkdir(exist_ok=True)
    (ROOT/'analysis.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    for key,test in [('TT495',result['paired']),('TT516',result['paired_current']['full']),
                     ('TT516 optical',result['paired_current']['public_geometry'])]:
        print(key, test['pair_counts'], test['pair_mean'], len(test['mixed_groups']))


if __name__=='__main__':
    main()
