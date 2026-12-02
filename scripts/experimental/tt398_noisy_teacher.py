"""Physically disturb a teacher during practice, then deploy a search-free pupil."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt386_direct_rehearsal as pupil, tt387_on_policy_direct as old_student
from . import tt388_direct_transfer as transfer, tt392_mixed_demonstrations as clean
from . import tt392_extended_direct as fit_clean
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt398_noisy_teacher')
PLAN = ROOT/'protocol.json'
FRESH = ROOT/'fresh'/'active-plan.json'
DIRTY = ROOT/'disturbed-teacher.json.gz'
FIT = ROOT/'fit.json'
LAW, G, MP = transfer.law, transfer.law.G, transfer.law.G.MP
SEED = 398021226
RHO = .78
N = 8
MODES = ('clean','disturbed')
ARRAYS = ('features','labels','groups','phase')


def policy(mode):
    return ROOT/f'{mode}-policy.npz'


def tape(mode):
    return ROOT/f'{mode}-held.json.gz'


def calibrate(a,b):
    """No outcome or referee fields are consumed by the dose calculation."""
    if a['cards'] != b['cards'] or len(a['rows']) != len(b['rows']):
        raise ValueError('Calibration must compare the exact enrolled public practice histories')
    stats = []
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        g,s=x['tt392'],y['tt386']['sensor']; e=[]; position=[]
        for j,(t,u) in enumerate(zip(g['x'],s)):
            v=u[1]
            if t is None or v is None or not (t[4]<-.9 and v[4]<-.9 and -1.50<t[1]<.26):continue
            if np.linalg.norm(np.asarray(t[:3])-v[:3])>=.020 or np.linalg.norm(np.asarray(t[3:])-v[3:])>=.20:continue
            e.append(np.asarray(x['actions'][j][:5])-y['actions'][j][:5]); position.append(np.asarray(g['q'][j][:5])-u[2][:5])
        if e:
            stats.append(dict(id=c['id'],clocks=len(e),normalized_u_rms=np.sqrt(np.mean(np.square(e),axis=0)).tolist(),
                              encoder_rms_rad=np.sqrt(np.mean(np.square(position),axis=0)).tolist()))
    if len(stats)<6:raise ValueError('Insufficient actual public overlap to set a correction dose')
    median=np.median([x['normalized_u_rms'] for x in stats],axis=0)
    return dict(releases=stats,median_signed_rate_rms=median.tolist(),sigma=np.clip(.40*median,.055,.14).tolist(),
                public_coherent_clocks=sum(z['clocks'] for z in stats),ar1_rho=RHO,maximum_noise_multiple=2.0)


def fresh():
    if FRESH.exists():return _read(FRESH)
    source=LAW.h.old.base.low.pool; raw=source.measured_launches(G.FEEDS)
    _,_,seeds,banned,bounds,_=source.reference.candidate_pool()
    for f in G.manifests(before=398):
        for r in G.fresh.records(_read(f)):
            ident=r.get('id',r.get('release'))
            if isinstance(ident,int):banned.add(ident)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    for deck in (*transfer.assign()['decks'].values(), LAW.seal()['full_active']):
        banned.update(c['id'] for c in deck['assessment'])
        seeds.update(c[k] for c in deck['assessment'] for k in ('seed','reply_seed'))
    rng=np.random.default_rng(SEED)
    pool=sorted(source.eligible(raw,banned,bounds),key=lambda i:source.rotate(raw[i])['pos_x'])
    ids=[int(i) for group in np.array_split(pool,4) for i in rng.choice(group,size=2,replace=False)]
    rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    cards=[dict(source.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    d=dict(assessment=cards,shots={str(i):source.rotate(raw[i]) for i in ids},cap=G.CAP,eligible_count=len(pool))
    FRESH.parent.mkdir(exist_ok=True,parents=True);_write(FRESH,d);return d


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=h for x,h in p['pins'].items()):raise ValueError('Frozen noise, clean corpus or independent test changed')
        return p
    pupil.checked(); d=clean.seal(); a=LAW.h.finished(clean.OUT,N); b=LAW.h.finished(old_student.PRACTICE,N)
    if a['cards']!=d['cards'] or a['carry_sha256']!=_hash(clean.BANK):raise ValueError('Wrong high-variety clean teacher')
    f=fresh(); c=calibrate(a,b)
    with np.load(pupil.POLICY) as bank:
        excluded=set(bank['groups'].tolist()) | {v['id'] for v in d['cards']}
    if excluded & {v['id'] for v in f['assessment']}:raise ValueError('Independent held releases crossed training')
    pins=(Path(__file__), FRESH, clean.OUT, G.weights(clean.OUT), clean.PLAN, clean.BANK, G.weights(clean.BANK),
          old_student.PRACTICE, pupil.PLAN, pupil.POLICY, Path(pupil.__file__), Path(fit_clean.__file__),
          LAW.PLAN, transfer.PLAN, G.FEEDS, G.COURSE.OPTIC, Path(MP.__file__))
    p=dict(schema='tt398-physical-action-noise-apprenticeship',pins={str(v):_hash(v) for v in pins},
           calibration=c,practice_ids=[v['id'] for v in d['cards']],held_ids=[v['id'] for v in f['assessment']],
           practice='The exact TT392 frozen high-practiced expert, same eight measured full mixed starts and far seeds. '
                    'After its ordinary optical current-state action recommendation, add a seeded independent per-joint '
                    'clipped AR(1) term to the actual signed rate during the original pupil optical activity region. '
                    'The unchanged native plant takes that actual command under the stock rails. The expert observes the '
                    'real encoders and actual issued reference at each next control. Before scores, set standard deviations '
                    'from .40 times the matched public clean-teacher versus student signed-rate RMS by release, clipped '
                    'to .055–.14; noise capped at twice these values. No specialist/case gating or target features.',
           labels='Base TT386 archive byte-preserved. Original TT392 paid optical-window rules in both arms. Input includes '
                  'actual achieved encoders, reference, one prior perturbed command and camera state. A label contains '
                  'the teacher intended rate and two-clock virtual issued reference obtained by advancing this actual '
                  'current reference with two successive recorded non-perturbed recommendations from the same actual '
                  'teacher game, stock limits only. These are fitting labels only. Clean and disturbed additions have '
                  'the same count per original release and observed motion sign, using deterministic evenly spaced '
                  'chronological samples from their own eligible windows. Keep all games, including no-contribution cases.',
           assay='All eight preregistered new measured mixed points per arm regardless of result, same intact physical '
                 'opponent and actuators. Same TT386 search-free runtime, no disturbance or teacher and no learning '
                 'during the exam. Compare medians, five-return points and legal actual same-incoming gains and losses.')
    _write(PLAN,p)
    print('TT398 seal',p['practice_ids'],p['held_ids'],'public dose',c['sigma'],flush=True);return p


class Noise:
    def __init__(self, sigma, ordinal):
        self.sigma=np.asarray(sigma); self.state=np.zeros(5); self.rng=np.random.default_rng([SEED,ordinal]); self.near=False

    def command(self, intended, x):
        self.state=RHO*self.state+np.sqrt(1.-RHO**2)*self.sigma*self.rng.normal(size=5)
        if x is not None and x[4]<-.9 and x[1]<-.65:self.near=True
        if x is not None and x[4]>.9 and x[1]>.42:self.near=False
        active=bool(x is not None and -1.79<x[1]<.26 and (x[4]<-.9 or self.near and x[4]>.9))
        out=intended.copy()
        if active:out[:5]=np.clip(out[:5]+np.clip(self.state,-2*self.sigma,2*self.sigma),-.8,.8)
        return out, active


def acquire():
    p=seal(); old=MP.play; course=transfer.assign()['decks']['practice']; rank={c['id']:j for j,c in enumerate(course['assessment'])}
    if DIRTY.exists() and any(r['tt398']['protocol']!=_hash(PLAN) for r in _read(DIRTY)['rows']):
        raise ValueError('Different original noise settings on resume')
    def play(*a,**kw):
        actor=a[10]; step=actor.step; stride,lo,hi=map(np.asarray,a[3:6]); noise=Noise(p['calibration']['sigma'],rank[a[7]['id']])
        rows=[]; issued=[]; outside=[]
        def hook(t,eye,x,q,ref,base):
            desired=step(t,eye,x,q,ref,base)
            if t!=len(rows):raise ValueError('Teacher missed a public control packet')
            intent=np.clip((np.clip(desired,lo,hi)-ref)/stride,-.8,.8)
            u,active=noise.command(intent,x)
            amended=np.clip(ref+u*stride,lo,hi) if active else desired
            expected=np.clip((np.clip(amended,lo,hi)-ref)/stride,-.8,.8)
            rows.append([None if x is None else np.asarray(x).tolist(),q.tolist(),ref.tolist(),intent.tolist(),active])
            issued.append(expected.tolist());outside.append(not active)
            return amended
        with patch.object(actor,'step',hook):r=old(*a,**kw)
        if np.asarray(issued,dtype='<f8').tobytes()!=np.asarray(r['actions'],dtype='<f8').tobytes():
            raise ValueError('Physical wire rates differ from the audited actual disturbance')
        reference=np.asarray([v[2] for v in rows]); actual=np.asarray(r['actions']); intended=np.asarray([v[3] for v in rows]);
        if (not np.allclose(reference[1:],np.clip(reference[:-1]+actual[:-1]*stride,lo,hi),rtol=0,atol=1e-11) or
            np.any(actual[np.array(outside)]!=intended[np.array(outside)])):
            raise ValueError('Teacher did not receive the newly perturbed real reference, or noise escaped gate')
        diff=actual-intended; mask=np.array([r[4] for r in rows]); motion=np.asarray([v[0][0] for v,yes in zip(rows,mask) if yes]);
        r['tt398']=dict(protocol=_hash(PLAN),rows=rows,stride=stride.tolist(),lower=lo.tolist(),upper=hi.tolist(),
                        active_controls=int(mask.sum()),changed_controls=int(np.any(diff!=0,axis=1).sum()),
                        actual_rate_noise_rms=(np.sqrt(np.mean(diff[mask]**2,axis=0)).tolist() if any(mask) else [0.]*6),
                        active_optical_x_span=([float(motion.min()),float(motion.max())] if len(motion) else None))
        print('TT398 actual teacher',a[7]['id'],r['score']['learner'],r['score']['opponent'],r['tt398']['changed_controls'],flush=True)
        return r
    with transfer.assignment('practice'),patch.object(MP,'play',play):
        pupil.benchmark.play(clean.BANK,DIRTY,'mixed')
    d=LAW.h.finished(DIRTY,N)
    if d['cards']!=course['assessment'] or d['carry_sha256']!=_hash(clean.BANK):raise ValueError('Wrong actual disturbed training inputs')
    return d


def noisy_labels(d):
    out=[]; receipts=[]
    for c,r in zip(d['cards'],d['rows'],strict=True):
        payload=r['tt398']; pkt=payload['rows']; stride,lo,hi=map(np.asarray,(payload['stride'],payload['lower'],payload['upper']))
        x=[v[0] for v in pkt];q,ref,desired,u=map(np.asarray,([v[1] for v in pkt],[v[2] for v in pkt],[v[3] for v in pkt],r['actions']))
        score=np.array([z['landing'] for z in r['score']['shots'] if z['side']==1]);last=0;near=False;count=Counter(); lateral=[]
        for t,a in enumerate(x):
            if a is None:
                if t-last>9:near=False
                continue
            last=t
            if a[4]<-.9 and a[1]<-.65:near=True
            if a[4]>.9 and a[1]>.42:near=False
            if not (2<=t<len(pkt)-1 and -1.79<a[1]<.26 and (a[4]<-.9 or near and a[4]>.9)):continue
            td=t*pupil.DT; ar=int(np.searchsorted(score,td));phase=-1 if a[4]<0 else 1
            delay=score[ar]-td if ar<len(score) else float('inf'); back=td-score[ar-1] if ar else float('inf')
            if not ((delay<=1.50) if phase==-1 else (delay<=1.35 or back<=.22)):continue
            first=np.clip(ref[t]+desired[t]*stride,lo,hi)
            second=np.clip(first+desired[t+1]*stride,lo,hi)
            h=pupil.public_feature(a,q[t],ref[t],q[t-1],q[t-2],u[t-1]); y=np.r_[desired[t,:5],second[:5]]
            out.append((h,y,c['id'],phase));count[str(phase)]+=1;lateral.append(a[0])
        receipts.append(dict(id=c['id'],controls=len(pkt),own=r['score']['learner'],far=r['score']['opponent'],labels=count,
                             lateral_m=[min(lateral),max(lateral)] if lateral else None,active=payload['active_controls'],
                             changed=payload['changed_controls'],penalty=payload['actual_rate_noise_rms']))
    return out, receipts


def equally_spaced(seq,n):
    return [seq[int((i+.5)*len(seq)/n)] for i in range(n)] if n else []


def fit():
    p=seal(); d=LAW.h.finished(DIRTY,N);a=LAW.h.finished(clean.OUT,N)
    if a['cards']!=d['cards'] or [c['id'] for c in d['cards']]!=p['practice_ids'] or any(r['tt398']['protocol']!=_hash(PLAN) for r in d['rows']):
        raise ValueError('Unpaired training or inconsistent physical dose')
    raw, rinfo=fit_clean.archive_labels(a); perturbed, pinfo=noisy_labels(d)
    grouped=[]
    for rows in (raw,perturbed):
        z=defaultdict(list)
        for r in rows:z[r[2:]].append(r)
        grouped.append(z)
    reduced=[[],[]];equal=[]
    for key in sorted(grouped[0].keys()|grouped[1].keys()):
        counts=[len(g[key]) for g in grouped]; n=min(counts); equal.append(dict(id=key[0],phase=key[1],possible=counts,used_per_arm=n))
        for dest,source in zip(reduced,grouped,strict=True):dest.extend(equally_spaced(source[key],n))
    if len(reduced[0])<100 or len({u[2] for u in reduced[0]})<4:raise ValueError('Insufficient matched actual correction label coverage')
    with np.load(pupil.POLICY,allow_pickle=False) as z: base={k:z[k].copy() for k in z.files}
    for mode, kept in zip(MODES,reduced,strict=True):
        addition=dict(zip(ARRAYS,map(np.asarray,zip(*kept,strict=True)),strict=True))
        proposed={k:np.concatenate((v,addition[k])) if k in addition else v for k,v in base.items()}
        file=policy(mode)
        if file.exists():
            with np.load(file,allow_pickle=False) as actual:
                if any(not np.array_equal(v,actual[k]) for k,v in proposed.items()):raise ValueError('Refused to rewrite an already frozen fit')
        else:np.savez_compressed(file,**proposed)
    out=dict(protocol=_hash(PLAN),original_rows=len(base['groups']),matched_rows_each=len(reduced[0]),paired_dose=equal,
             clean=rinfo,disturbed=pinfo,policy={m:_hash(policy(m)) for m in MODES},
             teacher_tapes=[_hash(clean.OUT),_hash(DIRTY)])
    _write(FIT,out)
    print('TT398 same dose',out['matched_rows_each'],'clean/perturbed available',len(raw),len(perturbed),flush=True)
    return out


@contextmanager
def fresh_bench():
    deck=fresh()
    with patch.object(LAW,'seal',lambda:dict(full_active=deck)),patch.object(LAW,'ROOT',FRESH.parent):yield deck


def evaluate(mode):
    p=seal(); model=fit(); reading=pupil.Direct(policy(mode)); dest=tape(mode)
    if model['policy'][mode]!=reading.policy_hash:raise ValueError('Different matched physical training model')
    if dest.exists() and any(r['tt386']['policy_sha256']!=reading.policy_hash for r in _read(dest)['rows']):
        raise ValueError('Cannot resume another model on the same held output')
    with (fresh_bench(),patch.object(MP,'DeepField',lambda *a,**k:None),
          patch.object(G,'ContinuePlayer',pupil.Checkpoint),patch.object(MP,'play',pupil.play(reading))):
        pupil.benchmark.play(LAW.SOURCE,dest,'mixed')
    out=LAW.h.finished(dest,N)
    if ([c['id'] for c in out['cards']]!=p['held_ids'] or any(r['planner'] or r['searches'] or r['tt386']['candidate_rollouts']
            or r['tt386']['runtime_training_only_observer'] or r['tt386']['policy_sha256']!=reading.policy_hash for r in out['rows'])):
        raise ValueError('Physical holdout or pure direct deployment failed')
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','acquire','fit',*MODES));k=a.parse_args().stage
    (seal if k=='seal' else acquire if k=='acquire' else fit if k=='fit' else lambda:evaluate(k))()
