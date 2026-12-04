"""Learn a new continuous DeepField pose correction from earned physical outcomes."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt490_deep_reward as c
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


RULE=c.ROOT/'reward-update.json';MODEL=c.ROOT/'learned.json';POINTS=c.ROOT/'fresh-streaks.json.gz'
SIGMA=.49; LIMITED=.92; SCALE=np.array([1.15,.85,.72,1.,.90,1.15,.90,.78,.78,.88,.65,.65,.72]);SCALE/=SCALE.mean()


def seal():
    c.seal();pins={str(f):_hash(f) for f in (Path(__file__),c.PLAN,c.plant.PLANT)}
    if RULE.exists():
        p=_read(RULE)
        if p['pins']!=pins:raise ValueError('Changed prospective actual reward fit')
        return p
    p=dict(pins=pins,selection='Block p1 starts from raw DeepField. Block p2 starts from the learned field of p1 when two disjoint '
                              'actual opening/receive rescues test authority and otherwise starts from unchanged raw. '
                              'Choose up to 6 actual misses and four previously paid controls per block over the two widths, with distinct raw '
                              'releases and a fixed hashed allocation, favoring missed true openings before later ones. Retain no-cue, no-feed and blank branches.',
           physiology='From the same real pre-action state alternate early lateral pose authority and sagittal lift/forward/face response. Issue both signs of each. '
                      'The early term depends on current measured blade lateral gap, not a target interception or memorized shot. '
                      'After current inward episode the incumbent continues all subsequent balls. Gather complete outcomes.',
           fit='Create new residual nodes only for actually legal-winning branches on prior misses, or for a genuinely continuing paid branch '
               'with additional full-suffix returns on a paid control. Retain zero regions at known paid receptions, '
               'and all failed alternatives as empirical hazard nodes. Fit continuous coefficients and merge across physical situations. '
               'Require at least two distinct sourced receipts with new true legal wins to leave zero, never a good-looking optical departure alone.',
           retention='Original DeepField never changes. Negative diagnostics remain in the record; motion correction shrinks smoothly in '
                     'neighborhoods of known retained raw movements or harmful alternatives. No release identity, teacher, fixed sequence or running score in control.',
           decision='Final checkpoint from the two assigned blocks, independent 24 fresh role streams when two distinct actually legal rescues exist. '
                    'Historical protected paid controls play without adaptation and are not allowed to determine fit or test threshold.')
    _write(RULE,p);return p


def native_rows(row):return row['row']['record']


def targeted(row):
    g=native_rows(row); D=g['placements']['delivered'];P=g['public_demonstration'];A=g['anchored']; R=rally_outcomes(g['events']);
    if len(D)!=len(R):raise ValueError('Direct teacher-free receipt/source mismatch')
    out=[]
    for j,(b,r) in enumerate(zip(D,R,strict=True)):
        if r['reward'] is None:continue
        begin=b['far_contact']['time']*60.;end=D[j+1]['far_contact']['time']*60. if j+1<len(D) else len(P);
        a=next((q for q in A if begin<=q['tick']<end),None)
        if a is None:continue
        key=dict(id=row['card']['id'],scope=row['card']['exposure'],leg=j,paid=r['legal'],powered=r['powered'],tick=a['tick'],n=a['n'],key=a['key'],
                 same=body_prior(g,b),near_touch=bool(b['near_contact']),tail=sum(v['legal'] for v in R[j:]))
        out.append(key)
    return out


def body_prior(g,d):return c.body.raw_policy.prior.arrival(g['events'],d)


def stage_name(stage,key):return c.ROOT/f'{stage}-{key}.json' if key in ('cut','policy','audit') else c.ROOT/f'{stage}-{key}.json.gz'


def enroll(stage):
    seal();f=stage_name(stage,'cut');src=stage_name(stage,'native');deck=_read(src)
    if len(deck['rows'])!=c.N[stage]:raise ValueError('Complete all assigned streams before enrolling actual opportunities')
    if f.exists():
        p=_read(f)
        if p['source']!=_hash(src):raise ValueError('Changed already recorded live roll-ins')
        return p
    all_cues=[];missing=[]
    for r in deck['rows']:
        a=targeted(r);all_cues.extend(a);g=native_rows(r);leg=len(g['placements']['delivered']);
        if not a:missing.append(dict(id=r['card']['id'],offered=leg,reason='missing_public_cue' if leg else 'no_playable_feed'))
    cases=[];done=set()
    rank=lambda q:digest_json([c.SEED,stage,q['id'],q['leg']]);
    for paid in (False,True):
        for size in ('compact','lateral'):
            avail=[q for q in all_cues if q['scope']==size and q['paid']==paid];
            avail.sort(key=lambda q:(not q['leg'] if paid else bool(q['leg']),rank(q)));count=0
            for z in avail:
                if z['id'] in done:continue
                done.add(z['id']);cases.append(z);count+=1
                if count==(2 if paid else 3):break
    p=dict(source=_hash(src),all_actual_cues=len(all_cues),cases=cases,missing=missing,
           counts=dict(Counter(('paid' if r['paid'] else 'missed')+'_'+r['scope'] for r in cases)))
    _write(f,p);print('TT490 scheduled actual cues',stage,p['counts'],[(q['id'],q['leg'],q['paid'],q['near_touch']) for q in cases],flush=True);return p


class Response:
    """Smooth coefficient mixtures around paid physical improvements, no episode ID query."""
    def __init__(self,package):
        self.active=bool(package and package.get('active')); self.known=np.asarray(package.get('keys',[])) if package else np.empty((0,13))
        self.weights=np.asarray(package.get('vectors',[])) if package else np.empty((0,2))
        self.rho=np.asarray(package.get('trusted',[])) if package else np.empty((0,13))
        self.harm=np.asarray(package.get('hazards',[])) if package else np.empty((0,13))

    def __call__(self,k):
        if not self.active:return np.zeros(2)
        dist=lambda q:np.sqrt(np.mean(SCALE*(q-k)**2,axis=1))
        d=dist(self.known);b=np.exp(-.5*(d/SIGMA)**2); f=float(d.min());
        if f>=.85:return np.zeros(2)
        other=1.0 if not len(self.rho) else float(dist(self.rho).min())
        h=1.0 if not len(self.harm) else float(dist(self.harm).min());
        # Both reservations are smooth and vanish on an attained protected
        # anchor. Nearby different gains naturally produce a new blend.
        support=c.body.smooth((.85-f)/.39)*c.body.smooth(other/.27)*c.body.smooth(h/.22)
        return np.clip(support*(b@self.weights)/(.32+b.sum()),-LIMITED,LIMITED)


def candidates(stage,cores,model):
    p=c.seal()['rounds'][stage];C={g['id']:g for g in p['assessment']};cuts=enroll(stage);v=[(-1,0),(1,0),(0,-1),(0,1)];r=Response(model)
    tasks=[]
    for x in cuts['cases']:
        i=x['id'];prev=r(np.asarray(x['key']));
        for d,A in enumerate(v):
            w=np.clip(prev+np.array(A)*(1.05 if stage=='p1' else .95),-1.32,1.32)
            pulse=(x['n'],x['tick'],w.tolist());tasks.append((f'{i}/{d}',C[i],p['shots'][str(i)],model,pulse))
    return c.batch(stage_name(stage,'actual'),tasks,cores,digest_json([cuts,model]))


def isolate(old,trial,k):
    i=k['leg'];A=old['placements']['delivered'];B=trial['placements']['delivered'];t=k['tick'];
    if trial['actions'][:t]!=old['actions'][:t] or len(B)<=i or body_prior(trial,B[i])!=k['same']:
        raise ValueError('Actual training alternative altered the prior command/attained ball at the comparison')
    a=[z for z in trial['anchored'] if z['n']==k['n']];
    if len(a)!=1 or not np.allclose(a[0]['key'],k['key'],atol=1.e-10,rtol=0.) or a[0]['tick']!=t:
        raise ValueError('Mismatch of the actual public decision frame')
    X=rally_outcomes(old['events']);Y=rally_outcomes(trial['events']);
    if any(z['reward'] is None for z in X+Y) or X[:i]!=Y[:i]:raise ValueError('Recorded native earlier score/termination changed')
    p=trial['public_demonstration'];m=[z for z in trial['adjustment'] if z['n']==k['n']];
    return dict(legal=Y[i]['legal'],answered=Y[i]['powered'],winner=Y[i]['won_on_return'],old_tail=sum(z['legal'] for z in X[i:]),
                tail=sum(z['legal'] for z in Y[i:]),motion=max((np.max(np.abs(z['d'])) for z in m),default=0.),
                first_deep_optical=c.body.public_out(dict(public=[[d['t'],d['x'],d['q'],d['ref'],d['u']] for d in p],events=trial['events']),i,t),
                touched=bool(B[i]['near_contact']))


def fit(stage,old=None):
    p=seal();k=enroll(stage);src=stage_name(stage,'actual');data=_read(src);base=_read(stage_name(stage,'native'));B={r['card']['id']:native_rows(r) for r in base['rows']};
    if len(data['rows'])!=4*len(k['cases']) or data['sign']!=digest_json([k,old]):raise ValueError('All sealed physical comparisons must settle')
    old=old or {}; F=Response(old);retained=list(old.get('trusted',[]));hazards=list(old.get('hazards',[]));
    keys=list(old.get('keys',[]));values=list(old.get('vectors',[]));details=[];N=Counter();old_rescues=set(old.get('rescue_releases',[]));
    E={x['key']:x for x in data['rows']};
    for x in k['cases']:
        i=x['id'];pre=F(np.asarray(x['key']));D=[];gain=[]
        if x['paid'] and np.max(np.abs(pre))<.04:retained.append(x['key'])
        for j,z in enumerate(((-1,0),(1,0),(0,-1),(0,1))):
            a=E[f'{i}/{j}'];r=isolate(B[i],native_rows(a),x);w=np.clip(pre+np.asarray(z)*(1.05 if stage=='p1' else .95),-1.32,1.32);v=r['tail']-r['old_tail'];
            N.update(dict(trials=1,material=r['motion']>.09,protected_spoiled=x['paid'] and not r['legal'],rescued=(not x['paid']) and r['legal'],
                          newly_powered=(not x['paid']) and r['answered'],alternative_reaches_touch=r['touched'],higher_tail=v>0,lower_tail=v<0))
            D.append(dict(delta=w.tolist(),**r));
            if not r['legal'] and x['paid'] and np.max(abs(pre))<.05:hazards.append(x['key'])
            if not x['paid'] and r['legal'] and r['motion']>.09:gain.append((v,r['answered'],w));
            if x['paid'] and r['legal'] and v>=2 and r['motion']>.09:gain.append((v-1,r['answered'],w));
        if gain:
            score,motion,alt=max(gain,key=lambda v:(v[0],v[1],-np.linalg.norm(v[2])));
            if not x['paid']:old_rescues.add(i)
            keys.append(x['key']);values.append(alt.tolist());N['beneficial_sources']+=1
        details.append(dict(cue=x,branches=D,accepted=bool(gain)))
    # Deduplicate protections, retaining the original raw field and all acquired examples.
    def unrepeat(a):return list({digest_json(q):q for q in a}.values())
    out=dict(active=len(old_rescues)>=2,keys=keys,vectors=values,trusted=unrepeat(retained),hazards=unrepeat(hazards),
             rescue_releases=sorted(old_rescues),stage=stage,source=_hash(src),rules=_hash(RULE))
    _write(stage_name(stage,'policy'),out);_write(stage_name(stage,'audit'),dict(counts=dict(N),training=details,
           cpu_s=sum(x['row']['summary']['cpu_s'] for x in data['rows']),physical=_hash(src),model_sha256=digest_json(out)))
    print('TT490 actual acquisition',stage,dict(N),out['rescue_releases'],'enabled',out['active'],flush=True);return out


def course(cores):
    seal();m=None;rounds=[]
    for stage in ('p1','p2'):
        c.practice(stage,cores,m);candidates(stage,cores,m);m=fit(stage,m);rounds.append(_hash(stage_name(stage,'policy')))
    m.update(checkpoints=rounds,locked=True);_write(MODEL,m);return m


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','course'));p.add_argument('--cores',type=int,nargs='+',default=[2,4]);a=p.parse_args()
    if a.stage=='seal':seal()
    else:course(a.cores)
