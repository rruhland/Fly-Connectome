"""Authority of TT568 feedback centered on actual paid pupil public states."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt568_fixed_lineage as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path('artifacts/tt572_success_centered')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'centered-field.npz'


def active(x):return x is not None and x[4]<=-.85 and -1.63<x[1]<-.48 and x[2]>=.77


class Field:
    def __init__(self,W,centers):self.W=np.asarray(W);self.centers=np.asarray(centers)

    def residual(self,features):
        f=np.asarray(features);d=np.sum((self.centers[:,1:]-f[1:])**2,axis=1)
        k=int(np.argmin(d));z=np.clip(self.W@(f-self.centers[k]),-.60,.60)
        return z,float(np.sqrt(d[k]/26.)),k

    def from_feature(self,features,u,ref,stride,lo,hi):
        z,d,k=self.residual(features);v=np.asarray(u).copy()
        if np.any(z):v[:5]=T.R.rails.limit_signed(v[:5]+z,ref[:5],stride[:5],lo[:5],hi[:5])
        return v,d,k

    def direct(self,unused,x,q,ref,stride,lo,hi,u,prev):
        if not active(x):return u
        return self.from_feature(T.phi(x,q,ref,u,prev),u,ref,stride,lo,hi)[0]


def seal():
    if PLAN.exists():return check()
    p=T.check();model=_read(T.MODEL);paid=[c for c in p['fit'] if c['paid']]
    train=[dict(id=c['id'],index=c['trial_index'],source=str(T.dest(c,'stock'))) for c in paid]
    held=[dict(c,stock_source=str(T.dest(c,'stock')),paired_source=str(T.dest(c,'paired'))) for c in p['held']]
    if set(c['id'] for c in p['fit']) & set(c['id'] for c in held):raise ValueError('Held release appeared in fitted root population')
    files=[Path(__file__),Path(T.__file__),T.PLAN,T.MODEL,*[Path(c['source']) for c in train],
        *[Path(c[k]) for c in held for k in ('stock_source','paired_source')],T.R.rails.CALIBRATION]
    out=dict(schema='tt572_frozen_feedback_success_centered_authority_v1',core=1,niceness=5,
        training_centers=train,held=held,model_training_release_ids=[c['id'] for c in p['fit']],
        pins={str(f):_hash(f) for f in files},
        law='Freeze exactTT568paired27featurematrix. For each existing eligiblecurrentpublicinput choose nearest actual eligible '
            'unassistedTT553paidTRAINstate in same existing27tanhfeatures byEuclidean26nonconstantdistance. '
            'ApplyW(phi(current)-phi(center)),same.60peraxisclip andnormalactuatorrails. No refit, globalintercept, '
            'meanpose, distance/risk cutoff, width/release/receipt/time tag or saved targetpath. Center identity is auditonly.',
        scope='Only four already paid trainingcurrentreceives supply centers; every sourcecurrent andfollowingpay mustbeactual. '
            'Exactzero is established only at those storedcurrentstates, not across a whole game or unknown paid state. '
            'Archive hasnoexplicitteacherphase field; compatibility uses actual continuousballp/v, body/ref/dq and currentbaseu '
            'already present inphi, no inventedphase or episodeclock.',
        test='Trainingcenterexactzeros reported separately. Four whole-release-held TT568roots are excluded from BOTH learnedmatrix '
            'training andcenterbank: two originallypaid andtwo missed. Score oldstockstates and known physicallyrepairedpairedstates '
            'separately. Actualnormalrails determine available signed command, not rawunclippedK.',
        native_gate='Both previouslyrepairedheldmisses must retain projection>=.25 onto their actually issuedTT568corrections '
            '(sum(newdotactual)/sum(actualsquared)) and materiallychange>=halfofeligibleknownrepairedclocks by>.025normedaxis. '
            'No radius/scale/center/matrix search after this check. Novelpaid amplitudes are disclosed, not called protected by storedzeros.',
        native_if_pass='Oncore1 physicallyrun centered directlaw onallfour originalheldsameincomingcues, currentthenactualstockfollowing '
            'under identicalTT568interventionharness. Use exactcurrentbaseline sentinels and compareactualpaid/powered/following. '
            'Separatelytestknown4084and10932originalTT553vscenteredwhole30Hzpoints withpublicphasearming andoutwarddisarming. '
            'Trainingcenterzeros are mechanismchecks, novelheldpaid/fullpointresults are actualretention. No newdraws orlargeracquisition.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT572 fixed source changed:{f}')
    return p


def bank(p):
    centers=[];provenance=[]
    for c in p['training_centers']:
        q=_read(Path(c['source']))
        if not(q['target']['legal'] and q['target']['powered'] and q['target']['next_legal']):raise ValueError('A training center is not from actual successful pupil play')
        observations={z['t']:z for z in q['observed']}
        for z in q['examples']:
            if not active(observations[z['t']]['x']):continue
            if np.any(z['delta']):raise ValueError('Teacher changed a purported unassisted center')
            centers.append(z['features']);provenance.append(dict(id=c['id'],t=z['t']))
    return np.asarray(centers),provenance


def metrics(field,path):
    q=_read(Path(path));seen={z['t']:z for z in q['observed']}
    stride,lo,hi=map(np.asarray,_read(T.R.rails.CALIBRATION)['rows'][0]['record']['calibration'])
    rows=[]
    for z in q['examples']:
        r=seen[z['t']]
        if not active(r['x']):continue
        actual=np.asarray(z['delta']);base=np.asarray(r['u']).copy();base[:5]-=actual
        issued,distance,k=field.from_feature(z['features'],base,np.asarray(r['ref']),stride,lo,hi)
        delta=issued[:5]-base[:5]
        rows.append(dict(t=z['t'],changed=bool(np.max(abs(delta))>.025),delta=delta.tolist(),
            actual=actual.tolist(),distance=distance,nearest_center_index=k))
    a=np.asarray([r['actual'] for r in rows]);b=np.asarray([r['delta'] for r in rows])
    norm=float(np.sum(a*a));dot=np.sum(a*b,axis=1) if rows else np.array([])
    return dict(id=q['card']['id'],source=str(path),clocks=len(rows),changed=sum(r['changed'] for r in rows),
        changed_fraction=sum(r['changed'] for r in rows)/len(rows) if rows else 0.,
        peak_abs=float(np.max(abs(b))) if rows else 0.,rms=float(np.sqrt(np.mean(b*b))) if rows else 0.,
        projection=None if norm<1.e-16 else float(np.sum(a*b)/norm),
        positive_dot_fraction=None if norm<1.e-16 else float(np.mean(dot>0)),
        rows=rows,original_target=q['target'])


def cheap():
    p=check();start=process_time();centers,provenance=bank(p);W=np.asarray(_read(T.MODEL)['paired']);field=Field(W,centers)
    exact=[not np.any(field.residual(f)[0]) for f in centers]
    if not all(exact):raise ValueError('Stored actualpaid state is not exactlyzero')
    train_ids={c['id'] for c in p['training_centers']};held_ids={c['id'] for c in p['held']}
    if train_ids & held_ids:raise ValueError('Held identity leaked into centerbank')
    data=[]
    for c in p['held']:
        stock=metrics(field,c['stock_source']);paired=metrics(field,c['paired_source'])
        data.append(dict(id=c['id'],originally_paid=c['paid'],stock=stock,known_paired=paired))
    repaired=[r for r in data if not r['originally_paid'] and r['known_paired']['original_target']['powered']]
    gate=bool(len(repaired)==2 and all(r['known_paired']['projection']>=.25 and
        r['known_paired']['changed_fraction']>=.5 for r in repaired))
    np.savez_compressed(MODEL,W=W,centers=centers)
    out=dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),training_center_states=len(centers),
        exact_zero_training_states=sum(exact),training_center_provenance=provenance,
        whole_release_disjoint=True,held=data,native_gate=gate,cpu_s=process_time()-start,new_native_controls=0,
        limits='Authority is a counterfactual currentcommand on factualpublicstates, not an actual motor outcome. '
            'Storedstateexactzeros do not prove novelpaidstateprotection. No modelorcenter fitted on any heldrelease.')
    _write(ROOT/'authority.json',out)
    print('TT572 exactzero',sum(exact),'of',len(centers),'nativegate',gate,flush=True)
    for r in data:
        print('TT572 held',r['id'],'oldpaid',r['originally_paid'],
            {role:{k:r[role][k] for k in ('clocks','changed','rms','projection','positive_dot_fraction')} for role in ('stock','known_paired')},flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','cheap'));q=a.parse_args()
    result=globals()[q.stage]()
    if q.stage=='seal':print(_hash(PLAN),flush=True)
