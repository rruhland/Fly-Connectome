"""Learn a fixed causal dose choice from signed observed landing slack."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from . import tt525_stock_margin as stock,tt525_optical_margin as opt
from .tt4_transfer_trial import _hash,_read,_write

ROOT=opt.ROOT;PLAN=ROOT/'learner-protocol.json';MODEL=ROOT/'checkpoint.json';GRADE=ROOT/'comparison.json'
D=(.04,.08);LOW=-.70;HIGH=.64

def feature(row):
    return np.r_[row['cue'], (row['optics'][0]+.12*row['optics'][3])/.35]

def interval(q):
    """Treat censoring as an inequality, never a binned replacement target."""
    if q.get('signed_landing_slack') is not None:
        m=float(np.clip(q['signed_landing_slack'],LOW,HIGH));return (m,m,'stereo')
    if q.get('actual_legal'):return (0.,HIGH,'legal_interval')
    if q.get('grade') in ('own_half','long_past_endline') and q.get('trajectory_count',0)>=3:
        return (LOW,0.,'fault_interval')
    return None

def delta(a,b):
    if a is None or b is None:return None
    return (b[0]-a[1],b[1]-a[0],'stereo_pair' if a[2]==b[2]=='stereo' else 'censored_pair')

def input_rows(N,P,H):
    baseline=[];response={d:[] for d in D}
    for a in N:
        if a['id'] in H:raise ValueError('Reserved parent in natural baseline')
        for b in a['receipts']:
            j=interval(b)
            if j is not None and 'cue' in b:
                baseline.append(dict(id=a['id'],x=feature(b).tolist(),band=j))
    for r in P:
        if r['case']['id'] in H or r['case']['role']!='practice' or not r['measurements']:continue
        z={e['dose']:e for e in r['measurements']};a=interval(z[0.])
        for dose in D:
            b=delta(a,interval(z[dose]));x=feature(r)
            if b is not None:response[dose].append(dict(id=r['case']['id'],x=x.tolist(),band=b,key=r['case']['key']))
    return baseline,response

def matrix(X, center, scale):return np.c_[np.ones(len(X)),np.clip((X-center)/scale,-3.,3.)]

def fit(D0, ridge, loo=True):
    C=np.asarray([r['x'] for r in D0]);center=np.median(C,axis=0);scale=np.maximum(.25,np.std(C,axis=0));ids=np.array([r['id'] for r in D0])
    z=matrix(C,center,scale);bounds=np.asarray([r['band'][:2] for r in D0]);full=bounds[:,0]==bounds[:,1]
    n=len(ids);R=np.eye(z.shape[1])*ridge;R[0,0]=.40
    def run(m):
        X=z[m];lo,hi=bounds[m].T;count=Counter(ids[m]);weight=np.array([1./count[t] for t in ids[m]])
        def objective(v):
            a=X@v;err=a-np.clip(a,lo,hi)
            return .5*(weight@err**2+v@R@v),X.T@(err*weight)+R@v
        f=minimize(objective,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,tol=1.e-10)
        if not f.success:raise ValueError(f.message)
        # Use all potentially informative observations for an approximate parameter
        # variance. Censored data are less certain than numeric measurements.
        weight*=np.where(full[m],1.,.35)
        return f.x,np.linalg.inv(X.T@(weight[:,None]*X)+R)
    v,cov=run(np.ones(n,dtype=bool))
    pred=np.zeros(n);center0=np.zeros(n)
    if loo:
        for i in sorted(set(ids)):
            g=ids==i;p,_=run(~g);pred[g]=z[g]@p
            known=(~g)&full
            center0[g]=np.mean(bounds[known,0])
    # Error against observed numeric margins only, stratified by signed effect. It
    # cannot by itself certify performance on flights that left stereo.
    if not full.any():raise ValueError('No observed continuous target support')
    err=pred[full]-bounds[full,0]
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    deviation=max(.04,rms(err))
    return dict(v=v.tolist(),cov=cov.tolist(),center=center.tolist(),scale=scale.tolist(),rms_observed_left_release=deviation,
                rms_constant_on_observed=rms(center0[full]-bounds[full,0]),rms_zero_on_observed=rms(bounds[full,0]),
                count=n,rows_with_numeric=int(full.sum()),parents=len(set(ids)),bands=dict(Counter(r['band'][2] for r in D0)),
                controls=D0 if any('key'in a for a in D0) else None)

def evaluate(head,x):
    h=matrix(np.asarray(x)[None],np.asarray(head['center']),np.asarray(head['scale']))[0]
    u=float(h@np.asarray(head['v']))
    s=float(head['rms_observed_left_release']*np.sqrt(h@np.asarray(head['cov'])@h))
    return u,s,h[1:]

def choice(model,x):
    base,sd,_=evaluate(model['base'],x);M=[]
    for k in D:
        h=model['delta'][str(k)];change,s,encoded=evaluate(h,x)
        P=matrix(np.asarray([r['x'] for r in h['controls']]),np.asarray(h['center']),np.asarray(h['scale']))[:,1:]
        local=[r for j,r in enumerate(h['controls']) if np.linalg.norm(P[j]-encoded)<=2.75]
        n=len({r['id'] for r in local});observed=len({r['id'] for r in local if r['band'][2]=='stereo_pair'})
        lower=change-.84*s
        accepts=n>=3 and observed>=2 and base<=.10 and base+.84*sd>=-.15 and lower>.025 and base+change>0.
        M.append(dict(dose=k,predicted_delta=change,lower_delta=lower,local_parents=n,local_numeric_parents=observed,allow=accepts))
    selected=max((i for i in M if i['allow']),key=lambda i:i['lower_delta'],default=None)
    return 0. if selected is None else selected['dose'],dict(baseline=base,baseline_se=sd,options=M)

def seal():
    files=(Path(__file__),Path(opt.__file__),stock.PLAN,opt.PAIRS)
    p=dict(pins={str(f):_hash(f) for f in files},maximum_loose_margin_m=[LOW,HIGH],
           method='Fit parent-balanced fixed interval ridge independently for natural signed landing slack and the exact same-input change per dose. Use five current public features, standardization, ridge 4 (+.4 intercept penalty) and leave-parent-out residual. Observed signed landing is primary, optical net clearance separately measured, unknown departures remain missing. Censored fault rows contribute only a geometric inequality when a real public reversal is seen. Usual zero-dose is allowed.',
           policy='Choose the dose with highest approximate 80-percent one-sided lower benefit exceeding 25 mm, credible baseline near-edge (mean at most +.10m and upper uncertainty not below −.15m), nominal corrected margin >0 and support of 3 independent nearby parents including 2 numeric pairs. No official outcome or native geometry as feature.',
           decision='Only if at least two distinct natural old held faults become new powered actual returns, no old legal target is lost, and same-panel next own legal is not worse: consider fresh prospective matched acquisition. Held family counted separately. These old outcome tapes are not new full games.')
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Changed frozen optical learner')
    if not PLAN.exists():_write(PLAN,p)
    return p

def panel(z):
    physical=[q for q in z if q.get('base') is not None]
    action=[q for q in physical if q['selected']]
    result=dict(assigned=len(z),real_receipts=len(physical),applied=len(action),zero=len(physical)-len(action),
        new_legal=sum(not q['base']['actual_legal'] and q['trial']['actual_legal'] for q in physical),
        new_powered=sum(not q['base']['actual_legal'] and q['trial']['actual_powered'] for q in physical),
        lost_paid=sum(q['base']['actual_legal'] and not q['trial']['actual_legal'] for q in physical),
        continuous_both=sum(q['actual_signed_margin_change'] is not None for q in action),
        by_outcome_visibility=dict(Counter(
            (('measured' if q['actual_signed_margin_change'] is not None else 'censored')
            + (':nominal_legal' if q['base']['actual_legal'] else ':nominal_fault')) for q in action)))
    for label in ('legal','powered','next'):
        result[label]=[sum(q['base'][f'actual_{label}'] for q in physical),sum(q['trial'][f'actual_{label}'] for q in physical)]
    return result

def run():
    seal();natural=_read(stock.DATA)['rows'];pairs=_read(opt.PAIRS)['rows']
    P=stock.seal();H=set(P['excluded_paired_hold_parents'])
    if [r['id'] for r in natural]!=[r['id'] for r in P['assigned']]:raise ValueError('Finish enrolled optical baseline first')
    base,responses=input_rows(natural,pairs,H)
    model=dict(base=fit(base,4.),delta={str(k):fit(v,4.) for k,v in responses.items()},held_parents=sorted(H))
    held=[]
    for r in pairs:
        if r['case']['id'] not in H:continue
        a=dict(case=r['case'],base=None,trial=None,selected=0.,diagnostics=None,actual_signed_margin_change=None)
        if r['measurements']:
            choice_diagnostic=choice(model,feature(r))
            a['selected'],a['diagnostics']=choice_diagnostic
            B={e['dose']:e for e in r['measurements']};a['base'],a['trial']=B[0.],B[a['selected']]
            v,w=(a[s]['signed_landing_slack'] for s in ('base','trial'))
            a['actual_signed_margin_change']=None if v is None or w is None else w-v
        held.append(a)
    natural_test=[r for r in held if r['case']['role']=='independent_hold']
    summary=panel(natural_test)
    advance=summary['new_powered']>=2 and summary['lost_paid']==0 and summary['next'][1]>=summary['next'][0]
    report=dict(protocol=_hash(PLAN),baseline_native=_hash(stock.DATA),optical_pairs=_hash(opt.PAIRS),
         held_targets=held,
         natural_held=dict(all=summary,**{w:panel([r for r in natural_test if r['case']['scope']==w]) for w in ('compact','lateral')}),
         held_family=panel([r for r in held if r['case']['role']=='family_hold']),advance=advance)
    _write(MODEL,model);_write(GRADE,opt.T.C.servo.util.normalize(report));return report

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','run'));args=cli.parse_args()
    if args.stage=='seal':seal()
    else:
        d=run();print('TT525 independent archived decisions',d['natural_held'],'advance',d['advance'])
