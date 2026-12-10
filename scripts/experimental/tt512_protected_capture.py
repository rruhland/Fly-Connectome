"""Reissue actual TT503/TT506 receipts and recover causal command features."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch

import numpy as np

from . import tt506_onset_assessment as old, tt507_phase_transfer as paired
from . import tt510_court_runtime as runtime, tt507_paid_phase_course as servo
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT=Path('artifacts/tt512_protected_correction');PLAN=ROOT/'protocol.json';DATA=ROOT/'reissued.json.gz'
DONORS=(13692,7948)
HARMS=(8300,10828,3379,5555)
PROTECT=(5539,14531,14339,12419)
OTHER_PAID=(7507,14483)
OTHER_MOTIONS=(9052,15571,5907)
BACKEND=None


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed model or earned physical archive')
        return p
    ROOT.mkdir(parents=True,exist_ok=True)
    a=_read(old.ROOT/'results.json');b=servo.seal();roles={}
    for scope in ('fresh','retention'):
        for z in a[scope]['rows']:
            i,j=z['id'],z['index'];
            if i not in (*DONORS,*HARMS,*OTHER_MOTIONS):continue
            base=old.stock.ROOT/f'streak-{j:02d}-phased.json.gz' if scope=='retention' else old.path(j,'phased');alt=old.path(j,'memory',scope=='retention');
            x,y=[_read(k) for k in (base,alt)];same=paired.exact_openings(x,y);
            expected='earned' if i in DONORS else 'negative' if i in HARMS else 'independent-positive-motion';
            if i in DONORS and not any(r['point']==0 and r['legal']==[False,True] and r['powered'][1] for r in same):
                raise ValueError('Donor lacks a physically produced exact failed-to-answered return')
            if i in HARMS and y['returns']>=x['returns']:raise ValueError('Missing demonstrated continuity regression')
            roles[i]=dict(scope=expected,base=str(base),alternate=str(alt),shared=same,previous_complete_scores=[x['returns'],y['returns']]);
    for row in b['protected']:
        i=row['id'];
        if i not in (*PROTECT,*OTHER_PAID):continue
        roles[i]=dict(scope='hard' if i in PROTECT else 'unseen-paid',base=row['file'],alternate=None)
    roster=(*DONORS,*HARMS,*PROTECT,*OTHER_MOTIONS,*OTHER_PAID)
    if set(roles)!=set(roster):raise ValueError('Some prespecified independent archive cases are absent')
    assets=[Path(__file__),old.study.PLAN,old.ROOT/'fit.json',old.ROOT/'results.json',old.stock.PLAN,old.stock.WEIGHTS,
            servo.STOCK.PLAN,servo.STOCK.ROOT/'residual.npz',Path(old.study.__file__),Path(old.stock.__file__),
            Path(servo.STOCK.local.partner.__file__),Path(runtime.__file__),runtime.ROOT/'comparison.json'];
    assets.extend(Path(v[k]) for v in roles.values() for k in ('base','alternate') if v[k]);
    group=[dict(id=i,**roles[i]) for i in roster];p=dict(schema='tt512-preregistered-paids-equal-and-earned-shared-receipt',cases=group,
        pins={str(f):_hash(f) for f in assets},
        causal='Replay exact complete first-point commands and verify all events and placements. Obtain measured public packets; '
               'recompute TT503 nominal rate on those SAME packets. Only phases 1–4 with current public onset history may update. '
               'No native information is a feature. Native far strike and first near touch only delimit physical receipt labels.',
        groups='TT506 13692 and 7948 were exact physically identical missed-to-powered successes for TT503. All four losses remain '
               'negative outcome evidence, separate from zero-change hard constraints on their actual TT503 paths. Other already '
               'played full paid motions and old baseline states are unseen to fitting; no proposal now made on a new native launch.');
    _write(PLAN,p);return p


class Features(servo.Expanded):
    def __init__(self):
        super().__init__('phased');self.onset=old.study.Onset()

    def state(self,x,q,ref,stride,lo,hi):
        _,key,_,age,target=self.inputs(x,q,ref);memory=self.onset.output(age,x,q,ref);u=servo.limited(target,ref,stride,lo,hi);
        return u,age,None if memory is None else np.r_[key,memory]


def worker(cores):
    global BACKEND
    stack=runtime.fast_court();BACKEND=(stack,stack.__enter__());servo.worker(tuple(cores),False)


def issue(job):
    case,role=job;f=Path(case[role]);ref=_read(f)['points'][0];t0=process_time();wall=perf_counter();source=servo.STOCK;
    kernel=BACKEND[1];before=kernel.fast_calls;
    with patch.object(source.source,'far',source.local.partner):
        d=source.local.court.native(ref['card'],ref['shot'],'phased',forced=ref['actions']);
    r=d['record'];_,(_,_,stride,lo,hi)=servo.M.WORLD[0];
    if any(digest_json(r[k])!=digest_json(ref[k]) for k in ('actions','events','placements')):
        raise ValueError(f"Native signed tape failed parity: {case['id']}/{role}")
    if kernel.fast_calls<=before:raise ValueError('Verified TT510 native driver was not active')
    X=Features();P=r['public_demonstration'];idx=[];ages=[];keys=[];u0=[];u1=[];ref_a=[];body=[];obs=[];max_baseline_error=0.;
    for z in P:
        x=None if z['x'] is None else np.asarray(z['x']);q=z['q'];rr=np.asarray(z['ref']);
        predicted,age,phi=X.state(x,np.asarray(q),rr,stride,lo,hi);issued=z['u'];
        if role=='base' or age<=0 or phi is None:
            max_baseline_error=max(max_baseline_error,max(abs(predicted-np.asarray(issued))));
        if phi is not None:
            idx.append(z['t']);ages.append(age);keys.append(phi);u0.append(predicted);u1.append(issued);ref_a.append(rr);body.append(q);obs.append(x);
    if max_baseline_error>1.e-12:raise ValueError('Exact same-plant baseline or fixed phase0 changed unexpectedly')
    offers=[];D=r['placements']['delivered'];O=rally_outcomes(r['events']);
    for j,(x,z) in enumerate(zip(D,O,strict=True)):
        n=x['near_contact'];start=x['far_contact']['time']*60.;stop=n['time']*60. if n else (D[j+1]['far_contact']['time']*60. if j+1<len(D) else len(P));
        offers.append(dict(index=j+1,from_tick=start,to_tick=stop,touch=bool(n),legal=z['legal'],powered=z['powered']));
    result=dict(id=case['id'],scope=case['scope'],role=role,path=str(f),source_sha256=_hash(f),
       scores=d['summary']['legal'],powered=d['summary']['powered'],offers=offers,feature=keys,age=ages,tick=idx,
       observed_stock=u0,issued=u1,reference=ref_a,encoder=body,optics=obs,rails=[stride,lo,hi],
       first_distinct_vs_archived_base_clock=None,basis_rows=len(idx),original_commands=len(P),
       exact_baseline_error=max_baseline_error,backend_calls=kernel.fast_calls-before,cpu=process_time()-t0,wall=perf_counter()-wall);
    return servo.util.normalize(result)


def run(cores):
    p=seal();out=_read(DATA) if DATA.exists() else dict(protocol=_hash(PLAN),rows=[]);
    if out['protocol']!=_hash(PLAN):raise ValueError('Archived public data from another protocol')
    J=[(z,k) for z in p['cases'] for k in ('base','alternate') if z[k]];
    saved={(q['id'],q['role']):q for q in out['rows']};todo=[(z,k) for z,k in J if (z['id'],k) not in saved];
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=worker,initargs=(tuple(cores),)) as pool:
            for q in pool.imap_unordered(issue,todo,chunksize=1):
                saved[q['id'],q['role']]=q;out['rows']=[saved[z['id'],k] for z,k in J if (z['id'],k) in saved];
                _write(DATA,out);print('TT512 exact public replay',q['id'],q['scope'],q['role'],q['scores'],q['basis_rows'],round(q['cpu'],2),flush=True)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--cores',type=int,nargs='+',default=[2,4]);q=a.parse_args();run(q.cores)
