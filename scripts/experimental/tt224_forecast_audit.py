"""Archive-first tests of a transferable current-return forecast calibration."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from time import process_time,monotonic

import numpy as np

from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt39_opportunity_map import projected_height

ROOT=Path('artifacts/tt224_forecast_audit')
PLAN=ROOT/'protocol.json'
PAIRS=Path('artifacts/tt171_contrastive_motor/archive-audit.json')
SOURCES=tuple(Path(p) for p in ('artifacts/tt211_open_short_scaffold/live.json.gz',
    'artifacts/tt187_continued_ordinary_skill/live.json.gz',
    'artifacts/tt198_reused_motion_credit/live.json.gz'))
RIDGE=10.


@lru_cache(maxsize=3)
def read(path):
    return _read(Path(path))


def feature(note):
    return np.r_[note['p'],note['score'],note.get('robust',0),note['contact_delay_s'],note['target_errors']]


def earlier(note,end):
    # A contact event at step n occurred during the command at index n-1.
    return note['tick']<end and note.get('chosen') and note.get('target_errors') and 'score' in note


def paired_cases():
    cases=[]
    archive=read(str(PAIRS))
    for group in archive['groups']:
        pair=group['best']
        notes=[]
        for side in ('paid','miss'):
            spec=pair[side]
            doc=read(spec['file']);row=doc['rows'][spec['game']]
            offer=row['placements']['delivered'][spec['leg']]
            eligible=[n for n in row['searches'] if earlier(n,pair['tick']+1) and
                offer['far_contact']['time']<=n['tick']/60.]
            notes.append(eligible[-1] if eligible else None)
        if any(n is None for n in notes) or notes[0]['tick']!=notes[1]['tick']:
            continue
        # Equal actual prefix is inherited from TT171; also require the same
        # recorded current public position for this candidate comparison.
        if notes[0]['p']!=notes[1]['p']:
            continue
        cases.append(dict(release=pair['paid']['release'],first_action_difference=pair['tick'],
            common_decision=notes[0]['tick'],paid=pair['paid'],miss=pair['miss'],
            paid_note=notes[0],miss_note=notes[1],same_public_position=True))
    return cases


def seal():
    if PLAN.exists():
        raise FileExistsError('Already sealed; do not retune archive gate')
    archived=read(str(PAIRS))
    held=sorted(archived['releases'])
    cases=paired_cases()
    files=set(SOURCES)|{PAIRS,Path(__file__)}|{Path(c[k]['file']) for c in cases for k in ('paid','miss')}
    doc=dict(schema='tt224-own-pay-forecast-calibration-v1',sources={str(p):_hash(p) for p in sorted(files)},
        cohorts=[dict(path=str(p),games=len(read(str(p))['rows'])) for p in SOURCES],
        withheld_all_pair_releases=held,pairs=cases,ridge=RIDGE,
        features=['public position3','nominal selected quality','jitter agreement','predicted contact delay','predicted outgoing7'],
        rule='Auditallthreecompleteordinarycourses; nativeeventrewardauditmandatory. Evaluatorprojectedheightbinsareanalysisonly, notlearnerfeatures. No ownbodyobserverchange: existingTT103 alreadyshows negligiblebodyerror. No commitment/cadencerepackaging: existingTT39/42/46coverthat. Quantifydirectrobust2root earlyexitcoverage, but no speedclaimfromcounts. Foranewrootidentity-independentcurrentownpayreadout, useallactuallyselectednominallylegalforecastsprioratleast3issuedcontrols beforephysicalcontact/terminal, weightoneperactualapproach anddedupliteralsharedphysical+commandhistory. Excludeall18TT171pairreleaseIDsfromalltraining. Fixedridge10 ontrainnormalizedclippedlinear/absolute/squaredfeatures; samecapacityruleforstatepositiononly andquality/agreement/leadonly. Fourfixedwhole-releasefoldsdiagnosecalibration; nohyperparametersweep. Primarymechanismexam: archivedbestpair atsamepredivergenceaccepteddecisionclock andidenticalpublicposition, firstdifferencewithinits5clocklease. Compareactualpaidversusmissedarmforecastswithoutusingheldlabelsforfit. Originalscore,scoreonlycalibrationandstateonlycontrols. A nativeprototypeisworthconsideringonlyiffullreadoutcorrectlyranksatleast8pairs, improvesatleast2overbothoriginalscoreandscoreonly, hasatleast3correctedraw-scoremistakesandatmost1newraw-scoremistake, andOOFBriernoworsethanbothlearnedcontrols. Thesearefamiliarhistoricalresearchpairs, notblindnewreturns. Evena passrequiresdemonstratingthatbothcandidateactionsareavailableintheunchangedordinarymodel/poolbeforeanactualpolicytest. No newactor/nativeactionwithoutthatpath; no extra searchbudget, target/strokeID, physicsstate, directteacheractionorBP.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,doc)
    print('sealed',_hash(PLAN),'paired',len(cases),'withheld',len(held),flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['sources'].items()):
        raise ValueError('Frozen input or analysis changed')
    return p


def diagnosis(p):
    out={}
    for path in SOURCES:
        d=read(str(path));bins=defaultdict(lambda:Counter());misses=[];expiry=Counter();total_search=0;fast=0
        for i,row in enumerate(d['rows']):
            if audit(row['events'],opening_side=1)!=row['score']:
                raise ValueError('Actual native score disagrees')
            total_search+=len(row['searches'])
            fast+=sum(n.get('chosen')=='credited' and n.get('robust')==2 for n in row['searches'])
            for offer in row['placements']['delivered']:
                if not offer.get('receive_line'):
                    continue
                h=projected_height(offer['receive_line'])
                band='<.99' if h<.99 else '.99-1.00' if h<1. else '1.00-1.025' if h<1.025 else '>=1.025'
                paid=bool(offer['near_landed']);bins[band]['offered']+=1;bins[band]['paid']+=int(paid)
                hit=offer.get('near_contact');end=(hit or row['events'][-1])['step'];last_control=end-1
                ns=[n for n in row['searches'] if offer['far_contact']['time']<=n['tick']/60 and n['tick']<end]
                legal=[n for n in ns if n.get('chosen')]
                active=[n for n in ns if n.get('chosen') or n.get('prepare')]
                last=active[-1] if active else None
                expired=bool(last is not None and last_control-last['tick']>=(5 if last.get('chosen') else 3))
                status='no_installed_motion' if last is None else 'expired' if expired else 'within_lease'
                if h>=1.:
                    expiry[('paid' if paid else 'miss')+'_'+status]+=1
                if not paid and h>=1.:
                    misses.append(dict(slot=i,release=d['cards'][i]['id'],leg=offer['leg'],height=h,
                        touch=hit is not None,legal_accepted=bool(legal),any_two_jitter_success=any(n.get('robust')==2 for n in legal),
                        last_legal=None if not legal else legal[-1],last_installed=last,status=status,
                        contact_or_terminal_step=end,last_command_before_event=last_control))
        out[str(path)]=dict(games=len(d['rows']),bands={k:dict(v) for k,v in bins.items()},ordinary_misses=misses,
            lease_association=dict(expiry),searches=total_search,direct_earned_robust2=fast,
            optimistic_whole_cpu_ceiling_using_TT167_share=.446*fast/total_search)
    return out


def training(p):
    excluded=set(p['withheld_all_pair_releases']);seen=set();result=[];groups=[]
    for path in SOURCES:
        d=read(str(path))
        for card,row in zip(d['cards'],d['rows'],strict=True):
            if card['id'] in excluded:
                continue
            for offer in row['placements']['delivered']:
                if not offer.get('near_bounce'):
                    continue
                end=(offer.get('near_contact') or row['events'][-1])['step']
                begin=offer['far_contact']['step']
                identity=digest_json([offer['far_contact'],offer['near_bounce'],row['actions'][:end]])
                if identity in seen:
                    continue
                notes=[n for n in row['searches'] if earlier(n,end) and n['tick']+3<=end and
                    n['tick']>=begin and n['contact_delay_s']>=3/60.]
                if not notes:
                    continue
                seen.add(identity)
                groups.append(dict(identity=identity,release=card['id'],paid=bool(offer['near_landed']),frames=len(notes)))
                result.extend(dict(feature=feature(n),paid=float(bool(offer['near_landed'])),weight=1./len(notes),
                    release=card['id'],identity=identity) for n in notes)
    return result,groups


def design(x,model):
    z=np.clip((x-model['mean'])/model['scale'],-4.,4.)
    return np.c_[z,abs(z),z*z]


def trained(x,y,w):
    normalized=w/w.sum();mean=normalized@x
    model=dict(mean=mean,scale=np.maximum(np.sqrt(normalized@((x-mean)**2)),.05))
    f=design(x,model);center=normalized@f;avg=float(normalized@y);fc=f-center
    beta=np.linalg.solve(fc.T@(w[:,None]*fc)+RIDGE*np.eye(fc.shape[1]),fc.T@(w*(y-avg)))
    model.update(center=center,average=avg,beta=beta)
    return model


def predict(model,x):
    return np.clip(model['average']+(design(np.asarray(x),model)-model['center'])@model['beta'],0.,1.)


def evaluate():
    p=checked();cpu,wall=process_time(),monotonic()
    data,groups=training(p)
    x=np.asarray([r['feature'] for r in data]);y=np.asarray([r['paid'] for r in data]);w=np.asarray([r['weight'] for r in data])
    ids=np.asarray([r['release'] for r in data]);released=sorted(set(ids.tolist()))
    columns=dict(state=np.arange(3),score=np.arange(3,6),full=np.arange(13))
    models={name:trained(x[:,cols],y,w) for name,cols in columns.items()}
    rng=np.random.default_rng(2246173);folds=np.array_split(rng.permutation(released),4)
    validation={}
    for name,cols in columns.items():
        prediction=np.empty(len(y))
        for fold in folds:
            test=np.isin(ids,fold);other=~test
            m=trained(x[other][:,cols],y[other],w[other]);prediction[test]=predict(m,x[test][:,cols])
        validation[name]=dict(brier=float(np.average((prediction-y)**2,weights=w)))
    held=[]
    for case in p['pairs']:
        if case['first_action_difference']-case['common_decision']>=5:
            continue
        pair=np.stack([feature(case['paid_note']),feature(case['miss_note'])])
        pred={name:predict(models[name],pair[:,cols]).tolist() for name,cols in columns.items()}
        raw=[case[k]['score'] for k in ('paid_note','miss_note')]
        choices={name:(float(v[0]>v[1])+ .5*float(v[0]==v[1])) for name,v in pred.items()}
        choices['original']=float(raw[0]<raw[1])+.5*float(raw[0]==raw[1])
        held.append(dict(release=case['release'],decision=case['common_decision'],predictions=pred,
            raw_scores=raw,paid_arm_choice_credit=choices,paid=case['paid'],miss=case['miss']))
    score={name:float(sum(r['paid_arm_choice_credit'][name] for r in held)) for name in ('original','state','score','full')}
    repaired=sum(r['paid_arm_choice_credit']['full']==1 and r['paid_arm_choice_credit']['original']==0 for r in held)
    lost=sum(r['paid_arm_choice_credit']['full']==0 and r['paid_arm_choice_credit']['original']==1 for r in held)
    gate=bool(score['full']>=8 and score['full']>=max(score['original'],score['score'])+2 and repaired>=3 and lost<=1 and
        validation['full']['brier']<=min(validation[n]['brier'] for n in ('state','score')))
    out=dict(protocol=_hash(PLAN),diagnosis=diagnosis(p),training_approaches=len(groups),training_forecasts=len(data),
        training_releases=released,training_missed_approaches=sum(not g['paid'] for g in groups),
        validation=validation,held_pairs=held,held_paid_choice_totals=score,repaired_raw_rankings=repaired,lost_raw_rankings=lost,
        opens_common_candidate_feasibility=gate,models={k:{n:np.asarray(v).tolist() for n,v in m.items()} for k,m in models.items()},
        cpu_s=process_time()-cpu,wall_s=monotonic()-wall,new_native_controls=0,
        limits='Publicforecastcalibrationfromactualownreward, noactorcreated. Tenorlesshistoricalcausalpairsarenotfreshnativequalification. Theseactualselectedforecastslabelacontinuationthatalsoincludeslaterclosedloopactions; forecastprobabilityisnotacausaljointderivative. Bothcandidateforecastsatsameclockdo notprovebothareavailableinonecurrentactorpool oruseexactlythesameforwardbelief. Passingthecheapgateonlyopenscheckingthatprerequisite, neverdirectdeployment.')
    _write(ROOT/'summary.json',out)
    print('TT224',len(groups),'approaches',len(data),'forecasts','OOF',validation,'held',score,'repaired/lost',repaired,lost,'gate',gate,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','evaluate'))
    globals()[p.parse_args().stage]()
