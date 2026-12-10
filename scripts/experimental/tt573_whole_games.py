"""One shared frozen native exam for outcome and public-effect motor learners."""
import argparse
from pathlib import Path
from statistics import median
from time import process_time,perf_counter
import os

from . import tt573_expanded_course as C,tt573_policy as law,tt573_fit_expanded as fit
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes
from .tt19_view_full_game import digest_json

ROOT=C.ROOT;OUT=ROOT/'whole';PLAN=ROOT/'whole-game-protocol.json';ENDPOINTS=ROOT/'frozen-endpoints.json'
ROLES=('tt553','outcome','effect')


def seal():
    if PLAN.exists():return check()
    p=C.check();files=[Path(__file__),C.PLAN,Path(C.__file__),Path(law.__file__),Path(fit.__file__),C.T.PLAN,C.F.PLAN]
    z=dict(schema='tt573-true-autonomous-frozen-new-and-old-whole-streaks-v1',
        pins={str(f):_hash(f)for f in files},roles=ROLES,n_fresh=24,n_old=12,
        source_deck_sha256=digest_json(p['deck']),old_roster_sha256=digest_json(p['old']),
        prospective='All24 previously sealed new original continuous request streams,12perwidth, '
            'for unchangedTT553, same-fixed-outcomeforest extendedonactualpractice, and independentTT579 '
            'publiceffectreadout. Actual original30Hzstereo/60Hzencoders, TT546publicROI, exactTT510backend, '
            'qualifiedreactiveTT478physicalopponent. Nothingforciblysets a contact or future shot. '
            'Originalwin/let/no-feedcarryon its own sealed16reserves. Naturalwhole-streakarmfaultor '
            'officialnativecap; noscorebasedtruncation or replacement. Actormayreadonlycurrentpublic '
            'ball/body/ref/ownpreviouscontrolandpublicinternalphase; nativecard/seed/width/rewardneverselectscontrol.',
        retention='All12oldwholecontinuations, bothwidths, including actual strongestearlier53/19skills. '
            'ReuseauthenticatedcompleteordinaryTT553baselinesfromTT571; verifytheiroriginalstreams. '
            'Everynewcandidateplaystheentireoldcourseafteritsfixedfresh24. Nooldscoretrainsorchoosespolicy.',
        attribution='Frozenendpointssealedafterfullpaidpracticebeforecandidateexam. Stockmayplayduring '
            'acquisitionbut itsnewexam observations/scoresneverenteranyfit. Firstincomingphysicalfingerprint '
            'andtruefirst-offerpaycompared, laterinputsallowedtophysicallydiverge. Reportalltotals,medians, '
            'zeros,wins/losses,currentnewpaid/paidspoil,contacts,opponentanswers,nativecensorsandtime. '
            'Matchedreachedtrainingbranchesarepracticeonly; thisexamhasnone. Noonlineupdateinthefirstexam.')
    OUT.mkdir(exist_ok=True);_write(PLAN,z);return z


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT573 whole-game source changed:{f}')
    return p


def endpoints():
    from . import tt579_effect_servo as effect
    m=_read(fit.MODEL);e=effect.load()
    for f,h in m['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'Unfixed earned practice:{f}')
    p=C.check();blocked={v['id']for v in p['permanently_held']}|set(p['deck']['continuation_ids'])
    blocked.update(v['id']for v in p['deck']['assessment'])
    if blocked&set(m['training_releases']):raise ValueError('Unplayed exam or prior held feedback leaked into fit')
    z=dict(protocol=_hash(PLAN),practice=_hash(C.PLAN),models={
        'outcome':dict(file=str(fit.MODEL),sha256=_hash(fit.MODEL),source=str(Path(law.__file__)),source_sha256=_hash(Path(law.__file__))),
        'effect':dict(file=str(effect.MODEL),sha256=_hash(effect.MODEL),source=str(Path(effect.__file__)),source_sha256=_hash(Path(effect.__file__)))})
    if ENDPOINTS.exists():
        if _read(ENDPOINTS)!=z:raise ValueError('Attempt to replace a frozen endpoint')
    else:_write(ENDPOINTS,z)
    return z


def player(role):
    if role=='tt553':return law.Player(None)
    frozen=_read(ENDPOINTS)
    if frozen['protocol']!=_hash(PLAN):raise ValueError('Frozen endpoint belongs to another exam')
    d=frozen['models'][role]
    if _hash(Path(d['file']))!=d['sha256']or _hash(Path(d['source']))!=d['source_sha256']:
        raise ValueError('Candidate checkpoint or direct control source changed')
    if role=='outcome':return law.Player(_read(fit.MODEL))
    from . import tt579_effect_servo as effect
    return effect.Player(effect.load())


def dest(stage,i,role):return OUT/f'{stage}-{i:02}-{role}.json.gz'


def context(p,stage,i):
    if stage=='fresh':return p['deck'],i,p['deck']['assessment'][i]['id']
    c=p['old'][i];return p['old_origins'][c['key']],c['original_index'],c['id']


def play(role,core,part,parts,stage):
    q=check();p=C.check();os.sched_setaffinity(0,{core});cpu,wall=process_time(),perf_counter();C.A.S.C.worker([core])
    for section in (('fresh','old')if stage=='both'else(stage,)):
        if role=='tt553'and section=='old':continue
        n=q['n_fresh']if section=='fresh'else q['n_old']
        for i in range(n):
            if i%parts!=part:continue
            d,k,ident=context(p,section,i);f=dest(section,i,role)
            z=_read(f)if f.exists()else dict(protocol=_hash(PLAN),stage=section,index=i,id=ident,role=role,
                checkpoint=None if role=='tt553'else _hash(ENDPOINTS),points=[],returns=0,complete=False)
            if z['protocol']!=_hash(PLAN)or z['id']!=ident:raise ValueError('Conflicting whole-game receipt')
            if role!='tt553'and z['checkpoint']!=_hash(ENDPOINTS):raise ValueError('Different frozen candidate')
            if z.get('native_censored'):continue
            C.A.S.match.verify_stream(z,d,k)
            while not z['complete']:
                j=len(z['points']);card,shot=C.A.S.match.serve(d,k,j);agent=player(role)
                one=C.F.credit.episode(card,shot,j,z['returns'],agent)
                z['points'].append(one)
                if one['reason']=='timeout':z['native_censored']=True
                else:
                    z.update(returns=one['closing_count'],complete=one['reason']=='arm_fault')
                    C.A.S.match.verify_stream(z,d,k)
                _write(f,z)
                if z.get('native_censored'):break
            print('TT573 WHOLE',section,i,ident,role,z['returns'],z['complete'],z.get('native_censored',False),flush=True)
    _write(OUT/f'clock-{role}-{part}-{stage}.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


def stats(records):
    scores=[r['returns']for r in records if r['complete']]
    offered=[v for r in records for pt in r['points']for v in rally_outcomes(pt['events'])]
    return dict(n=len(scores),scores=scores,total=sum(scores),median=None if not scores else median(scores),
        zeros=scores.count(0),best=max(scores,default=None),ge5=sum(v>=5 for v in scores),ge10=sum(v>=10 for v in scores),
        powered=sum(v['powered']for v in offered),unbroken_best=max((len(pt['counted_times'])for r in records for pt in r['points']),default=0),
        censored=sum(r.get('native_censored',False)for r in records),
        controls=sum(len(pt['actions'])for r in records for pt in r['points']),
        cpu_s=sum(pt['point_cpu_s']for r in records for pt in r['points']))


def report():
    q=check();p=C.check();rows={};summary={}
    for section,n in (('fresh',q['n_fresh']),('old',q['n_old'])):
        rows[section]=[];bank={r:[]for r in ROLES}
        for i in range(n):
            d,k,ident=context(p,section,i);r=dict(index=i,id=ident,width=d['assessment'][k]['exposure'],roles={})
            for role in ROLES:
                f=Path(p['old'][i]['baseline'])if section=='old'and role=='tt553'else dest(section,i,role)
                if not f.exists():continue
                z=_read(f)
                if not z.get('native_censored'):C.A.S.match.verify_stream(z,d,k)
                bank[role].append(z);r['roles'][role]=dict(score=z['returns'],complete=z['complete'],source=str(f),sha256=_hash(f))
                first=next(((pt,leg,v)for pt in z['points']for leg,v in enumerate(rally_outcomes(pt['events']))),None)
                if first:
                    pt,leg,v=first;incoming=C.A.receipts.pair_result(pt,leg)
                    r['roles'][role].update(first_paid=v['legal'],first_powered=v['powered'],first_incoming=incoming['incoming'])
                else:r['roles'][role].update(first_paid=None,first_powered=None,first_incoming=None)
            rows[section].append(r)
        summary[section]={role:dict(all=stats(bank[role]),width={w:stats([z for z in bank[role]if z['points'][0]['card']['exposure']==w])
            for w in C.A.WIDTHS})for role in ROLES}
    paired={}
    for section in rows:
        paired[section]={}
        for role in ROLES[1:]:
            comparable=[r for r in rows[section]if all(k in r['roles']for k in ('tt553',role))]
            deltas=[r['roles'][role]['score']-r['roles']['tt553']['score']for r in comparable]
            matched=[r for r in comparable if r['roles'][role]['first_incoming'] is not None and
                r['roles'][role]['first_incoming']==r['roles']['tt553']['first_incoming']]
            paired[section][role]=dict(n=len(comparable),wins=sum(d>0 for d in deltas),losses=sum(d<0 for d in deltas),ties=deltas.count(0),deltas=deltas,
                matched_first=len(matched),new_paid_opening=[r['id']for r in matched if r['roles']['tt553']['first_paid']is False and r['roles'][role]['first_paid']is True],
                spoiled_paid_opening=[r['id']for r in matched if r['roles']['tt553']['first_paid']is True and r['roles'][role]['first_paid']is False],
                first_incoming_mismatch=[r['id']for r in comparable if r['roles'][role]['first_incoming']!=r['roles']['tt553']['first_incoming']])
    _write(ROOT/'whole-results.json',dict(protocol=_hash(PLAN),rows=rows,summary=summary,paired=paired))
    print(summary,paired,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','endpoints','play','report'))
    a.add_argument('--role',choices=ROLES,default='tt553');a.add_argument('--core',type=int,default=3)
    a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=2)
    a.add_argument('--stage',choices=('fresh','old','both'),default='both');q=a.parse_args()
    if q.task=='play':play(q.role,q.core,q.part,q.parts,q.stage)
    else:globals()[q.task]()
