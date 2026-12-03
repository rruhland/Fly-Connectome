"""Grade carryover in complete paired TT381 mixed and TT256 wider games."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_report as mixed
from . import tt399_central_report as narrow
from . import tt427_mixed_history as t
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash,_read,_write


def verify_assessment(stage,role,plan,weights):
    f=t.ROOT/f'{stage}-{role}.json.gz';deck=plan['decks'][stage]
    p=t.ROOT/(stage+'-plan.json') if stage=='narrow' else t.ROOT/(stage+'-context')/'active-plan.json'
    d=t.L.h.finished(f,len(deck['assessment']))
    expected=_hash(weights)
    if d['cards']!=deck['assessment'] or d['mode']!='frozen' or d['plan_sha256']!=_hash(p):
        raise ValueError('Assessment did not retain the fully sealed launch assignment')
    for r in d['rows']:
        v=r['tt386']
        if ('tt408' in r or r['searches'] or r['planner'] or v['candidate_rollouts'] or
            v['policy_sha256']!=expected or v['controls']!=len(r['actions']) or
            v['controls']!=len(v['sensor'])):
            raise ValueError('Not one causal direct command on each teacher-free control')
        if r['tt243']['stop'] not in ('point','let'):
            raise ValueError('A real complete point is required')
    return d,dict(path=str(f),tape_sha256=_hash(f),readout_sha256=expected,plan_sha256=_hash(p))


def grade_faces(rows):
    """Separately report native physical x-z coverage at common depth and attained contacts."""
    # These cells are descriptive bins, not part of either acting policy or shot law.
    def cell(x,z):
        return '{}_{}'.format('left' if x<-.25 else 'right' if x>.25 else 'middle',
                              'low' if z<1.0 else 'high' if z>=1.20 else 'middle')
    line=Counter();paid=Counter();touch=Counter();events=[]
    for r in rows:
        for o in r['placements']['delivered']:
            s=o['receive_line'];q=o['near_contact'];v=dict(id=r['shot']['id'],leg=o['leg'])
            v['paid']=bool(o['near_landed'])
            v['powered']=bool(v['paid'] and any(x['leg']==o['leg']+1 for x in r['placements']['delivered']))
            v['observed_common_depth']=s['xyz'] if s else None
            v['actual_contact']=q['ball'] if q else None
            if s:
                k=cell(s['xyz'][0],s['xyz'][2]);line[k]+=1
            if q:
                k=cell(q['ball'][0],q['ball'][2]);touch[k]+=1;paid[k]+=v['paid']
            events.append(v)
    return dict(receive_line_m=-1.10,fill_line_cells=dict(line),fill_contact_cells=dict(touch),
                paid_contact_cells=dict(paid),arrivals=events)


def summarize(stage,d,plan):
    if stage!='narrow':
        a=mixed.summary([mixed.ledger(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)])
        C=a['all']
        common=dict(delivered=C['scored_offers'],paid=C['paid'],answered=C['paid_and_powered'],
                    touched_fault=C.get('touch_fault',0),untouched=C.get('untouched',0),
                    far_failed_eligible=C.get('far_failure_on_legal_feed',0),
                    far_no_legal_feed=C.get('no_legal_feed',0),opening_paid=C['opening_paid'],
                    opening_delivered=C['opening_scored_offers'])
    else:
        with patch.object(narrow.t,'central_draw',t.narrower.assay.wider.wider.STOCK_DRAW):
            aa=[narrow.tally(r,'central') for r in d['rows']]
        C=Counter()
        for r in aa:
            r.pop('exact_inputs');C.update(r['counts'])
        own=[r['return_count'][0] for r in aa];far=[r['return_count'][1] for r in aa]
        a=dict(own=own,far=far,total=[sum(own),sum(far)],median=float(np.median(own)),all=dict(C),rows=aa,
               native_s=sum(r['time_s'] for r in aa),cpu_s=sum(r['runtime_cpu_s'] for r in d['rows']))
        common=dict(delivered=C['actual_far_delivery'],paid=C['paid'],answered=C['paid_and_powered'],
                    touched_fault=C['touched_fault'],untouched=C['untouched'],
                    far_failed_eligible=C['eligible_far_failed_delivery'],far_no_legal_feed=C['no_legal_feed'],
                    opening_paid=C['opening_paid'],opening_delivered=C['actual_far_opening'])
    scores=a['own'];q={}
    for c,r in zip(d['cards'],d['rows'],strict=True):
        s=plan['opening_roster'][str(c['id'])]['quartile'];v=q.setdefault(s,dict(games=0,delivered=0,returns=0,zeros=0,opens_paid=0))
        v['games']+=1;v['returns']+=r['score']['learner'];v['zeros']+=not r['score']['learner']
        first=next((e for e in r['placements']['delivered'] if e['leg']==0),None)
        v['delivered']+=first is not None;v['opens_paid']+=bool(first and first['near_landed'])
    near_decisions=[r['tt386'] for r in d['rows'] if 'tt386' in r]
    if near_decisions:
        med=[r['decisions_after_camera_cpu_s'][1] for r in near_decisions if r['decisions_after_camera_cpu_s'] is not None]
        direct=dict(n_real_issued_controls=sum(r['controls'] for r in near_decisions),
                    candidate_rollouts=sum(r['candidate_rollouts'] for r in near_decisions),
                    median_cpu_of_point_medians_ms=1000*float(np.median(med)) if med else None)
    else:direct=None
    return dict(**a,common=common,total_points=len(scores),zero=sum(s==0 for s in scores),
                five=sum(s>=5 for s in scores),ten=sum(s>=10 for s in scores),best=max(scores),
                terminations=dict(Counter(r['tt243']['stop'] for r in d['rows'])),
                by_requested_opening_quartile=q,phenotype=grade_faces(d['rows']),direct_command=direct)


def exact_transitions(a,b):
    p=paired(a,b);c=Counter();case={}
    for row in p['pairs']:
        for o in row['receipts']:
            if not o['strict_pre_strike_commands']:continue
            k='opening' if o['leg']==0 else 'later'
            c[k+'_exact']+=1
            z=o['paid'];h=o['paid_and_answered']
            if z[0]!=z[1]:
                label='gain' if z[1] else 'loss';c[k+'_'+label]+=1
                c[k+'_'+label+'_with_answer']+=h[1] if z[1] else h[0]
                case.setdefault(k+'_'+label,[]).append(dict(id=row['id'],**o))
    v=np.array([x['own'][1]-x['own'][0] for x in p['pairs']])
    return dict(**p,strict_changes=dict(c),cases=case,better=int(sum(v>0)),worse=int(sum(v<0)),tie=int(sum(v==0)),
                delta=v.tolist())


def report():
    plan=t.seal();course=_read(t.COURSE);history={}
    if course['protocol_sha256']!=_hash(t.PLAN):raise ValueError('Incorrect physical course')
    for b in course['blocks']:
        stage=b['stage'];f=t.ROOT/(stage+'.json.gz');d=t.L.h.finished(f,t.N[stage])
        if b['training_tape']!=_hash(f) or d['cards']!=plan['decks'][stage]['assessment']:
            raise ValueError('Only the real full carried practice contributes to acquisition')
        summary=summarize(stage,d,plan)
        credited=Counter()
        for physical,lessons in zip(summary['rows'],b['actual_history'],strict=True):
            if physical['id']!=lessons['id']:raise ValueError('Wrong physical history for credited lesson')
            offers={x['leg']:x for x in physical['observations'] if x['actual_delivered']}
            for o in lessons['observations']:
                if not o['teaching_credit']:continue
                q=offers[o['leg']]
                if not q['actual_paid'] or not q['actual_powered_answer']:
                    raise ValueError('A teaching count must have a complete actual next legal answer')
                credited.update({'credited':1,'invited_'+q['invitation']:1,'opening':o['leg']==0,'later':o['leg']>0,
                                 'strict_lower_path_or_contact':q['lower_or_contact'],
                                 'strict_upper_path_or_contact':q['upper_or_contact']})
        if credited['credited']!=b['teacher_authority'].get('actual_teacher_used_earned_powered',0):
            raise ValueError('An actual lesson ceased to be counted')
        summary['native_credited_lessons']=dict(credited)
        history[stage]=summary
    exams={}
    for stage in ('broad','narrow'):
        ds={};h={};s={}
        for role in ('entry','final') if course['full_course'] else ('entry',):
            v,h[role]=verify_assessment(stage,role,plan,t.ENTRY if role=='entry' else Path(course['endpoint']))
            ds[role]=v;s[role]=summarize(stage,v,plan)
        exams[stage]=dict(roles=s,source_hashes=h,paired=exact_transitions(ds['entry'],ds['final']) if 'final' in ds else None)
        print('TT427',stage,{k:(v['own'],v['total'],v['median'],v['zero'],v['common']) for k,v in s.items()},flush=True)
    r=dict(protocol_sha256=_hash(t.PLAN),course=course,actual_practice_by_block=history,assessments=exams)
    _write(t.ROOT/'results.json',r)
    return r


if __name__=='__main__':report()
