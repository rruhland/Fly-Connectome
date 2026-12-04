"""Reissue the archived commands on distinct actual signed outcomes, without a near actor."""
from argparse import ArgumentParser
import os

from . import tt498_physical_course as course
from . import tt498_course_audit as audit
from . import tt462_streak_witness as native
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


def run():
    s=course.seal();C=_read(course.CUT);A=_read(course.AUDIT);e=_read(course.BASE);t=_read(course.BRANCH)
    control={int(q['key']):q for q in e['rows']};branch={q['key']:q for q in t['rows']}
    gained=[g for g in A['summary']['choices']['learned'] if g['new_powered']]
    lost=[g for g in A['summary']['choices']['learned'] if g['lost_legal']]
    P=[]
    ready=_read(course.P.raw.source.PLAN)['ready'];selection=sorted([*gained,*lost],key=lambda q:q['id']);
    with native.court(ready) as (a, clearance):
        for g in selection:
            i,j=g['id'],g['option']; c=control[i];cuts=next(x for x in A['acquired'] if x['id']==i);z=next(v for v in C['picks'] if v['id']==i);
            other=max(cuts['options'],key=lambda x:x['row']['point_legal'])['row']['option'];
            rows=[('raw',c),('chosen',branch[f'{i}/{j}'])];
            if g['new_powered'] and j!=other:rows.append(('other_earned',branch[f'{i}/{other}']));
            N={};labels={};q0=c['row']['record'];
            for key,d in rows:
                r=d['row']['record'];card=d['card'];shot=s['shots'][str(i)];
                if key!='raw':course.model.enrolled.bridge(q0,r,z,course.W.LATE)
                w=dict(card=card,shot=shot,actions=r['actions'],events=r['events'],placements=r['placements']);
                with course.P.raw.local.partner.enabled([]):N[key]=native.replay_point(a,clearance,w,'tt498-'+key)
                o=rally_outcomes(r['events']);labels[key]=dict(legal=o[g['leg']]['legal'],powered=o[g['leg']]['powered'],total=sum(x['legal'] for x in o))
                if N[key]['stats']['near']!=labels[key]['total']:raise ValueError('Score changed when independently replayed')
            P.append(dict(id=i,receipt=g['leg']+1,chosen_option=j,grades=labels,proof=N,
                          cad_all_clear=all(x['clearance']['clear'] for x in N.values())))
    r=dict(scope='Training evidence of earned improvement and collateral loss, not a fresh deployed learner',
           baseline=_hash(course.BASE),alternatives=_hash(course.BRANCH),rows=P)
    _write(course.ROOT/'native-practice-witness.json',r);return r


def examine():
    R=_read(audit.RESULT);rows=_read(course.EXAM)['rows'];card=course.seal();prepared={q['key']:q for q in rows}
    all_cases=R['exam']['persistence']['cases'];gains=[r for r in all_cases if r['score'][1]>r['score'][0]]
    if not gains:return None
    j=max(gains,key=lambda q:(any(x['own_legal']==[False,True] for x in q['same']),q['score'][1]-q['score'][0]));
    i=j['id'];ready=_read(course.P.raw.source.PLAN)['ready'];P={};
    with native.court(ready) as (a,clearance):
        for k in ('raw','persistence'):
            d=prepared[f'{i}/{k}'];r=d['row']['record'];x=dict(card=d['card'],shot=card['shots'][str(i)],actions=r['actions'],events=r['events'],placements=r['placements']);
            with course.P.raw.local.partner.enabled([]):P[k]=native.replay_point(a,clearance,x,'tt498-exam-'+k)
        if [P[k]['stats']['near'] for k in P]!=j['score']:raise ValueError('Exam receipt did not independently reissue')
    r=dict(scope='Prospective physical control full-game gain, not evidence for the revised predictor',
           native=_hash(course.EXAM),comparison=j,proofs=P,all_clear=all(z['clearance']['clear'] for z in P.values()));
    _write(course.ROOT/'native-exam-witness.json',r);return r


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=4);a=p.parse_args()
    os.sched_setaffinity(0,{a.core});r=run();print([(q['id'],q['grades'],q['cad_all_clear']) for q in r['rows']],flush=True)
    if audit.RESULT.exists():print('TT498 physical fresh witness',examine()['comparison'],flush=True)
