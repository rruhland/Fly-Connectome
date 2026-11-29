"""Compare actual matched root admissions, referee scores and independently replay any gain."""
import argparse
from . import tt217_phase_admission as trial
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

OUT=trial.ROOT/'summary.json'


def first_difference(base,r):
    a,b=base['actions'],r['actions']
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None if len(a)==len(b) else min(len(a),len(b)))


def report():
    p=trial.seal();d=_read(trial.OUT)
    if d['plan']!=_hash(trial.PLAN):raise ValueError('Changed native transfer ledger')
    cases=[];gains=[];losses=[]
    for case in d['rows']:
        s=case['spec'];m=case['arms'];summary={}
        if not m:continue
        a=m['stock']
        start=a['placements']['delivered'][0]
        for name,r in m.items():
            if any(digest_json(r['placements']['delivered'][0][k])!=digest_json(start[k]) for k in (
                'near_bounce','far_contact','receive_line')):
                raise ValueError('False exact-incoming candidate comparison')
            q=[x for x in r['search'] if x['admitted']]
            hit=r['placements']['delivered'][0]['near_contact']
            dep=next((x for x in r['events'] if hit and x['kind']=='separation' and
                      x.get('collider')=='learner_racket' and x['time']>=hit['time']),None)
            summary[name]=dict(paid=r['paid'],answered=r['answered'],actual_command_change=first_difference(a,r),
                         admission=[dict(tick=x['tick'],slot=x['slot'],nominal_search=x['ordinary_result'],
                                    chosen_same_root=x['exact_nominee_selected'],nominal_seen=x.get('nominal_seen'),
                                    compensated=x.get('public_descent_compensated',False)) for x in q],
                         blade_touch=r['contacts'],departure=None if dep is None else dep['velocity'])
        for k in ('mounted','centered'):
            x='phase-'+k;y='old-'+k
            if x in m and y in m:
                candidate=m[x]
                if s['role']=='low' and not a['paid'] and not m[y]['paid'] and candidate['paid'] and candidate['answered']:
                    gains.append(dict(id=s['id'],mode=x,cohort=s['cohort']))
                if s['role']=='routine' and a['paid'] and not candidate['paid']:
                    losses.append(dict(id=s['id'],mode=x))
        cases.append(dict(id=s['id'],cohort=s['cohort'],role=s['role'],results=summary))
    status=dict(plan=_hash(trial.PLAN),source=_hash(trial.OUT),complete=d.get('complete',False),
           aborted_no_support=d.get('aborted_no_support',False),cases=cases,gains=gains,routine_losses=losses,
           qualifies=bool(gains and not losses and d.get('complete')),cpu_s=d['cpu_s'])
    _write(OUT,status)
    print('gains',gains,'routine losses',losses,flush=True)
    return status


def verify():
    g=report()
    if not g['gains']:return
    plan=trial.seal();d=_read(trial.OUT)
    out=[]
    with trial.court.enabled(cameras=False),trial.parent.MP.centered(
        trial._read(trial.S.PLAN)['ready']['center']):
        a=trial.parent.MP.arena(width=64,height=48)
        try:
            guard=trial.court.GripClearance(a.model,stock=True)
            for mark in g['gains']:
                row=next(v for v in d['rows'] if v['spec']['id']==mark['id'])
                c=row['spec']['card']
                for k in ('stock',mark['mode']):
                    r=row['arms'][k]
                    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                    trial.court.guarded(a,guard)
                    for u in r['actions']:
                        a.exchange(u,trial.parent.MP.FAR_COMMAND)
                    p=a.point_placements();cad=a.clearance_result()
                    if digest_json(a.events)!=digest_json(r['events']) or cad['penetration_samples'] or                        digest_json(p)!=digest_json(r['placements']):
                        raise ValueError('Independent native same-arrival transfer replay changed')
                    out.append(dict(id=c['id'],role=k,score=trial.court.audit(a.events,opening_side=1),
                               clearance=cad,actual_answer=p['delivered'][1]['near_bounce'] if len(p['delivered'])>1 else None))
        finally:a.close()
    _write(trial.VERIFY,dict(plan=_hash(trial.PLAN),source=g['source'],rows=out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('report','verify'))
    {'report':report,'verify':verify}[p.parse_args().stage]()
