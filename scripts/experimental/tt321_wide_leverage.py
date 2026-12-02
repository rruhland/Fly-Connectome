"""Count actual wide failures by the last issued-controller search diagnostics."""
from collections import Counter
from pathlib import Path

from .tt4_transfer_trial import _hash, _read, _write
from .tt258_matched_receives import arrival

ROOT=Path('artifacts/tt321_relative_feedback')
EVIDENCE=ROOT/'wide-evidence.json'
ROLES={
    'tt287_ordinary_cell_learning':('before','after'),
    'tt291_full_memory_course':('origin','before','after'),
    'tt297_frozen_reproduction':('fifo',),
    'tt307_carried_transfer':('before','after'),
    'tt314_low_course':('ordinary-after',),
}


def slates(row,i):
    o=row['placements']['delivered']; hit=o[i]['near_contact']
    start=o[i]['far_contact']['time']; stop=(hit['time'] if hit else
             o[i+1]['far_contact']['time'] if i+1<len(o) else row['events'][-1]['time'])
    return [n for n in row['searches'] if start<=n['tick']/60<=stop]


def strong(note):
    return bool(note.get('chosen') and note.get('robust')==2)


def report():
    counter=Counter();role_summary=[];misses=[];exact_scored=Counter()
    for folder,roles in ROLES.items():
        for role in roles:
            f=ROOT.parent/folder/(role+'.json.gz');d=_read(f);c=Counter()
            for card,row in zip(d['cards'],d['rows'],strict=True):
                c['points']+=1;offers=row['placements']['delivered']; c['no_offers']+=not offers
                c['longest']=max(c['longest'],row['score']['learner'])
                if len(offers)!=row['score']['opponent'] or sum(o['near_landed'] for o in offers)!=row['score']['learner']:
                    raise ValueError('Physical score and delivery ledger differ')
                for i,o in enumerate(offers):
                    status='paid' if o['near_landed'] else 'touched_fault' if o['near_contact'] else 'untouched'
                    if o['leg']!=i:
                        raise ValueError('Noncontiguous legal receiving ledger')
                    s=slates(row,i); chosen=[n for n in s if n.get('chosen')]; any_strong=any(map(strong,chosen))
                    grade='last_strong' if chosen and strong(chosen[-1]) else 'last_weak' if chosen else 'no_chosen'
                    h=arrival(row['events'],o)
                    c['actual_legal_offers']+=1;c[status]+=1;c[f'{status}/{grade}']+=1
                    exact_scored[h,status]+=1
                    if status!='paid':
                        c['miss_with_any_search']+=bool(s);c['miss_with_no_strong_anywhere']+=not any_strong
                        misses.append(dict(role=f'{folder}/{role}',release=card['id'],leg=i,incoming_sha256=h,
                           outcome=status,n_calls=len(s),last_grade=grade,ever_accepted_robust_two=any_strong,
                           first_three_actual_slate_strength=[strong(n) for n in s[:3]],
                           actual_contact=o['near_contact']))
            counter.update({k:v for k,v in c.items() if k!='longest'}); counter['longest']=max(counter['longest'],c['longest'])
            role_summary.append(dict(tape=str(f),sha256=_hash(f),counts=dict(c)))
    result=dict(roles=role_summary,total=dict(counter),actual_misses=misses,
        distinct_arrival_count=len({h for h,_ in exact_scored}),
        distinct_miss_arrival_count=len({q['incoming_sha256'] for q in misses}),
        distinct_miss_arrival_status_count=len({(q['incoming_sha256'],q['outcome']) for q in misses}),
        scope='Finite prereflected ordinary archive by role, not independent repeated arrivals. End of the offer is a '
              'retrospective native evaluation boundary. A future actor cannot use the last observed candidate as an early gate. '
              'No acceptance anywhere is a shortage of options from the current controller, not unattainability.')
    ROOT.mkdir(parents=True,exist_ok=True); _write(EVIDENCE,result)
    print(result['total'],flush=True)
    return result


if __name__=='__main__':
    report()
