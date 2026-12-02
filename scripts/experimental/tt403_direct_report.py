"""Score all assigned points, identify the common physical openings, and preserve faults."""
from collections import Counter
import numpy as np
from . import tt403_direct_coverage as study
from .tt4_transfer_trial import _hash, _read, _write


def outcome(o):
    if o['near_landed']:
        return 'legal'
    return 'touched_fault' if o['near_contact'] else 'untouched'


def extent(values):
    arr=np.asarray(values)
    if not len(arr):return None
    return dict(n=len(arr),x=list(map(float,(arr[:,0].min(),arr[:,0].max()))),
                z=list(map(float,(arr[:,2].min(),arr[:,2].max()))))


def inspect(role):
    tape=study.ROOT/f'{role}.json.gz'
    d=_read(tape); stats=_read(study.ROOT/f'{role}.summary.json')
    if len(d['rows'])!=study.N:raise ValueError('Incomplete full-game panel')
    balls=[]; contacts=[]; openings=[]; total=Counter(); evidence=Counter(); failures=[]
    for c,r,scored in zip(d['cards'],d['rows'],stats['rows'],strict=True):
        physical=r['placements']['delivered']
        if len(physical)!=len(r['tt278']):raise ValueError('Missing observer sample')
        entry=dict(id=c['id'],offer=None)
        for o,obs in zip(physical,r['tt278'],strict=True):
            if o['leg']!=obs['leg']:raise ValueError('Offer/trace mismatch')
            grade=outcome(o); total[grade]+=1
            evidence[obs['proof_kind']]+=1
            if o['receive_line']:balls.append(o['receive_line']['xyz'])
            if o['near_contact']:contacts.append(o['near_contact']['ball'])
            if o['leg']==0:
                entry['offer']=dict(signature=obs['tt381']['actual_arrival_sha256'],grade=grade)
        openings.append(entry)
        for event in scored['observations']:
            if not event['actual_delivered']:
                failures.append(dict(id=c['id'],observation=event))
    return dict(hash=_hash(tape),scores=stats['own'],median=stats['median'],at_least_five=stats['at_least_five'],
                actual_outcomes=dict(total),opening={str(r["id"]):r["offer"] for r in openings},reach_proof=dict(evidence),
                measured_receiving_line=extent(balls),actual_contact_centers=extent(contacts),
                far_failure_on_eligible_feed=stats['all'].get('far_failure_on_legal_feed',0),
                no_legal_feed=stats['all'].get('no_legal_feed',0),all_undelivered_requests=failures,
                all_requests_ledger=f'{role}.summary.json')


def report():
    raw,relative=inspect('raw'),inspect('relative')
    transitions=Counter();differences=[]
    for i,a in raw['opening'].items():
        b=relative['opening'][i]
        if a is None and b is None:
            transitions['no_offer_in_either']+=1
        elif a and b and a['signature']==b['signature']:
            transitions[f"{a['grade']} to {b['grade']}"]+=1
        else:
            differences.append(i)
    differences_scores=np.asarray(relative['scores'])-raw['scores']
    result=dict(raw=raw,relative=relative,opening_transitions=dict(transitions),
                unpaired_openings=differences,
                full_game_improved=int(sum(differences_scores>0)),
                full_game_worsened=int(sum(differences_scores<0)),
                full_game_tied=int(sum(differences_scores==0)))
    _write(study.ROOT/'results.json',result)
    return result


if __name__=='__main__':
    report()
