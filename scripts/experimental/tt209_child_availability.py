"""Cheap necessary-neighbor screen for remembering actual failed child actions.

This uses archived public search position, issued references and three real
commands. Missing velocity/encoder channels are deliberately omitted, making
matches permissive; they are not certified deployable full-state neighbors.
"""
from pathlib import Path

import numpy as np

from . import tt209_action_local_credit as t
from .tt4_transfer_trial import _hash,_read,_write


def approaches(path):
    d=_read(path)
    rows=[]
    for i,(card,row) in enumerate(zip(d['cards'],d['rows'],strict=True)):
        actions=np.asarray(row['actions'])
        stride=np.asarray(row['motor_audit']['target_rate_limit_rad_s'])/(.8*60.)
        # These are issued-reference proxies, not inferred actual encoders.
        # Omitting hard-limit roundoff only affects the proxy at float noise.
        refs=np.asarray(d['ready'])+np.vstack((np.zeros(6),np.cumsum(actions*stride,axis=0)))
        for offer in row['placements']['delivered']:
            if not offer.get('near_bounce'):
                continue
            start=offer['far_contact']['step']
            end=(offer.get('near_contact') or {}).get('step',row['events'][-1]['step'])
            usable=[n for n in row['searches'] if start<=n['tick'] and n['tick']+t.K<=end and
                    n['tick']+t.K<=len(actions) and (n.get('chosen') or n.get('prepare'))]
            if not usable:
                continue
            note=usable[-1]
            tick=note['tick']
            u=actions[tick:tick+t.K,:5]
            if np.max(abs(u))<.05:
                continue
            rows.append(dict(slot=i,release=card['id'],leg=offer['leg'],paid=bool(offer['near_landed']),
                tick=tick,p=note['p'],reference=refs[tick,:5].tolist(),actual_rates=u.tolist(),
                selected_family=note.get('chosen') or note.get('prepare')))
    return rows


def run():
    training=approaches(t.START)
    held=approaches(t.BASE)
    failures=[r for r in training if not r['paid']]
    matches=[]
    counts=dict(cross_release_pairs=0,position_compatible=0,action_compatible=0,position_and_action=0)
    for test in held:
        found=[]
        for old in failures:
            if old['release']==test['release']:
                continue
            position=np.abs(np.asarray(old['p'])-test['p'])
            position_norm=float(np.linalg.norm(position/t.mpc.OPEN_NORM[:3]))
            ref=np.max(abs(np.asarray(old['reference'])-test['reference']))
            yes,rms,peak=t.close_actions(old['actual_rates'],np.asarray(test['actual_rates']))
            counts['cross_release_pairs']+=1
            counts['position_compatible']+=int(position_norm<=2.5)
            counts['action_compatible']+=int(yes)
            counts['position_and_action']+=int(position_norm<=2.5 and yes)
            # q and reference-lag bounds imply this necessary reference bound.
            if position_norm<=2.5 and ref<=t.BODY_MAX+t.LAG_MAX and yes:
                found.append(dict(training_release=old['release'],training_slot=old['slot'],leg=old['leg'],
                    position_delta=position.tolist(),reference_proxy_delta=float(ref),action_rms=rms,action_max=peak))
        if found:
            matches.append(dict(test=test,neighbors=found))
    result=dict(sources={str(p):_hash(p) for p in (t.START,t.BASE)},training_approaches=len(training),
        actual_failed_child_templates=len(failures),held_approaches=len(held),
        held_failed=sum(not r['paid'] for r in held),held_paid=sum(r['paid'] for r in held),
        cross_release_matches=len(matches),matched_future_failures=sum(not r['test']['paid'] for r in matches),
        matched_future_successes=sum(r['test']['paid'] for r in matches),matches=matches,
        failures=failures,filter_counts=counts,new_native_controls=0,
        limitation='Necessarycoarseavailabilityonlyforrecordedfinalactuallyissuedplans: positiondistanceusesprojectionofthealreadyfixedTT198normalizedqueryradius2.5; referenceproxybound.30isthesumofalreadyfixed.20qand.10lagbounds. Threecommandsusethefixed.12RMS/.30peaklimits. Noactualvelocitiesorencodersavailableinarchive, somatchesarenotcertifiedfullstateneighbors. Sourcefirst24failuresvsnext24existingTT204actualreceipts, same-releaseexcluded. MissingfullPV/body/lagchannelscanonlymakefullneighborhoodcertificationharder. Thisdoesnotenumerateunselectedfuturegeneratedcandidates. Nopredictorfit, nothresholdchosenfromoutcomes, nonewcontrolornativeavoidancegaininferred.')
    _write(t.ROOT/'child-neighbor-availability.json',result)
    print({k:v for k,v in result.items() if k not in ('sources','matches','failures','limitation')})


if __name__=='__main__':
    run()
