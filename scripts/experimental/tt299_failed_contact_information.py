"""Read-only census of already archived ordinary TT273 failed-contact information."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import gzip
import hashlib
import json
import math

import numpy as np


ROOT=Path('artifacts/tt299_failed_contact_information')
A=Path('artifacts')
PRACTICE=tuple(A/d/'live.json.gz' for d in ('tt287_ordinary_cell_learning','tt291_full_memory_course'))
PANEL={
    'TT278':(A/'tt278_fresh_cell_transfer',('before','after')),
    'TT287':(A/'tt287_ordinary_cell_learning',('before','after')),
    'TT291':(A/'tt291_full_memory_course',('before','after')),
    'TT294':(A/'tt294_earned_retention',('held-fifo','held-age_random','held-coverage')),
}
ECHO=A/'tt277_signed_echo'/'innovation.json'
ECHO_WIDE=A/'tt277_signed_echo'/'native-results.json'
CAL=A/'tt215_local_effect_support'/'inventory.json'
STEREO_DT=1./30.
CONTROL_DT=1./60.
MIN_ACTION_RMS=.04
MIN_EFFECT_AXIS_MPS=.25
# 250 mm/s gives ~100 mm offset over .4 s, on the scale of a usable
# outgoing margin. An independent optical uncertainty test is still necessary.


def load(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return json.load(f)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(x):
    s=json.dumps(x,separators=(',', ':'),sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(s).hexdigest()


def outgoing(e,o):
    h=o['near_contact']
    if h is None:
        return None
    return next((x for x in e if x['kind']=='separation'
                 and x.get('collider')=='learner_racket' and x['time']>=h['time']),None)


def incoming(e,o):
    f=o['far_contact']; b=o['near_bounce']
    depart=next(x for x in e if x['kind']=='separation' and x.get('collider')=='rival_racket'
                and f['time']<=x['time']<=b['time'])
    return digest([f,depart,b])


def elapsed(e,dep):
    """Scheduled stereo clocks; there are no claimed RGB detections in these tapes."""
    if dep is None:
        return None
    t=dep['time']
    end=next((x['time'] for x in e if x['time']>t and
            x['kind'] in ('bounce','net','contact','let','timeout','point')),None)
    if end is None:
        end=e[-1]['time']
    return dict(separation=t,next_event=end,full_free_flight_s=end-t,
                scheduled_30hz_between=[i for i in range(math.floor(t/STEREO_DT+1e-8)+1,
                         math.ceil(end/STEREO_DT-1e-8))])


def receipt(r,o):
    dep=outgoing(r['events'],o)
    return dict(id=r['shot']['id'],leg=o['leg'],paid=o['near_landed'],
                touched=o['near_contact'] is not None,
                departure=dep['velocity'] if dep is not None else None,
                opportunity=elapsed(r['events'],dep))


def practice():
    out={}
    for file in PRACTICE:
        d=load(file); missed=[]
        for r in d['rows']:
            for o in r['placements']['delivered']:
                if not o['near_landed']:
                    missed.append(receipt(r,o))
        out[file.parent.name]=dict(starts=len(d['rows']),
            legal_offers=sum(r['score']['opponent'] for r in d['rows']),missed=len(missed),
            paid=sum(r['score']['learner'] for r in d['rows']),touch_count=sum(x['touched'] for x in missed),
            separation_count=sum(x['departure'] is not None for x in missed),
            possible_freeflight_frames_at_least_two=sum(x['opportunity'] is not None and
                len(x['opportunity']['scheduled_30hz_between'])>=2 for x in missed),
            ordinary_raw_postimpact_rgb_archived=False,
            touch_miss_rows=[x for x in missed if x['touched']])
    return out


def matched_roles(a,b):
    if a['ready']!=b['ready'] or a['cards']!=b['cards']:
        raise ValueError('Nonidentical assigned body/launch/TT273 stream')
    group=dict(complete_starts=len(a['cards']),exact_receipts=0,exact_failure_receipts=0,
               exact_two_contacts_with_failure=0,first_changed_approach_with_two_contacts_and_failure=0)
    if len(a['rows'])!=len(b['rows']) or len(a['rows'])!=len(a['cards']):
        raise ValueError('Require complete assigned panels')
    rows=[]
    for i,(l,r) in enumerate(zip(a['rows'],b['rows'],strict=True)):
        id=a['cards'][i]['id']
        if l['shot']!=r['shot'] or l['shot']['id']!=id:
            raise ValueError('Archived measured launch differs between expected matched roles')
        ca,cb=l['actions'],r['actions']
        j=next((j for j,(u,v) in enumerate(zip(ca,cb)) if u!=v),None)
        if j is not None:
            t=j*CONTROL_DT
            pre=[[e for e in d['events'] if e['time']<=t+1e-9] for d in (l,r)]
            prefix_equal=digest(pre[0])==digest(pre[1])
        else:
            t=None;prefix_equal=None
        lookup={incoming(l['events'],q):q for q in l['placements']['delivered']}
        for v in r['placements']['delivered']:
            h=incoming(r['events'],v)
            old=lookup.get(h)
            if old is None:
                continue
            group['exact_receipts']+=1
            if old['near_landed'] and v['near_landed']:
                continue
            group['exact_failure_receipts']+=1
            x,y=receipt(l,old),receipt(r,v)
            if x['departure'] is None or y['departure'] is None:
                continue
            group['exact_two_contacts_with_failure']+=1
            h0, h1=old['near_contact']['time'], v['near_contact']['time']
            bounce=v['near_bounce']['time']; far=v['far_contact']['time']
            last=math.floor(min(h0,h1)/CONTROL_DT+1e-8)
            same_root=(prefix_equal and t is not None and far<=t<min(h0,h1)
                       and last>j and old['leg']==v['leg'])
            shift=np.asarray(y['departure'])-np.asarray(x['departure'])
            row=dict(id=id,before_leg=old['leg'],after_leg=v['leg'],incoming=h,
                     paid=[x['paid'],y['paid']],start_same_measured_card=True,
                     common_event_and_command_prefix=prefix_equal,first_changed_control=j,
                     first_physical_far_contact=far,legal_bounce=bounce,touches=[h0,h1],
                     first_change_on_named_approach=bool(same_root),
                     outgoing=[x['departure'],y['departure']],signed_delta_mps=shift.tolist(),
                     raw_public_postcontact_label_for_each_arm=False,
                     scheduled_30hz_counts=[len(z['opportunity']['scheduled_30hz_between']) for z in (x,y)])
            if same_root:
                actual=np.asarray(cb[j:last])[:,:5]-np.asarray(ca[j:last])[:,:5]
                row.update(common_controls=len(actual),normalized_action_rms=float(np.sqrt(np.mean(actual**2))),
                           first_signed_command_delta=actual[0].tolist(), signed_mean_rate_delta=actual.mean(0).tolist(),
                           native_material=bool(np.max(abs(shift))>=MIN_EFFECT_AXIS_MPS),
                           actual_excitation=bool(np.sqrt(np.mean(actual**2))>=MIN_ACTION_RMS))
                group['first_changed_approach_with_two_contacts_and_failure']+=1
            rows.append(row)
    return group,rows


def camera():
    """Only explicitly audited public outputs count as actual optical information here."""
    d=load(ECHO)
    fits=d['fits']
    observed=[r for r in fits.values() if r['fit']['kind']=='observed_deflection']
    echoes=[]
    for name,r in fits.items():
        if r['fit']['kind']!='observed_deflection':
            continue
        f=r['fit'];t=r['truth_for_audit']
        bounds=np.asarray(f['outbound_interval'])
        error=(np.asarray(f['outbound'])-np.asarray(t['true_after'])).tolist() if t['true_after'] is not None else None
        echoes.append(dict(mode=name,observer_s=f['available_s'],photos=f['post_photos'],
                    optical=f['outbound'],native_for_grading=t['true_after'],
                    signed_error_mps=error,optical_interval_width_mps=np.ptp(bounds,axis=0).tolist()))
    err=np.asarray([abs(np.asarray(r['signed_error_mps'])) for r in echoes if r['signed_error_mps'] is not None])
    return dict(dataset='TT277 fixed diagnostic physical scout, not an independent ordinary failure cohort',
                detected_contacts=len(observed),
                false_departures=sum(not r['truth_for_audit']['physical_contact'] for r in observed),
                release_units=1,all_branches=len(fits),post_photos=[r['photos'] for r in echoes],
                absolute_axis_errors_p90=np.quantile(err,.9,axis=0).tolist(),
                observed_departures=echoes,
                caveat='Summary of the seven richly logged scout contacts, not a release-held sensor estimate. '
                       'The 30 Hz ordinary TT273 course runner saves issued controls, referee entries and selected '
                       'search history, not independently timestamped stereo detections of both sides of a contact. '
                       'Processed live tracker summaries do not certify new image observations or a sign-blind fit.')


def run():
    panels={}; all_rows=[]; pinned=[*PRACTICE,ECHO,ECHO_WIDE,CAL]
    for name,(folder,roles) in PANEL.items():
        paths={k:folder/(k+'.json.gz') for k in roles}
        pinned.extend(paths.values())
        d={k:load(path) for k,path in paths.items()}
        group={}
        for x,y in combinations(roles,2):
            summary,rows=matched_roles(d[x],d[y])
            group[x+'--'+y]=dict(summary=summary,rows=rows)
            all_rows.extend(rows)
        panels[name]=group
    roots=[r for r in all_rows if r['first_change_on_named_approach']]
    material=[r for r in roots if r['native_material'] and r['actual_excitation']]
    grouping=defaultdict(list)
    for r in material:
        grouping[r['id']].append(r['incoming'])
    out=dict(scope='read-only archived ordinary TT273 actions, placements and events, no plant, capture, '
              'simulator truth as learner labels, new draw or alteration',
             thresholds=dict(normalized_approach_RMS=MIN_ACTION_RMS,nominal_axis_effect_mps=MIN_EFFECT_AXIS_MPS,
                interpretation='Excitation below .04 RMS is less than the .057–.097 observed TT221 probes. '
                '.25 m/s is about .10 m spatial movement in .4 s. These set inventory thresholds, not proofs of '
                'robust controllability, legal clearance, timing, output accuracy or choice. For a prospective '
                'optical label also require separated onset-sensitivity intervals on its relevant axis, '
                'larger than twice the calibrated held axis error if that is larger.'),
             practice=practice(),static_panels=panels,
             pairs=dict(ordinary_pair_rows_with_failed_and_two_contacts=len(all_rows),
                same_approach_prefix_rows=len(roots),material_rows=len(material),
                material_distinct_releases=len(grouping),
                releases_and_exact_flights={i:sorted(set(v)) for i,v in sorted(grouping.items())},
                all_material_releases_are_geometric_native_upper_support_only=True,
                independently_deployable_signed_labels_on_both_motion_branches=sum(
                    r['raw_public_postcontact_label_for_each_arm'] for r in material)),
             separate_camera_control=camera(),
             hashes={str(p):sha(p) for p in pinned})
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'inventory.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    return out


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    q=run()
    print(q['pairs'])
