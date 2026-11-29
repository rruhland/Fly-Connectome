"""Count evidence for a causal direct motor correction before any new rollouts."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from itertools import product
from pathlib import Path

ROOT=Path('artifacts/tt171_contrastive_motor')
TT150=Path('artifacts/tt150_paid_center/corpus-expanded.protocol.json')
OUT=ROOT/'archive-audit.json'
MORE=tuple(Path('artifacts')/s for s in (
    'tt151_motor_consolidation/boundary.json.gz',
    'tt151_motor_consolidation/surprise.json.gz',
    'tt151_motor_consolidation/thinned.json.gz',
    'tt158_continue_short_practice/live.json.gz',
))
DT=1/60.
MIN_RELEASES=12


def stable(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    b=Path(path).read_bytes()
    doc=json.loads(gzip.decompress(b) if Path(path).suffix=='.gz' else b)
    return doc,sha256(b).hexdigest()


@lru_cache(maxsize=3)
def cached(file):
    return read(file)[0]


def first_delta(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)


def match_keys(c):
    return tuple(c.get(k) for k in ('id','seed','reply_seed','opening','profile'))


def events(row,t):
    return [e for e in row['events'] if e['time']<=t+1.e-8]


def near_offer(row,i):
    return next(o for o in row['placements']['delivered'] if o['leg']==i)


def pair(winner,loser):
    d1,d0=(cached(r['file']) for r in (winner,loser))
    i,j=(r['game'] for r in (winner,loser))
    c1,c0=d1['cards'][i],d0['cards'][j]
    a,b=d1['rows'][i],d0['rows'][j]
    near1,near0=near_offer(a,winner['leg']),near_offer(b,loser['leg'])
    if d1['ready']!=d0['ready'] or c1['id']!=c0['id'] or a['shot']!=b['shot']:
        return dict(admission='different start',paid=winner,miss=loser)
    t=first_delta(a['actions'],b['actions'])
    if t is None:
        return dict(admission='no distinct signed control',paid=winner,miss=loser)
    wall=t*DT
    identical=events(a,wall)==events(b,wall)
    t_far=near1['far_contact']['time']
    far_end=next((e['time'] for e in a['events'] if e['kind']=='separation'
                  and e.get('collider')=='rival_racket' and e['time']>=t_far-1.e-8),None)
    req1=a['placements']['requested'][:winner['leg']+1]
    req0=b['placements']['requested'][:loser['leg']+1]
    latch=near1['near_contact']['time'] if near1['near_contact'] else None
    if latch is None:
        raise ValueError('Scored point without measured own strike')
    prior_contact=near0['near_contact']
    earliest=min(latch,prior_contact['time'] if prior_contact else latch)
    effect=[p-q for p,q in zip(a['actions'][t],b['actions'][t],strict=True)]
    entry=dict(paid=winner,miss=loser,tick=t,first_rate_delta=effect,first_rate_peak=max(abs(v) for v in effect[:5]),
               far_contact=t_far,far_separation=far_end,bounce=near1['near_bounce']['time'],
               time_before_first_either_paddle_ms=(earliest-wall)*1000,
               exact_events_to_cut=identical,exact_card_stream=match_keys(c1)==match_keys(c0),
               same_initial_installed_optic=d1.get('optical_sha256')==d0.get('optical_sha256'),
               both_near_touch=bool(prior_contact),same_requests_through_arrival=req1==req0,
               same_receive_line=near1.get('receive_line')==near0.get('receive_line'),
               search_at_cut=[any(s['tick']==t for s in r.get('searches',[])) for r in (a,b)],
               signed_rates_sha256=[stable(r['actions'][t:t+5]) for r in (a,b)])
    if far_end is None or wall<far_end-1.e-8:
        reason='already diverged before far separation'
    elif earliest<=wall+1.e-8:
        reason='not before either learner impact'
    elif not identical or not entry['exact_card_stream'] or req1!=req0:
        reason='commands alone do not pin the attained state'
    elif not entry['same_initial_installed_optic']:
        reason='different ordinary optical provider'
    else:
        reason='exact causal action prefix'
    return dict(entry,admission=reason)


def catalog():
    plan,pin=read(TT150)
    source={z['source']:dict(z,scope='tt150') for z in plan['sources']}
    for q in MORE:
        if not q.is_file():
            raise ValueError('A prespecified extension archive is missing')
        _,checksum=read(q)
        source[str(q)]=dict(source=str(q),sha256=checksum,scope='newer')
    hashes=defaultdict(list)
    all_fixed=Counter()
    for f,s in source.items():
        doc,h=read(f)
        if s['sha256']!=h or doc['ready']!=plan['ready'] or len(doc['rows'])!=len(doc['cards']):
            raise ValueError(f'Changed or incomplete original regulation source {f}')
        all_fixed['games']+=len(doc['rows'])
        for ix,(c,r) in enumerate(zip(doc['cards'],doc['rows'],strict=True)):
            for o in r['placements']['delivered']:
                if o.get('far_contact') is None or o.get('near_bounce') is None:
                    continue
                sig=stable({k:o[k] for k in ('far_contact','near_bounce')})
                hashes[sig].append(dict(file=f,game=ix,leg=o['leg'],release=c['id'],
                                        paid=bool(o['near_landed']),measured=o.get('receive_line') is not None))
                all_fixed['all_delivered']+=1
        del doc
    result=[]
    primary=[]
    counter=Counter()
    for sig,items in hashes.items():
        wins=[o for o in items if o['paid']]
        losses=[o for o in items if not o['paid']]
        if not wins or not losses:
            continue
        z=any(o['measured'] and source[o['file']]['scope']=='tt150' for o in wins)
        z &= any(o['measured'] and source[o['file']]['scope']=='tt150' for o in losses)
        if z:primary.append(sig)
        choices=[pair(a,b) for a,b in product(wins,losses)]
        counter.update(e['admission'] for e in choices)
        elite=[k for k in choices if k['admission']=='exact causal action prefix']
        # One unit of evidence per physically exact receive. Favor later
        # divergences to reduce the number of uncontrolled future controls.
        ordered=sorted(elite,key=lambda x:(-x['tick'],x['paid']['game'],x['miss']['game'],
                                          x['paid']['file'],x['miss']['file']))
        result.append(dict(fingerprint=sig,archive_members=items,primary_tt150_measured=bool(z),
                           pairs=choices,best=ordered[0] if ordered else None))
    good=[r for r in result if r['best'] is not None]
    ids=sorted({r['best']['paid']['release'] for r in good})
    good_motion=[r for r in good if r['best']['first_rate_peak']>=.04 and
                                 r['best']['time_before_first_either_paddle_ms']>=50.]
    traces={r['best']['paid']['release'] for r in good_motion}
    split_order=sorted(traces,key=lambda k:stable(['tt171-independent-split',k]))
    held=set(split_order[:4]) if len(split_order)>=MIN_RELEASES else set()
    output=dict(schema='tt171-archived-causal-contrast-v1',tt150_manifest_sha256=pin,sources=source,
                scope='One physical fingerprint uses exact far strike and exact near table bounce including native times. '
                      'Contrast only literal own return flips. For direct residual eligibility require exact same launch, '
                      'card stream, complete action and event prefix, and first changed command after native far separation '
                      'and strictly before either first own impact. This is archived forensic evidence, not evidence that '
                      'both capture routines have already independently reproduced the RGB pixels. Keep different already '
                      'attained bodies as opportunity evidence but not a signed direct command label.',
                counts=dict(all_fixed,all_distinct_fingerprints=len(hashes),primary_measured_mixed=len(primary),
                    mixed=len(result),pair_admission=dict(counter),causal_fingerprints=len(good),
                    causal_distinct_release_count=len(ids),practical_fingerprints=len(good_motion),
                    practical_distinct_release_count=len(traces)), groups=result, releases=ids,
                next_gate=dict(minimum_releases=MIN_RELEASES,min_early_rate_delta=.04,min_control_lead_ms=50.,
                    holdout_ids=sorted(held),train_ids=[q for q in split_order if q not in held],
                    enough_for_causal_readout=bool(held)))
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(output['counts'],indent=2),flush=True)
    for k in good:
        r=k['best']; print(r['paid']['release'],r['tick'],round(r['first_rate_peak'],3),
                          round(r['time_before_first_either_paddle_ms']),r['search_at_cut'],k['primary_tt150_measured'],flush=True)
    return output


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    catalog()
