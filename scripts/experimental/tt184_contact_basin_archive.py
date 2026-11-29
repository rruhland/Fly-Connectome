"""Screen archived natural stock-wing returns for a low-cost contact-basin pilot."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import dist
from pathlib import Path

ROOT = Path('artifacts/tt184_contact_basin')
CORPUS = Path('artifacts/tt150_paid_center/corpus-expanded.protocol.json')
OUT = ROOT/'archive-feasibility.json'
DISTANCE = .058


def read(p):
    b = Path(p).read_bytes()
    return json.loads(gzip.decompress(b) if Path(p).suffix == '.gz' else b), sha256(b).hexdigest()


def stable(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def project(o):
    x,y,z=o['xyz'];vx,vy,vz=o['velocity']
    dy=-1.53-y
    dt=dy/(.98*vy)
    return x+dy*vx/vy,z+dt*vz-4.905*dt*dt


def check():
    d,de=read(CORPUS)
    cases={}
    for spec in d['sources']:
        f=Path(spec['source'])
        raw,h=read(f)
        if h!=spec['sha256'] or raw['ready']!=d['ready'] or len(raw['rows'])!=len(raw['cards']):
            raise ValueError('Published ordinary corpus source no longer matches')
        for ix,(c,r) in enumerate(zip(raw['cards'],raw['rows'],strict=True)):
            legs={o['leg']:o for o in r['placements']['delivered']}
            for j,o in legs.items():
                if not o.get('receive_line') or not o.get('far_contact') or not o.get('near_bounce'):
                    continue
                x,z=project(o['receive_line'])
                if abs(x)<.10 or z>=1.:
                    continue
                n=o.get('near_contact')
                answer=bool(o['near_landed'] and legs.get(j+1) and legs[j+1].get('near_bounce'))
                t=o['near_bounce']['time']
                when=None if n is None else n['time']
                upper=None if n is None else dist(n['location'],n['racket'])
                item=dict(release=c['id'],game=ix,leg=j,source=str(f),flight_digest=stable([o['far_contact'],o['near_bounce']]),
                          x=x,height=z,velocity=o['receive_line']['velocity'],natural_paid=bool(o['near_landed']),
                          actual_reply=answer,contact_norm_upper_m=upper,contact_location=None if not n else n['location'],
                          far_s=o['far_contact']['time'],bounce_s=t,contact_s=when,
                          after_bounce_usable_ms=None if n is None else (when-t)*1000.,
                          first_opening=j==0)
                z0=cases.setdefault(item['flight_digest'],[])
                z0.append(item)
        del raw
    unique=[];qualified=[]
    for h,items in cases.items():
        best=min(items,key=lambda r:(not r['actual_reply'], not r['natural_paid'], r['contact_norm_upper_m'] if r['contact_norm_upper_m'] is not None else 1.,
                                     r['source'],r['game']))
        good=any(r['actual_reply'] and r['contact_norm_upper_m'] is not None and r['contact_norm_upper_m']<=DISTANCE for r in items)
        if good:qualified.append(best)
        unique.append(best)
    order=lambda z:(z['x']>0,z['height'],z['release'],z['leg'])
    qualified.sort(key=order)
    roster=Counter()
    for r in qualified:
        tag='left' if r['x']<0 else 'right'
        roster[f'{tag}_interior']+=1
        roster[f'{tag}_deeper_than_.98']+=r['height']<.98
        roster[f'{tag}_redraw_eligible_prior_leg']+=not r['first_opening']
        roster[f'{tag}_at_least_145ms_postbounce']+=r['after_bounce_usable_ms']>=145.
    rough_fail=[r for r in unique if not r['natural_paid'] and r['contact_norm_upper_m'] is not None]
    p=dict(schema='tt184-low-wing-archive-v1',corpus_sha256=de,natural_source_releases=len({r['release'] for r in unique}),
           unique_low_wing_flights=len(unique),counts=dict(paid=sum(r['natural_paid'] for r in unique),
           answered=sum(r['actual_reply'] for r in unique),interior_upper=len(qualified),
           interior_releases=len({r['release'] for r in qualified}),touched_misses=len(rough_fail),**roster),
           qualification='Uses original stock only. Three-dimensional distance from archived physical contact point to actual '
                         'racket center bounds planar radius from above. This guarantees radius<=distance if geometry is consistent, '
                         'but cannot certify true face orientation; that requires actual contact replay. Point-arrival '
                         'classes use both x,z projected at y=-1.53. Next actual legal far return is required. '
                         'Archived contact clock is feasibility/evaluation only, never a deployable feature.',
           interior=qualified,touched_misses=sorted(rough_fail,key=order))
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(p,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(p['counts'],indent=2),flush=True)
    for r in qualified:
        print(r['release'],r['leg'],round(r['x'],3),round(r['height'],3),round(r['contact_norm_upper_m']*1000,1),
              round(r['after_bounce_usable_ms']),r['source'].split('/')[-2],flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.parse_args()
    check()
