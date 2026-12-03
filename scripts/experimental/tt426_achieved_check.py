"""Retrieve actual held stereo goal distances without changing controllers or games."""
import numpy as np

from . import tt426_achieved_history as t
from .tt4_transfer_trial import _hash,_read,_write


def arrival(row,leg):
    return next((r for r in row['placements']['delivered'] if r['leg']==leg),None)


def measured(row,tick,contact):
    if contact is None:return None
    samples=[(o[0],None if o[1] is None else o[1][:3]) for o in row['tt386']['sensor'][tick:tick+66]]
    o=t.optics.describe(samples,tick)
    fit=t.descriptor(o)
    if fit is None or not fit[-2] or not fit[-1] or not -.010<=o['clock']*t.DT-contact['time']<=.240:
        return None
    return fit


def run():
    cert={}
    for k in ('wider','mixed'):
        aa=t.L.h.finished(t.ROOT/f'{k}-history.json.gz',t.N)
        zz=t.L.h.finished(t.ROOT/f'{k}-learned.json.gz',t.N)
        cases=[]
        for a,z,c in zip(aa['rows'],zz['rows'],zz['cards'],strict=True):
            left=arrival(a,0);right=arrival(z,0)
            if left is None or right is None:continue
            if t.L.h.arrival(a['events'],left)!=t.L.h.arrival(z['events'],right):continue
            stop=(right['near_contact'] or {'time':right['near_bounce']['time']+.55})['time']
            s=next((v for v in z['tt426']['goals'] if
                    right['near_bounce']['time']-.1<=v['clock']*t.DT<=stop),None)
            m=n=None
            if s:
                m=measured(a,s['clock'],left['near_contact']);n=measured(z,s['clock'],right['near_contact'])
            goal=np.asarray(s['goal']) if s else None
            def error(actual):
                if actual is None:return None
                # Difference in achieved xz at the second plane in metric units.
                return float(np.linalg.norm((actual[2:4]-goal[2:4])*[.24,.23]))
            cases.append(dict(id=c['id'],selected=bool(s),paid=[left['near_landed'],right['near_landed']],
                              original_error_m=error(m),conditioned_error_m=error(n)))
        pairs=[v for v in cases if v['original_error_m'] is not None and v['conditioned_error_m'] is not None]
        e=np.asarray([[v['original_error_m'],v['conditioned_error_m']] for v in pairs])
        cert[k]=dict(exact=len(cases),selected=sum(v['selected'] for v in cases),
                     paired_complete_planes=len(pairs), median_error_m=np.median(e,axis=0).tolist() if len(e) else None,
                     closer=int(np.sum(e[:,1]<e[:,0])) if len(e) else 0, cases=cases)
    _write(t.ROOT/'held-optical-compliance.json',dict(policy=_hash(t.MODEL),tapes=cert))
    print({k:{x:y for x,y in v.items() if x!='cases'} for k,v in cert.items()})


if __name__=='__main__':run()
