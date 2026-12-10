"""Read actual precontact encoder rank without making a new native decision."""
import numpy as np

from . import tt544_flight_restoration as e
from .tt4_transfer_trial import _read,_write


def run():
    p=e.check();mapper=e.motor.body.body()[0];out=[]
    for c in p['cases']:
        if c['role']=='natural':continue
        d=_read(e.ROOT/f"case-{c['index']:02d}.json.gz")
        if d['status']!='resolved':
            out.append(dict(case=c,status=d['status']));continue
        groups=d['options'];traces={k:{z['t']:z for z in o['rows']} for k,o in groups.items()}
        contacts=[o['placements']['delivered'][c['leg']]['near_contact'] for o in groups.values()]
        rg=e.local(d)
        datum=dict(case=c,status='resolved',action_singular=rg['spanned'],
                   optical_singular=None if rg['Y'] is None else np.linalg.svd(rg['Y'],compute_uv=False).tolist(),
                   branch_first_legal=sum(o['outcome']['legal'] for o in groups.values()),
                   branch_next_legal=sum(bool(o['next'] and o['next']['legal']) for o in groups.values()),
                   baseline_first_legal=bool(d['nominal']['outcome']['legal']),
                   baseline_next_legal=bool(d['nominal']['next'] and d['nominal']['next']['legal']),
                   body_disturbance_l2_rad=rg['q_sep_rad'],after_prefix_cpu_s=d['cpu_s'])
        if all(contacts):
            t=int(np.ceil(min(z['time'] for z in contacts)*60.-1.e-9))-1
            if all(t>=0 and t in zs and t-2 in zs for zs in traces.values()):
                enc=[];velocity=[];angle=[]
                for k in ('speed','face'):
                    a,b=[traces[k+sgn] for sgn in ('_p','_m')]
                    enc.append(np.asarray(a[t]['q'])-b[t]['q'])
                    av,av0,bv,bv0=mapper.predict([a[t]['q'],a[t-2]['q'],b[t]['q'],b[t-2]['q']])
                    velocity.append(float(30.*np.linalg.norm((av-av0-bv+bv0)[:3])))
                    angle.append(float(np.rad2deg(np.arccos(np.clip(av[3:]@bv[3:],-1.,1.)))))
                datum.update(alignment_clock=t,
                    encoder_singular_millirad=(np.linalg.svd(np.asarray(enc),compute_uv=False)*1000.).tolist(),
                    blade_center_speed_difference_mps=velocity,face_axis_difference_deg=angle)
        out.append(datum)
    report=dict(rows=out,branches_acquired=sum(6 for x in out if x['status']=='resolved'),
                after_prefix_cpu_s=sum(z.get('after_prefix_cpu_s',0.) for z in out),
                notes='Native contact timestamps align the archive only; causal control used fresh camera timestamps. '
                      'The two singular directions use actual encoder differences and measured optical velocities. '
                      'Native true face/velocity never enter controller or reconstruction.')
    _write(e.ROOT/'attained-body.json',e.C.servo.util.normalize(report))
    print(report['branches_acquired'],report['after_prefix_cpu_s'])
    return report


if __name__=='__main__':run()
