"""Audit actual public optical departures of incumbent misses and earned TT490 alternatives."""
from collections import Counter

import numpy as np

from . import tt490_reward_fit as f, tt490_deep_reward as c
from .tt4_transfer_trial import _read,_hash,_write


def run():
    rows=[]
    for stage in ('p1','p2'):
        a=_read(f.stage_name(stage,'audit'));p=_read(f.stage_name(stage,'native'));b={r['card']['id']:f.native_rows(r) for r in p['rows']}; counts=Counter();cases=[]
        for w in a['training']:
            q=w['cue'];v=b[q['id']]
            if q['paid']:continue
            public=[[k['t'],k['x'],k['q'],k['ref'],k['u']] for k in v['public_demonstration']]
            z=c.body.public_out(dict(public=public,events=v['events']),q['leg'],q['tick'])
            eligible=[j for j in w['branches'] if j['legal']]
            counts.update(dict(previously_touched=q['near_touch'],old_confirmed_forward=z['status']=='observed_outward',
                               old_far_plane=z['crossings'][1] is not None,new_legal_distinct=bool(eligible),
                               new_true_legal_options=len(eligible),powered_options=sum(j['answered'] for j in eligible)))
            ds=[dict(changed=j['delta'],has_reply=j['answered'],legal_winner=j['winner'],optical=j['first_deep_optical'],score=j['tail']) for j in eligible]
            cases.append(dict(id=q['id'],leg=q['leg'],incumbent_outgoing=z,legal_options=ds))
        rows.append(dict(stage=stage,matched_branch_tape_sha256=a['physical'],control_tape_sha256=_hash(f.stage_name(stage,'native')),
                         counts=dict(counts),legal_public_outcomes=cases))
    p=dict(by_stage=rows,scope='Optical outcome descriptors in reached physical misses and true earned alternatives. The alternative coefficient operates a current closed-loop pose change, not an action tape.')
    _write(c.ROOT/'postcontact-optical-audit.json',p);print('TT490 optics',[(r['stage'],r['counts']) for r in rows],flush=True);return p


def overlap():
    from . import tt490_reward_transfer as t
    if not t.OUT.exists() or not _read(t.OUT)['advanced']:return None
    r=f.Response(_read(f.MODEL));archive=_read(f.POINTS);report=_read(t.OUT)
    base={q['id']:q['points'][0]['game'] for q in archive['rows'] if q['role']=='raw'};rows=[]
    for q in report['first_points']['rows']:
        p=base[q['id']]
        for v in q['same_receipts']:
            if v['leg'] or v['paid'][0]==v['paid'][1]:continue
            t0=p['placements']['delivered'][0]['far_contact']['time']*60.;a=next((x for x in p['anchored'] if x['tick']>=t0),None)
            if a is None:continue
            k=np.asarray(a['key']);d=lambda K:float(np.sqrt(np.mean(f.SCALE*(K-k)**2,axis=1)).min()) if len(K) else None
            rows.append(dict(id=q['id'],legal=v['paid'],reply=v['answered'],both_touched=v['near_touch'],nominal_cue_tick=a['tick'],
                             distance_paid_examples=d(r.known),distance_protected=d(r.rho),distance_previous_harm=d(r.harm),coeff=r(k).tolist()))
    p=dict(source=_hash(f.POINTS),model=_hash(f.MODEL),rows=rows,
           training_hazard='Post-assessment cue overlap diagnostic only. Never used for intervention selection or new fit.')
    _write(c.ROOT/'descriptive-cue-interference.json',p);return p


if __name__=='__main__':
    run();overlap()
