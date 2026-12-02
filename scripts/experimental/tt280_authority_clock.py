"""Compare actual optical and same-tape actuator clocks without issuing new controls."""

from contextlib import closing

import numpy as np

from . import tt280_low_pulse as p, tt280_short_low_audit as audit
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def replay(card, row, ready, begin):
    out=[]
    with audit.stock.centered(ready),closing(audit.opponent.arena()) as a:
        a.launch(row['shot'],card=card)
        a.partner.reset(seed=card['seed'])
        g=a.model.geom('learner_racket').id
        for t,u in enumerate(row['actions']):
            if t>=begin:
                out.append([t,*a.data.geom_xpos[g].tolist(),*a.joints.tolist()])
            a.exchange(u,audit.stock.FAR_COMMAND)
        if digest_json(a.events)!=digest_json(row['events']) or digest_json(a.point_placements())!=digest_json(row['placements']):
            raise ValueError('The original native tape did not replay')
    return np.asarray(out)


def main():
    d=_read(p.PLAN)
    card=d['assessment'][0]
    old=_read(audit.ROOT/'before-low.json.gz')
    row=next(r['arrivals'][0] for r in old['rows'] if r['card']==card)
    t0=int(d['preflight'][str(card['id'])][0]['matched_public_windows'][0]['tick'])
    nearest=row['closest_actual_stock_disk']; nearest_t=nearest['time_s']
    optical=[]
    public={e['tick']:e['optical'] for e in row['public'] if e['tick']%2==0}
    for t,v in public.items():
        if t<t0-16 or t*float(p.DT)>=nearest_t or v is None:
            continue
        eta=nearest_t-t*p.DT
        prediction=audit.forecast(np.asarray(v),eta)
        prior=public.get(t-2)
        agreement=None if prior is None else float(np.linalg.norm(
            prediction-audit.forecast(np.asarray(prior),eta+2.*p.DT)))
        optical.append(dict(tick=t,remaining_ms=eta*1000.,future_position_camera_m=prediction.tolist(),
                            independent_frame_agreement_m=agreement,evaluator_native_error_m=float(
                                np.linalg.norm(prediction-np.asarray(nearest['ball'])))))
    last=_read(audit.ROOT/'learned.json.gz')
    stock=p.library()[card['id']][1]
    base=replay(card,stock,last['ready'],t0)
    outcomes=[]
    for polarity in ('learned','reverse'):
        active=_read(audit.ROOT/(polarity+'.json.gz'))['rows'][0]
        altered=replay(card,active,last['ready'],t0)
        n=min(len(base),len(altered))
        diff=altered[:n,1:4]-base[:n,1:4]
        outcomes.append(dict(role=polarity,steps=[[int(t),*d.tolist()] for t,d in zip(base[:n,0],diff)],
            max_realized_lowering_mm=float(-1000*diff[:,2].min()),
            first_7mm_lowering_tick=next((int(t) for t,p in zip(base[:n,0],diff) if p[2]<=-.007),None)))
    _write(audit.ROOT/'authority-clock.json',dict(physical_trials_sha256=_hash(p.RESULTS),
        stock_closest_time_s=nearest_t,pulse_gate_tick=t0,optical=optical,realized=outcomes,
        scope='Replay only. Earlier body-state response to the same pulse is unmeasured and not inferred as a bound.'))
    print('optics',[(x['tick'],round(x['evaluator_native_error_m']*1000,1),
                    None if x['independent_frame_agreement_m'] is None else round(x['independent_frame_agreement_m']*1000.,1))
                     for x in optical],flush=True)
    print('independently achieved',[(x['role'],x['max_realized_lowering_mm'],x['first_7mm_lowering_tick']) for x in outcomes],flush=True)


if __name__=='__main__':
    main()
