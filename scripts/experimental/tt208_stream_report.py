"""Reconstruct the online transaction ledger and independently audit a chosen tape."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from . import tt208_single_stream as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import CourtClearance,contact_observer,guarded,verify_clearance
from .tt40_long_low import same_trace
from .tt54_training_speedups import enabled


def reports():
    p=t.checked();h=_read(t.PRACTICE); fit=_read(t.FROZEN);out={}
    if fit['practice']!=_hash(t.PRACTICE) or not h['complete']:raise ValueError('Native practice ledger incomplete')
    for tag in ('reward','signed'):
        rows=h['streams'][tag];c=t.Online(tag=='signed');changed=[];dt=t.MP.DT
        for i,(r,s) in enumerate(zip(rows,p['practice'],strict=True)):
            q=r['receipt']
            if r['card']!=s['card'] or np.max(np.abs(q['actions']))>.80000000001:
                raise ValueError('Controls or planned chronology changed')
            before=c.weights(direction=s['direction'], sign=s['sign'])
            for tick in q['actual_residuals']:
                if tick['safe'] or q['actions'][tick['tick']]!=tick['actual']:
                    raise ValueError('A claimed conditioned action does not match literal bounded issued tape')
                changed.append(np.asarray(tick['actual'])-np.asarray(tick['baseline_same_state']))
            new=None
            if q['public_cue'] is not None:
                new=c.update(np.asarray(q['public_cue']),t.stock.utility(q),q['echo'],s['direction'],s['sign'],q['issued_precontact'])
            if new!=r['update']:raise ValueError('Online coefficient update does not replay from real causal evidence')
            if i and r['card']['id']==rows[i-1]['card']['id']:raise ValueError('A start was repeated within one stream')
        if not np.array_equal(c.weights(),np.asarray(fit[tag])):raise ValueError('Frozen controller is not the last actual online result')
        y=[x['receipt'] for x in rows]
        out[tag]=dict(offers=len(rows),physically_delivered=sum(v['physics_offer'] for v in y),paid=sum(v['paid'] for v in y),
                answered=sum(v['answered'] for v in y),genuine_adaptations=sum(v['update'] is not None and v['update']['override_count']>=4 for v in rows),
                stereo_timed=sum(v['photos'] for v in y),controls=sum(len(v['actions']) for v in y),
                eligible_echoes=sum(v['issued_precontact']>=4 and v['echo'] is not None for v in y),
                total_precontact_commands=len(changed),issued_rms=float(np.sqrt(np.mean(np.asarray(changed)[:,:5]**2))),
                final_alpha=c.alpha.tolist(),training_cpu_seconds=h[tag+'_cpu_s'])
    h2=_read(t.OUT) if t.OUT.exists() else None
    pairs=[]
    for r in h2['rows'] if h2 else []:
        by=r['arms'];z,w=(by[k]['placements']['delivered'] for k in ('reward','signed'))
        first=bool(z and w and all(same_trace(z[0][k],w[0][k]) for k in ('far_contact','near_bounce','target')))
        retain=all(v['memory']['before']==v['memory']['after'] and not any(p['safe'] for p in v['actuated']) for v in by.values())
        if not retain:raise ValueError('Held artist leaked new experience or altered protected output')
        pairs.append(dict(id=r['card']['id'],same_actual_first_offer=first,
                          returns={k:v['score']['learner'] for k,v in by.items()},
                          learned_actions={k:len(v['actuated']) for k,v in by.items()},
                          natural_end={k:v['events'][-1]['kind']=='point' for k,v in by.items()}))
    _write(t.ROOT/'summary.json',dict(protocol=_hash(t.PLAN),practice=_hash(t.PRACTICE),held=_hash(t.OUT) if h2 else None,
           streams=out,full_pairs=pairs,held_advance=None if h2 is None else h2.get('advance')))
    print('TT208',out,pairs,flush=True)


def verify():
    p=t.checked();d=_read(t.PRACTICE);x=_read(t.OUT);rows=[]
    if not x['complete']:raise ValueError('No final native assessment')
    # One exact newly changed practice movement and the maximal held contrast.
    a,b=(d['streams'][k] for k in ('reward','signed'))
    j=next(i for i,(r,s) in enumerate(zip(a,b,strict=True)) if r['receipt']['actions']!=s['receipt']['actions'] and r['receipt']['issued_precontact'] and s['receipt']['issued_precontact'])
    k=max(range(len(x['rows'])),key=lambda j:abs(x['delta'][j]))
    scope=[('practice',p['practice'][j],dict(reward=a[j]['receipt'],signed=b[j]['receipt'])),
           ('full',p['held'][k],x['rows'][k]['arms'])]
    src=_read(t.ordinary.SOURCE)
    with enabled(cameras=False),t.MP.centered(src['ready']):
        arena=t.MP.arena(width=64,height=48);cad=t.MP.arena(width=64,height=48,detail='cad');c=CourtClearance(cad.model,articulated=True)
        try:
            for phase,s,r in scope:
                card=s['card']
                for tag,z in r.items():
                    arena.launch(s['shot'],card=card);arena.partner.reset(seed=card['seed']);guarded(arena,c);impacts=[]
                    with contact_observer(arena,impacts):
                        for u in z['actions']:arena.exchange(u,t.MP.FAR_COMMAND)
                    if any(digest_json(value)!=digest_json(z[k]) for k,value in [('events',arena.events),('placements',arena.point_placements())]):
                        raise ValueError('Exact original-body physical tape diverged')
                    verify_clearance(arena)
                    m=arena.clearance_result();rows.append(dict(phase=phase,id=card['id'],arm=tag,CAD=m,native_contacts=len(impacts),
                                      events=digest_json(arena.events),controls=len(z['actions'])))
                    print('TT208 exact',phase,card['id'],tag,m['samples'],m['penetration_samples'],flush=True)
        finally:arena.close();cad.close()
    _write(t.ROOT/'independent-native.json',dict(protocol=_hash(t.PLAN),practice=_hash(t.PRACTICE),witnesses=rows,full=_hash(t.OUT)))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=('reports','verify'));globals()[p.parse_args().mode]()
