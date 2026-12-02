"""Exact delivery, return-length, spatial and native-rally evidence for TT297."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt297_frozen_reproduction as study, tt294_retention_report as compare
from . import tt286_expanded_flight_audit as flowers, tt272_reachable_coverage as extent
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write

ROOT=study.ROOT
OUTPUT=ROOT/'results.json'
WITNESS=ROOT/'native-witnesses.json'


def geometry_xyz(v):
    return np.asarray(v,dtype=float).reshape(-1,3)


def bounds(z):
    a=geometry_xyz(z)
    if not len(a):
        return dict(n=0,min_m=None,max_m=None)
    return dict(n=len(a),min_m=a.min(axis=0).tolist(),max_m=a.max(axis=0).tolist())


def line_regime(offer):
    line=offer.get('receive_line')
    if line is None:
        return 'unobserved_or_early_hit'
    x,_,z=line['xyz']
    # Both coordinates are measured at the same fixed y=-1.10m line.
    bands=('right_wing' if x>=.28 else 'left_wing' if x<=-.28 else 'middle',
           'low' if z<.99 else 'high' if z>=1.15 else 'midheight')
    return '/'.join(bands)


def physical_audits(role):
    doc=study.validate(role)
    name=ROOT/(role+'-flights.json.gz')
    if name.exists():
        recorded=_read(name)
        if recorded['source_sha256']!=_hash(study.tape(role)):
            raise ValueError('Flights do not belong to the exact frozen point tape')
        return recorded
    with centered(doc['ready']), closing(study.normal.opponent.arena()) as arena:
        games=[flowers.replay(arena,c,r) for c,r in zip(doc['cards'],doc['rows'],strict=True)]
    packet=dict(source_sha256=_hash(study.tape(role)),games=games)
    _write(name,packet)
    return packet


def variety(row):
    incoming=row['placements']['delivered']
    bounce=geometry_xyz([o['near_bounce']['location'] for o in incoming])
    v={e['time']: e for e in row['events'] if e['kind']=='bounce' and e.get('side')==1}
    spe=[float(np.linalg.norm(v[o['near_bounce']['time']]['incoming'])) for o in incoming]
    step=np.linalg.norm(np.diff(bounce[:,:2],axis=0),axis=1)
    contacts=[o['near_contact']['ball'] for o in incoming if o['near_contact']]
    arrival=[o['receive_line']['velocity'] for o in incoming if o['receive_line']]
    side_angle=[float(np.arctan2(v[0],-v[1])*180./np.pi) for v in arrival]
    intervals=np.diff([o['near_bounce']['time'] for o in incoming])
    return dict(release=row['shot']['id'],score=[row['score']['learner'],row['score']['opponent']],
                offers=len(incoming),bounce_box=bounds(bounce),
                bounces_xy_decimeter_bins=len(set(map(tuple,np.floor(bounce[:,:2]/.10)))),
                sequential_bounce_distance_m=np.quantile(step,[0,.5,1]).tolist() if len(step) else None,
                pre_bounce_ball_speed_mps=np.quantile(spe,[0,.5,1]).tolist() if spe else None,
                receive_line_yaw_deg=np.quantile(side_angle,[0,.5,1]).tolist() if side_angle else None,
                successive_legal_far_bounce_interval_s=np.quantile(intervals,[0,.5,1]).tolist() if len(intervals) else None,
                own_contact_box=bounds(contacts),actual_sectors=Counter(o['selected_sector'] for o in incoming),
                first_and_last_replies=[incoming[0]['selected_sector'],incoming[-1]['selected_sector']] if incoming else None)


def request_class(req, last, terminal, short):
    if req['delivery']:
        return 'actual_ball'
    if last and (short or terminal in ('timeout','let')):
        return 'unresolved_at_stop'
    return 'far_failed_after_legal_feed' if req['eligible'] else 'no_legal_feed'


def summaries(role):
    doc=study.validate(role)
    replay=physical_audits(role)
    score=compare.held_stats(doc)
    per_role={k:defaultdict(Counter) for k in ('opening','followup')}
    outcomes={k:Counter() for k in per_role}
    selected={k:defaultdict(Counter) for k in per_role}
    evidence={k:defaultdict(Counter) for k in per_role}
    no_ball={'opening':[],'followup':[]}
    bounces, contacts, payoff, xyz_native, timed_only = [], [], [], [], []
    actual_replies=[]
    for c,r,g in zip(doc['cards'],doc['rows'],replay['games'],strict=True):
        assert g['id']==c['id'] and g['score']==[r['score']['learner'],r['score']['opponent']]
        offers={o['leg']:o for o in r['placements']['delivered']}
        requests=r['placements']['requested']
        term=r['tt287']['physical_terminal']
        for ordinal,q in enumerate(g['requests']):
            which='opening' if q['leg']==0 else 'followup'
            label=request_class(q,ordinal==len(g['requests'])-1,term,r['tt287']['normal_cap'])
            outcomes[which][label]+=1
            if label!='actual_ball':
                no_ball[which].append(dict(id=c['id'],leg=q['leg'],label=label,
                    terminal=term,score=g['score'],reason=r['events'][-1].get('reason')))
                continue
            o=offers[q['leg']]
            native_pos=q['xyz']
            t=o['near_contact']
            kind=line_regime(o)
            proof=q['proof']
            wins=bool(q['paid'])
            m=per_role[which][kind]
            m['offers']+=1; m['touch']+=t is not None; m['paid']+=wins
            m=selected[which][q['selection']]
            m['offers']+=1; m['touch']+=t is not None; m['paid']+=wins
            m=evidence[which][proof]
            m['offers']+=1; m['paid']+=wins
            bounces.append(o['near_bounce']['location'])
            if t:
                contacts.append(t['ball'])
                if wins:
                    payoff.append(t['ball'])
            if native_pos is not None:
                xyz_native.append((c['id'],native_pos,wins))
                if proof=='timed_patch':
                    timed_only.append(native_pos)
            checked=requests[q['leg']]
            actual_replies.append(dict(id=c['id'], leg=q['leg'], proof=proof, outgoing_legal=wins,
                answered=q['leg']+1 in offers, poly_choice=checked['selected_index'],
                chosen_sector=o['selected_sector'], observed_line=kind, actual_point=native_pos))
    assert sum(x['actual_ball'] for x in outcomes.values())==sum(score['far'])
    assert sum(a['paid'] for zones in per_role.values() for a in zones.values())==score['total']
    assert len(contacts)==sum(x['touch'] for zones in per_role.values() for x in zones.values())
    grid={g[0]:extent.analyze(extent.calibration(), xyz_native, g) for g in extent.GRIDS}
    out=dict(whole=score, opening_by_actual_receive_line=per_role['opening'],followup_by_actual_receive_line=per_role['followup'],
             selection_by_phase=selected,proof_by_phase=evidence,ledger_by_phase=outcomes,
             no_ball_receipts=no_ball,actual_legal_near_bounce=bounds(bounces),actual_near_contact=bounds(contacts),
             actual_paid_contact=bounds(payoff),actual_qualified_face_crossings=bounds(timed_only),
             grid=grid,physical_replies=actual_replies,
             longest=variety(max(doc['rows'],key=lambda r:r['score']['learner'])))
    print('TT297',role,score['total'],score['median'],score['at_least'],outcomes,flush=True)
    return out,doc


def report():
    plan=study.checked()
    values, docs={}, {}
    for role in study.BANKS:
        values[role],docs[role]=summaries(role)
    relative=compare.pair(docs['fifo'],docs['coverage'])
    out=dict(plan_sha256=_hash(study.PLAN),roles=values,paired_fifo_to_coverage=relative,
             scope='Same physical release envelope; complete fresh starts unselected by prior or next result. '
                   'Later balls can change because a prior legal strike changed. Nominal proposals, no-feeds, '
                   'official touches, affirmative timed trajectory and score are all separate.',
             completed=len(plan['assessment']),
             checksum={key:_hash(study.tape(key)) for key in study.BANKS})
    _write(OUTPUT,out)


def make_movie(role,d,r):
    from . import tt31_replay as tv
    ident=r['shot']['id']
    src=study.tape(role)
    meta=ROOT/f'watch-{role}-{ident}.json'
    video=meta.with_suffix('.mp4')
    tape=dict(d,opening_side=1)
    fn=tv.draw_frame
    def make(tape,index,**kw):
        return study.normal.opponent.arena([tape['cards'][index]],**kw)
    def label(arena,render,obs,_title,_total):
        return fn(arena,render,obs, f'TT297 {role} · {ident}',audit(arena.events,opening_side=1)['learner'])
    with (centered(d['ready']),patch.object(tv,'make_arena',make),patch.object(tv,'draw_frame',label)):
        tv.replay_game(tape,src,ident,meta,video,cad=True,seed=r['opponent_seed'])
    return dict(movie=str(video), metadata=str(meta), film_sha256=_hash(video),metadata_sha256=_hash(meta))


def witnesses(allow_partial=False, one_role=None):
    """Prove every 100-run, and the longest completed tape for each arm."""
    results={}
    for role in (study.BANKS if one_role is None else (one_role,)):
        if not study.tape(role).exists():
            if allow_partial:
                continue
            raise ValueError('No completed trial for this bank')
        d=study.validate(role,complete=not allow_partial)
        highest=max((x['score']['learner'] for x in d['rows']),default=-1)
        rows=[r for r in d['rows'] if r['score']['learner']>=100]
        if not rows and not allow_partial and highest>=0:
            rows=[next(r for r in d['rows'] if r['score']['learner']==highest)]
        role_path=ROOT/(role+'-witnesses.json')
        cached=_read(role_path) if role_path.exists() else {}
        role_rows={}
        tape_hash=_hash(study.tape(role))
        for r in rows:
            count=r['score']['learner']; ident=r['shot']['id']; key=f'{role}-{ident}'
            if key in cached and cached[key]['source_sha256']==tape_hash:
                role_rows[key]=cached[key]
                continue
            proof=study.normal.fresh.replay_record(key,d,r)
            if proof['clearance']['penetration_samples'] or proof['native_sha256']!=digest_json(r['events']):
                raise ValueError('A stated long recorded rally failed its independent verifier')
            footage=make_movie(role,d,r) if count>=100 else None
            role_rows[key]=dict(role=role, release=ident, own=count, source_sha256=tape_hash,
                                scope='100 return threshold' if count>=100 else 'Longest completed start',
                                independent=proof,shot_variation=variety(r),footage=footage)
            print('TT297 witness',key,count,proof['clearance']['samples'],flush=True)
        if role_rows:
            _write(role_path,role_rows)
        results.update(role_rows)
    if one_role is None:
        _write(WITNESS,dict(scope='complete' if not allow_partial else 'threshold-only during run',items=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('report','verify','verify-over-100','coverage-flights','fifo-flights',
                                         'coverage-witness','fifo-witness'))
    stage=parser.parse_args().stage
    if stage=='report':
        report()
    elif stage.startswith('verify'):
        witnesses(stage=='verify-over-100')
    elif stage.endswith('-witness'):
        witnesses(one_role=stage.removesuffix('-witness'))
    else:
        physical_audits(stage.removesuffix('-flights'))
