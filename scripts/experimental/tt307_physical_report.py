"""Exact action-only physical audit of all completed TT307 roles."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from time import sleep
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from . import tt272_reachable_coverage as calibration, tt273_cell_opponent as opponent
from . import tt286_expanded_flight_audit as audit, tt307_carried_transfer as source
from .tt4_transfer_trial import _hash, _read, _write

ROOT=source.ROOT/'coverage'
ORDER=('frozen','live','before','after')
TITLES={'frozen':'12 practice starts · frozen', 'live':'12 practice starts · carried online',
        'before':'8 held starts · before', 'after':'8 held starts · after'}
EXPECTED=dict(frozen=12,live=12,before=8,after=8)
AUDIT_SCHEMA='tt307-exact-native-with-independent-patch-scan-v1'
BASE_REPLAY=audit.replay


def completed(role):
    path=source.tape(role)
    return path.exists() and len(_read(path)['rows'])==EXPECTED[role]


def proof_replay(a,card,row):
    """Reuse TT286 replay and keep the same exact pre-touch path for wider proof."""
    original=audit.timed_path
    paths={}
    def record(trace,offer,events):
        path=original(trace,offer,events)
        paths[offer['leg']]=path
        return path
    with patch.object(audit,'timed_path',record):
        out=BASE_REPLAY(a,card,row)
    saved={o['leg']:o for o in row['placements']['delivered']}
    requests=row['placements']['requested']
    for rec in out['requests']:
        leg=rec['leg']; rec['opening']=leg==0
        if not rec['delivery']:
            continue
        original_offer=saved[leg]
        pack=opponent.atlas().scan(paths[leg])
        rec['independent_crossings']=[dict(cell=v['cell'],state=v['state'],program=v['program']) for v in pack]
        rec['primary_TT286_proof']=rec['proof']
        if rec['proof']=='unverified' and pack:
            # Pick a deterministic first physical crossing, never according to
            # a later paid/no-touch outcome or a desire to color a specific cell.
            w=min(pack,key=lambda q:(q['state'][0],q['cell'],q['program']))
            rec.update(proof='timed_other_patch',witness=w,xyz=w['state'][1:4])
        rec['outcome']='paid' if rec['paid'] else 'touch_fault' if original_offer['near_contact'] else 'no_touch'
        rec['native_bounce_xyz']=original_offer['near_bounce']['location']
        rec['native_bounce_s']=original_offer['near_bounce']['time']
        rec['exact_contact_xyz']=(original_offer['near_contact'] or {}).get('ball')
    end=next((e for e in reversed(row['events']) if e['kind'] in ('point','timeout','let')),None)
    out['terminal']=end
    out['actual_simulated_s']=float(a.data.time)
    out['actual_control_count']=len(row['actions'])
    # Include a measured start that never even issues a far request. Explicit
    # mark if a legal outbound feed was ever left outside a request window.
    if not requests:
        out['opening_request_absent']=True
    out['unassigned_legal_feeds']=[e for e in row['events'] if e['kind']=='legal_return' and e['side']==1
                                   and not any(q['time_s']<=e['time']<(requests[i+1]['time_s'] if i+1<len(requests) else np.inf)
                                               for i,q in enumerate(requests))]
    return out


def replayed(role):
    file=ROOT/f'{role}.json.gz'
    return file.exists() and _read(file).get('schema')==AUDIT_SCHEMA and _read(file)['source_sha256']==_hash(source.tape(role))


def audit_role(role):
    if not completed(role):
        raise ValueError(f'{role} tape has not reached its fixed assigned count')
    source.verify(role,source.seal())
    if replayed(role):
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    p=source.tape(role); out=ROOT/f'{role}.json.gz'
    def progress(a,card,row):
        r=proof_replay(a,card,row)
        print(role,card['id'],r['score'],Counter(q.get('proof',q.get('outcome')) for q in r['requests']),flush=True)
        return r
    with patch.object(audit,'replay',progress):
        audit.audit_file(p,out)
    d=_read(out); d.update(schema=AUDIT_SCHEMA,source_file=str(p),protocol_sha256=_hash(source.PLAN)); _write(out,d)


def longest_variation(r, replay):
    offers=r['placements']['delivered']
    bounces=[o['near_bounce'] for o in offers]; xz=np.array([b['location'][:2] for b in bounces],float).reshape(-1,2)
    native={e['time']:e for e in r['events'] if e['kind']=='bounce' and e['side']==1}
    speeds=[np.linalg.norm(native[v['time']]['incoming']) for v in bounces]
    def stats(values):
        return np.quantile(values,[0,.5,1]).tolist() if len(values) else None
    return dict(id=r['shot']['id'],paid=int(r['score']['learner']),offers=len(offers),
                actual_simulated_s=replay['actual_simulated_s'],
                bounce_xy_range_m=[xz.min(axis=0).tolist(),xz.max(axis=0).tolist()] if len(xz) else None,
                bounce_xy_span_m=np.ptp(xz,axis=0).tolist() if len(xz) else None,
                bounce_decimeter_cells=len(set(map(tuple,np.floor(xz/.1)))),
                successive_bounce_distance_m=stats(np.linalg.norm(np.diff(xz,axis=0),axis=1)),
                pre_near_bounce_speed_mps=stats(speeds),
                selected_outcomes=dict(Counter(q['selection'] for q in replay['requests'] if q['delivery'])),
                reference_timed_or_touch_xz_cells=len({opponent.cell(q['xyz'])[:2] for q in replay['requests'] if q.get('xyz') is not None}),
                independent_timed_depth_aware_cells=len({tuple(a['cell']) for q in replay['requests'] if q['delivery'] for a in q['independent_crossings']}))


def regions(q):
    p=q.get('xyz')
    if p is None:
        return ['unresolved_spatially']
    x,y,z=p
    return [(['left_wing','center','right_wing'][0 if x<-.30 else 2 if x>.30 else 1]),
             ('low_z_lt_1.0' if z<1. else 'high_z_ge_1.25' if z>=1.25 else 'mid_height')]


def summarize(doc,replays,poses):
    if [r['shot']['id'] for r in doc['rows']] != [g['id'] for g in replays]:
        raise ValueError('Physical audit changed role roster')
    q_all=[(g['id'],q) for g in replays for q in g['requests']]
    offers=[(i,q) for i,q in q_all if q['delivery']]
    primary=[(i,q['xyz'],q['paid']) for i,q in offers]
    from_patch=defaultdict(set); on_plate=defaultdict(set); misses=defaultdict(Counter); along_path=defaultdict(Counter)
    no_feed=[]; no_spatial_proof=[]; fail=[]; missing=[]
    for g in replays:
        for q in g['requests']:
            rec=dict(id=g['id'],leg=q['leg'],opening=q['opening'],reason=(g['terminal'] or {}).get('reason'))
            if not q['delivery']:
                (fail if q['eligible'] else no_feed).append(rec)
            else:
                if q['xyz'] is None:
                    no_spatial_proof.append(dict(rec,outcome=q['outcome'],selection=q['selection']))
                for k in regions(q):
                    misses[k][q['outcome']]+=1
                alternatives={k for w in q['independent_crossings'] for k in regions({'xyz':w['state'][1:4]})}
                if q['xyz'] is not None:
                    alternatives.update(regions(q))
                if q['exact_contact_xyz'] is not None:
                    alternatives.update(regions({'xyz':q['exact_contact_xyz']}))
                for k in alternatives:
                    along_path[k][q['outcome']]+=1
                for w in q['independent_crossings']:
                    from_patch[tuple(w['cell'])].add(g['id'])
                if q['exact_contact_xyz'] is not None:
                    on_plate[opponent.cell(q['exact_contact_xyz'])].add(g['id'])
        if g.get('opening_request_absent'):
            missing.append(dict(id=g['id'],leg=0,opening=True,reason=(g['terminal'] or {}).get('reason'),
                                legal_feed_before_no_request=bool(g['unassigned_legal_feeds'])))
    grids={g[0]:calibration.analyze(poses,primary,g) for g in calibration.GRIDS}
    score=sum(r['score']['learner'] for r in doc['rows']); far=sum(r['score']['opponent'] for r in doc['rows'])
    if score!=sum(o['paid'] for _,o in offers) or far!=len(offers):
        raise ValueError('Paid or delivered ball dropped from physical evidence')
    votes=Counter(q['outcome'] for _,q in offers)
    proof=Counter(q['proof'] for _,q in offers)
    support={ (c['ix'],c['iz']) for c in grids['standard']['cells'] if c['supported']}
    all_projected={k[:2] for k in set(from_patch)|set(on_plate)}
    weakest=sorted((x for x in grids['standard']['cells'] if x['offers'] and x['offers']>x['paid']),
                   key=lambda x:(-(x['offers']-x['paid']), x['paid']/x['offers'],x['ix'],x['iz']))
    # Tie-breaking stays in fixed assigned roster order.
    i=max(range(len(doc['rows'])),key=lambda j:doc['rows'][j]['score']['learner'])
    return dict(assigned=len(replays),score_orders=[g['score'] for g in replays],paid=score,legal_offers=far,
                opening_legal_offers=sum(q['opening'] for _,q in offers),
                opening_returns=sum(q['opening'] and q['paid'] for _,q in offers),
                legal_feeds_in_request_window=sum(q['eligible'] for _,q in q_all),
                unassigned_legal_feeds=[dict(id=g['id'],event=e) for g in replays for e in g['unassigned_legal_feeds']],
                no_feed=no_feed,no_request_openings=missing,far_failures=fail,no_spatial_proof=no_spatial_proof,
                outcomes=dict(votes),proofs=dict(proof),fallback_deliveries=sum(q['selection'].startswith('fallback_') for _,q in offers),
                primary_grids=grids,weakest_observed_primary_cells=weakest,reference_regions=dict(misses),
                any_timed_or_touched_regions=dict(along_path),
                any_supported_projected_cell_timed_or_touched=len(all_projected&support),
                any_depth_aware_cell_timed_or_touched=len(set(from_patch)|set(on_plate)),
                independent_patch_shells=[dict(cell=k,launches=sorted(v)) for k,v in sorted(from_patch.items())],
                actual_touch_shells=[dict(cell=k,launches=sorted(v)) for k,v in sorted(on_plate.items())],
                longest=longest_variation(doc['rows'][i],replays[i]))


def plot(result, replay, path):
    fig, arr=plt.subplots(2,2,figsize=(11,8),layout='constrained',sharex=True,sharey=True)
    shown=np.array([q['xyz'] for games in replay.values() for g in games for q in g['requests']
                    if q.get('xyz') is not None],float).reshape(-1,3)
    xbounds=(-.58,.58); zbounds=(.70,1.47)
    if len(shown):
        xbounds=(min(-.58,float(shown[:,0].min())-.025),max(.58,float(shown[:,0].max())+.025))
        zbounds=(min(.70,float(shown[:,2].min())-.025),max(1.47,float(shown[:,2].max())+.025))
    for a,role in zip(arr.flat,ORDER,strict=True):
        cells=result[role]['primary_grids']['standard']['cells']
        for k in (q for q in cells if q['supported']):
            a.add_patch(Rectangle((.1*k['ix'],.05*k['iz']),.1,.05,facecolor='#dee7e9',ec='white',linewidth=1))
        for outcome,label,style,color in (('paid','Legal arm return','o','#19765e'),
                ('no_touch','No touch','x','#b43f34'),('touch_fault','Touch, no legal return','^','#d58232')):
            pts=np.asarray([r['xyz'] for g in replay[role] for r in g['requests'] if r.get('xyz') is not None
                            and r.get('outcome')==outcome],float).reshape(-1,3)
            a.scatter(pts[:,0],pts[:,2],label=label,marker=style,color=color,s=26 if outcome=='paid' else 37,alpha=.82)
        d=result[role]; missing=len(d['no_spatial_proof'])
        status=f"{d['paid']}/{d['legal_offers']} paid" if not missing else f"{d['paid']}/{d['legal_offers']} paid · {missing} unlocated"
        a.set(title=f"{TITLES[role]}   ·   {status}",xlim=xbounds,ylim=zbounds,aspect='equal')
    for a in arr[-1,:]:a.set_xlabel('Lateral position (m)')
    for a in arr[:,0]:a.set_ylabel('Height (m)')
    arr[0,0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Actual receiving locations on opposite-end recorded starts',fontweight='bold')
    fig.supxlabel('Each plotted ball contributes one timed paddle-patch crossing or native touch. Gray cells hold at least two stock calibration witnesses.',fontsize=9)
    fig.savefig(path,dpi=170);plt.close(fig)


def report():
    if not all(completed(r) and replayed(r) for r in ORDER):
        raise ValueError('All four tapes and exact native audits must be complete before final combined report')
    pose=calibration.calibration(); joins={}; data={}; pinned={}
    for r in ORDER:
        file=ROOT/f'{r}.json.gz'; d=_read(file)
        joins[r]=d['games'];data[r]=summarize(source.verify(r,source.seal()),joins[r],pose)
        pinned[str(source.tape(r))]=_hash(source.tape(r));pinned[str(file)]=_hash(file)
    plot(data,joins,ROOT/'actual-receiving-coverage.png')
    _write(ROOT/'results.json',dict(inputs=pinned,study_protocol_sha256=_hash(source.PLAN),roles=data))
    for k,v in data.items():
        m=v['primary_grids']['standard'];print(k,v['paid'],v['legal_offers'],v['proofs'],
            [m[j] for j in ('offered','at_least_one_return','qualified')],v['longest'],flush=True)


def watch():
    pending=set(ORDER)
    while pending:
        worked=False
        for role in ORDER:
            if role in pending and completed(role):
                audit_role(role);pending.remove(role);worked=True
        if pending and not worked:
            sleep(15)
    report()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=(*ORDER,'report','watch'));task=p.parse_args().stage
    if task=='watch':watch()
    elif task=='report':report()
    else:audit_role(task)
