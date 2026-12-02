"""Independently grade actual stock-arm receiving paths, delivery faults and game scores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from importlib import import_module
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt243_full_table as bench
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit as score
from .tt244_fixed_stock_reach import StockReach, compress_path
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt258_receive_contract')
PLANE=-1.52
QUANTILES=(0., .10, .50, .90, 1.)
# Fixed descriptors, not acceptance boundaries. Overflow cells are retained.
FEATURES=('contact_x_m','contact_z_m','toward_near_mps','vertical_mps','lateral_mps',
          'spin_x_rad_s','spin_y_rad_s','spin_z_rad_s')
X_EDGES=(-.27,-.09,.09,.27)
Z_EDGES=(.92,1.00,1.08,1.16,1.24)
PACE_EDGES=(2.30,3.10,3.90,4.70)
RISE_EDGES=(-1.1,-.30,.30,1.10)
SPIN_X_EDGES=(-30.,-10.,10.,30.)
EDGE_GAP=.015


def crossings(path, plane=PLANE):
    for p,q in zip(path[:-1],path[1:],strict=True):
        if p[2]>=plane>q[2]:
            frac=(p[2]-plane)/(p[2]-q[2])
            return p+frac*(q-p)
    return None


def native_receives(a, card, row):
    """Trace exact legal received opportunities before any reward/eligibility decisions."""
    a.launch(row['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    previous=a._contacts
    paths=defaultdict(list)
    original_start=float(a.data.time)
    if original_start!=0.:
        raise ValueError('Unexpected initial physics clock')

    def capture(incoming):
        before=a._last_hitter==-1 and a._received_bounce
        key=a.rival_returns
        previous(incoming)
        after=a._last_hitter==-1 and a._received_bounce
        if before or after:
            k=key if before else a.rival_returns
            paths[k].append(np.r_[a.data.time,a.ball,a.velocity,a.spin])

    with patch.object(a,'_contacts',capture):
        for ctl in row['actions']:
            a.exchange(ctl,bench.FAR_COMMAND)
    if digest_json([a.events,a.point_placements(),score(a.events,opening_side=1)]) != digest_json([row['events'],row['placements'],row['score']]):
        raise ValueError(f'Original native commands/events/placements did not reproduce for {card["key"]}')
    if len(paths)!=len(row['placements']['delivered']):
        raise ValueError('Legal bounces and physical receiver path count differ')
    result=[]
    for j,receipt in enumerate(row['placements']['delivered']):
        points=np.array(paths[j+1])
        b=receipt['near_bounce']; touch=receipt['near_contact']
        if abs(points[0,0]-b['time'])>1e-8 or not np.allclose(points[0,1:4],b['ball'],atol=1e-8,rtol=0.):
            raise ValueError('First physical knot differs from the actual legal bounce')
        if touch:
            if abs(points[-1,0]-touch['time'])>1e-8:
                raise ValueError('Physical interception was not the phase endpoint')
            points=points[points[:,0]<touch['time']-1e-9]
        else:
            last=row['events'][-1]
            if last['kind']=='point' and last.get('reason') in ('second_bounce','fixture_contact','floor','table_side'):
                points=points[points[:,0]<last['time']-1e-9]
        # A physically paid touch can coincide with the first knot. Preserve the
        # event and mark its depth features too early, never replace with a phantom.
        if not len(points):
            points=np.array([paths[j+1][0]])
        result.append(points)
    return result


def distribution(items):
    if not items:
        return None
    return np.quantile(items,QUANTILES,axis=0).tolist()


def quality_table(rows):
    report={}
    for name, keep in (('all',lambda _:True),('first',lambda r:r['leg']==0),('later',lambda r:r['leg']>0)):
        use=[r for r in rows if keep(r)]
        measured=[r for r in use if r['measure'] is not None]
        data=np.asarray([r['measure'] for r in measured]).reshape(-1,len(FEATURES))
        zones=np.column_stack([np.digitize(data[:,0],X_EDGES),np.digitize(data[:,1],Z_EDGES)]).reshape(-1,2)
        cross={}
        for (x,z) in sorted(set(map(tuple,zones))):
            mask=(zones[:,0]==x)&(zones[:,1]==z)
            sub=data[mask]
            bands=dict(pace=np.digitize(sub[:,2], PACE_EDGES), rise=np.digitize(sub[:,3], RISE_EDGES),
                       spin_x=np.digitize(sub[:,5], SPIN_X_EDGES))
            cross[f'{x}/{z}']=dict(n=len(sub), dynamic_band_occupancy={k:dict(Counter(map(int,v))) for k,v in bands.items()},
                                   movement_quantiles=distribution(sub[:,2:].tolist()),
                                   paid=int(sum(r['paid'] for flag,r in zip(mask,measured,strict=True) if flag)))
        report[name]=dict(legal_offers=len(use),measured_plane_crossings=len(measured),
                          reached_plane_after_pay_not_counted=sum(r['measure'] is None and r['touched'] for r in use),
                          touched=sum(r['touched'] for r in use),paid=sum(r['paid'] for r in use),
                          physical_support=dict(Counter(r['kind'] for r in use)),
                          atlas_supported=sum(r['atlas_supported'] for r in use),
                          atlas_supported_missed=sum(r['atlas_supported'] and not r['paid'] for r in use),
                          atlas_geometry_any=sum(r['atlas_geometry'] is not None for r in use),
                          actual_touch_without_atlas_witness=sum(r['touched'] and not r['atlas_supported'] for r in use),
                          predicted_atlas=sum(r['planned_atlas'] for r in use),
                          predicted_without_factual_atlas_or_touch=sum(r['planned_atlas'] and not r['atlas_supported'] and not r['touched'] for r in use),
                          measured_goal_quantiles=distribution([r['goal_error_vec'] for r in use if r['goal_error_vec'] is not None]),
                          receive_plane_quantiles=distribution(data.tolist()),
                          actual_bounce_quantiles=distribution([r['bounce'] for r in use]),
                          near_opponent_departure_quantiles=distribution([r['far_velocity_and_spin'] for r in use
                                                                         if r['far_velocity_and_spin'] is not None]),
                          actual_placement_by_dynamics=cross)
    return report


def quality_groups(rows):
    def distribution_(n):
        n=np.asarray(n,dtype=int)
        return dict(total=int(n.sum()),zero=int(sum(n==0)),median=float(np.median(n)) if len(n) else None,
                    best=int(n.max()) if len(n) else 0,survival={str(k):int(sum(n>=k)) for k in (5,15,30,100)})

    pairs={'arm':distribution_([r['arm'] for r in rows]),
           'opponent':distribution_([r['opponent'] for r in rows]),
           'alternating':distribution_([r['arm']+r['opponent'] for r in rows])}
    legally_offered=[r['arm'] for r in rows if r['offers']]
    pairs.update(assigned_games=len(rows),actual_legal_openings=len(legally_offered),
                 no_legal_opening=len(rows)-len(legally_offered),
                 zero_from_legal_opening=legally_offered.count(0),
                 descriptive_given_actual_opening={'sample_size':len(legally_offered),**distribution_(legally_offered)},
                 terminal_reasons=dict(Counter(r['terminal'] for r in rows)),
                 all_requests=dict(Counter(a['kind'] for r in rows for a in r['requests'])),
                 opening_requests=dict(Counter(a['kind'] for r in rows for a in r['requests'] if a['leg']==0)),
                 later_requests=dict(Counter(a['kind'] for r in rows for a in r['requests'] if a['leg']>0)))
    return pairs


def attempts(row):
    rows=[]; requests=row['placements']['requested']; events=row['events']; end=events[-1]
    delivered={r['leg']:r for r in row['placements']['delivered']}
    for i,q in enumerate(requests):
        if q['leg']!=i:
            raise ValueError('Multiple requests or missing stroke ordinal')
        end_t=requests[i+1]['time_s'] if i+1<len(requests) else float('inf')
        phase=[e for e in events if q['time_s']<=e['time']<end_t]
        eligible=any(e['kind']=='legal_return' and e['side']==1 for e in phase)
        far=any(e['kind']=='contact' and e['side']==-1 for e in phase)
        plans=[e for e in row.get('tt243',{}).get('far_plan',[]) if q['time_s']<=e['time_s']<end_t]
        note=next((e for e in reversed(plans) if 'predicted_bounce' in e or 'expected_receive' in e or 'strike_xyz' in e),None)
        kind='legal_delivery' if i in delivered else 'far_hit_illegal_or_no_bounce' if far else (
            'far_no_hit_after_legal_incoming' if eligible else 'prior_near_not_delivered')
        rows.append(dict(leg=i,target=q['target'],draw=q.get('draw'),kind=kind,eligible=eligible,
                         end_reason=end.get('reason') if i not in delivered else None,chosen_plan=note))
    return rows


def classify(paths, row, outer, screen=None, *, atlas_path=False, receiving_goals=False):
    req=row['placements']['requested']
    plans=row.get('tt243',{}).get('far_plan',[])
    out=[]
    for p,offer in zip(paths,row['placements']['delivered'],strict=True):
        b=offer['near_bounce']; start=offer['far_contact']['time']; hit=offer['near_contact']; t_end=float(p[-1,0]);
        far=next((e for e in row['events'] if e['kind']=='separation' and e.get('collider')=='rival_racket'
                  and start<=e['time']<=b['time']),None)
        geometry=compress_path(p[:,:4].tolist(),outer)
        contract=geometric_only=None
        if screen and far is not None:
            incoming=p[:,:7].copy()
            incoming[:,0]-=far['time']
            # First test the fixed face geometry, then its preset timing and velocity context.
            geometric_only=screen(incoming,timing=False)
            contract=screen(incoming,timing=True)
        proof=contract is not None
        if geometry['swept_min_gap_m']>0 and (hit or proof):
            raise ValueError('Atlas/native hit is outside rigorous padded outer reach')
        kind=('legal_return' if offer['near_landed'] else 'native_touch_without_legal_return' if hit else
              'outside_outer_reach' if geometry['swept_min_gap_m']>0 else 'attained_atlas_offer_not_returned' if proof else
              'borderline_outer_only' if geometry['swept_min_gap_m']>=-EDGE_GAP else 'inner_unknown_not_returned')
        v=crossings(p)
        x=None if v is None else [v[1],v[3],-v[5],v[6],v[4],*v[7:10]]
        return_window=dict(first_possible_time_s=(None if geometry['first_possible'] is None else geometry['first_possible'][0]),
                           last_native_sample_s=t_end, earliest_far_notice_s=(None if geometry['first_possible'] is None else geometry['first_possible'][0]-start),
                           from_legal_bounce_s=t_end-b['time'])
        planned=any(q.get('reach_certificate') and req[offer['leg']]['time_s']<=q['time_s']<=start for q in plans)
        wanted=offer['target']
        received=crossings(p,plane=wanted[1]) if receiving_goals else None
        error=None if received is None else [float(received[1]-wanted[0]),float(received[3]-wanted[2]),float(-received[5]-wanted[3])]
        result=dict(leg=offer['leg'],target=wanted,paid=offer['near_landed'],touched=bool(hit),
                    kind=kind,atlas_supported=proof,atlas_witness=contract,atlas_geometry=geometric_only,planned_atlas=planned,
                    goal_error_vec=error,bounce=b['location'],
                    measure=None if x is None else [float(v) for v in x],
                    far_velocity_and_spin=None if far is None else [*far['velocity'],*far['spin']],
                    geometry=geometry,window=return_window)
        if atlas_path:
            result['native_path'] = p.tolist()
        out.append(result)
    return out


def grade(source, output, factory, screen_factory=None, *, roster=None, limit=None, save_paths=False,
          expected_draw=None, receiving_goals=False, stationary=None, source_certificate=None, allow_prefix=False):
    contents=source.read_bytes()
    source_digest=sha256(contents).hexdigest()
    d=json.loads(gzip.decompress(contents) if source.suffix=='.gz' else contents)
    if stationary is not None:
        plan_path, atlas_path=stationary
        plan, atlas=_read(plan_path),_read(atlas_path)
        if (_hash(plan_path)!=d['protocol_sha256'] or _hash(atlas_path)!=d['atlas_sha256'] or
                plan['cards']!=d['cards'] or len(plan['shots'])!=len(d['rows'])):
            raise ValueError('Changed stationary calibration inputs')
        d=dict(d,ready=atlas['ready'],cap=240,rows=[dict(r,shot=shot,actions=[[0.]*6]*r['controls'],
                 tt243={'far_plan':r['planner']}) for r,shot in zip(d['rows'],plan['shots'],strict=True)])
    cards = d['cards'] if roster is None else roster
    n=len(d['rows'])
    saved=d.get('cards',cards)
    expected=cards[:len(saved)] if allow_prefix else cards
    if not 0<n<=len(cards) or (n!=len(cards) and not allow_prefix) or saved!=expected:
        raise ValueError('Provide all scheduled starting cards and their naturally complete points, or explicitly audit only the finished chronological prefix')
    index=list(zip(cards[:n],d['rows'],strict=True))[:limit]
    run_start=process_time(); rows=[]
    with (enabled() if stationary is None else nullcontext()),bench.centered(d['ready']),closing(factory()) as a:
        outer=StockReach(a.model)
        screen=None if screen_factory is None else screen_factory(a)
        for c,row in index:
            if source_certificate is not None and row.get('reach_version',source_certificate)!=source_certificate:
                raise ValueError('Archived full game used a different opponent source or atlas')
            b=a.launches if hasattr(a,'launches') else 0
            path=native_receives(a,c,row)
            if hasattr(a,'launches') and a.launches!=b+1:
                raise ValueError('Expected exactly one recorded launch per point')
            t=row['events'][-1]
            if t['kind'] not in ('point','let','timeout') and row['score']['returns']<d['cap']:
                raise ValueError('Archived tape stopped before natural end or original cap')
            requests=attempts(row)
            if expected_draw and any(list(expected_draw(c,q['leg']))!=q['target'] for q in requests):
                raise ValueError('Archived aim differs from its sealed independent draw')
            offers=classify(path,row,outer,screen,atlas_path=save_paths,receiving_goals=receiving_goals)
            if len(offers)!=row['score']['opponent'] or sum(q['paid'] for q in offers)!=row['score']['learner']:
                raise ValueError('Native referee returns and actual coverage ledger disagree')
            rows.append(dict(card=c,arm=row['score']['learner'],opponent=row['score']['opponent'],
                             terminal=t.get('reason',t['kind']),events_sha256=digest_json(row['events']),
                             offers=offers, requests=requests))
    output.parent.mkdir(exist_ok=True,parents=True)
    _write(output,dict(source=str(source),source_sha256=source_digest,assigned_starts=len(cards),source_progress=n,
                       fully_replayed=len(rows),complete=len(cards)==len(rows),physical_fixture=outer.facts(),
                       stationary=stationary is not None,
                       supplementary_inputs=None if stationary is None else {str(f):_hash(f) for f in stationary},
                       evaluation_scope=('Every assigned whole game' if len(rows)==len(cards) else
                                         'Chronological witness only. Do not extrapolate this prefix to the course.'),
                       curriculum='evaluation only; stock actor and opponent never read any part of this audit',
                       timing_plane_y_m=PLANE, feature_order=FEATURES, quantile_levels=QUANTILES,
                       cutpoints=dict(x=X_EDGES,z=Z_EDGES,pace=PACE_EDGES,rise=RISE_EDGES,spin_x=SPIN_X_EDGES),
                       cpu_s=process_time()-run_start,game_results=quality_groups(rows),
                       physical_coverage=quality_table([s for r in rows for s in r['offers']]), rows=rows))
    return rows


def verify_atlas(path, output, factory):
    """Remeasure candidate witnesses on full stock CAD, without using their rewards."""
    from .tt19_so101 import BLADE
    from .tt29_arm_clearance import ArmClearance
    from .tt29_rally_physics import mujoco

    atlas=_read(path)
    for parent, checksum in atlas['sources'].items():
        if _hash(Path(parent))!=checksum:
            raise ValueError('Changed attained atlas source')
    groups=defaultdict(list)
    results=[]
    with bench.centered(atlas['ready']),closing(factory(detail='cad')) as a:
        guard=ArmClearance(a.model,tolerance=0.)
        d=mujoco.MjData(a.model)
        d.qpos[:]=a.data.qpos
        axes=a._arm_ids[1][0]
        paddle=a.model.joint('learner_paddle_free').qposadr[0]
        k=a.model.geom(BLADE).id
        for j,row in enumerate(atlas['witnesses']):
            if row['kind']=='clock_pose' and min(abs(np.asarray(atlas['clocks_s'])-row['lead_s']))>a.model.opt.timestep+1e-8:
                raise ValueError('Outcome-agnostic pose is outside proposed native probe clock')
            d.qpos[axes]=row['joints_rad']
            d.qpos[paddle:paddle+7]=row['paddle_native_qpos']
            mujoco.mj_kinematics(a.model,d)
            xyz=d.geom_xpos[k].copy()
            n=d.geom_xmat[k].reshape(3,3)[:,2].copy()
            error=float(np.linalg.norm(xyz-row['blade']))
            if error>2e-8 or abs(float(n@row['normal']))<.99999999:
                raise ValueError('Archived blade witness is not true stock CAD pose')
            pad=min((q[2] for q in guard.distances(d,horizon=.025,update=False)),default=.025)
            if pad < .008-1e-8 or abs(pad-row['cad_clearance_m'])>2e-8:
                raise ValueError('Attained pose fails independent static clearance check')
            groups[row['kind']].append([*xyz,row['lead_s'],pad,*row['normal']])
            results.append(dict(index=j,context=row['kind'],source_release=row['release'],
                                actual_center=xyz.tolist(),cad_clearance_m=pad,normal_error=1.-abs(float(n@row['normal']))))
    by_kind={}
    footprints={}
    for kind,seq in groups.items():
        cell=np.column_stack([np.digitize(np.asarray(seq)[:,0],X_EDGES),np.digitize(np.asarray(seq)[:,2],Z_EDGES)])
        counts=Counter(tuple(c) for c in cell)
        footprints[kind]=set(counts)
        by_kind[kind]=dict(candidates=len(seq),range_m_and_s=distribution(seq),geometry_cells={f'{x}/{z}':i for (x,z),i in counts.items()})
    earned=footprints.get('earned',set())
    unlabelled=footprints.get('clock_pose',set())
    output.parent.mkdir(exist_ok=True,parents=True)
    _write(output,dict(source=str(path),source_sha256=_hash(path),groups=by_kind,
                       query_order=['x_m','y_m','z_m','elapsed_since_far_contact_s','cad_clearance_m','n_x','n_y','n_z'],
                       clock_cells_without_paid_witness=[list(map(int,c)) for c in sorted(unlabelled-earned)],
                       diagnostic='Independent remeasurement of the compiled stock blade and nonpenetration at the attained joint/body states. The original source certifies motor attainability on its own timeline; this audit does not certify returning another shot from another posture or full coverage of all stock configurations.',
                       each=results))


def load_module(name):
    return import_module(name if '.' in name else f'scripts.experimental.{name}')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--factory',default='tt37_opponent')
    p.add_argument('--limit',type=int)
    p.add_argument('--allow-prefix',action='store_true',help='Grade only archived complete points in order while an assigned run is ongoing')
    p.add_argument('--roster',type=Path,help='Immutable assignment with chosen deck')
    p.add_argument('--deck',default='assessment')
    p.add_argument('--save-paths',action='store_true')
    p.add_argument('--check-atlas',action='store_true',help='Positional source is an attained pose atlas, not a game tape')
    p.add_argument('--screen',action='store_true',help='Screen with exposed far-owned Atlas instance, in evaluation only')
    p.add_argument('--stationary',type=Path,nargs=2,metavar=('PLAN','ATLAS'),help='Audit deterministic zero-player diagnostic from these sealed inputs')
    a=p.parse_args()
    methods=load_module(a.factory)
    if a.check_atlas:
        verify_atlas(a.source,a.out,methods.arena)
    else:
        adapter=(lambda a:a.partner.atlas.screen) if a.screen else None
        expect=methods.draw if a.screen else None
        certificate=(dict(profile=methods.PROFILE,implementation=_hash(Path(methods.__file__)),atlas=_hash(methods.ATLAS))
                     if a.screen and a.stationary is None else None)
        grade(a.source,a.out,methods.arena,adapter,limit=a.limit,save_paths=a.save_paths,
              roster=None if not a.roster else _read(a.roster)[a.deck],
              expected_draw=expect,receiving_goals=a.screen or methods.__name__.endswith('tt37_opponent'),
              stationary=a.stationary,source_certificate=certificate,allow_prefix=a.allow_prefix)
