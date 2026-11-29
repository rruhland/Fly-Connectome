"""Check whether the centered SO-101 can be lowered without changing the table."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from . import tt63_fixtures as prior
from .tt4_transfer_trial import _hash,_read,_write
from .tt29_arm_clearance import ArmClearance
from .tt20_fixture import EDGE_BASE_INSET,EDGE_PLATE_HEIGHT
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded
from .tt39_opportunity_map import projected_height
from .tt41_shallow_grip import GripClearance
from .tt54_training_speedups import enabled
from .tt55_midline_margin import physical_contacts

ROOT=Path('artifacts/tt140_vertical_body')
PLAN=ROOT/'protocol.json'
OUT=ROOT/'geometry.json'
STOCK_COURSE=Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
STOCK_PLAN=ROOT/'stock-replay.protocol.json'
STOCK_OUT=ROOT/'stock-contact.json'
DROPS=tuple(v/1000. for v in (0,1,2,3,4,5,6,8,12,18,26,32,40,48,56,66,80,100,120,150,180))
TOL=.00015
SURVEY_GAP=.001
mpc=prior.mpc


def protocol():
    ROOT.mkdir(parents=True,exist_ok=True)
    d=dict(schema='tt140-centered-body-vertical-cad-1',drops_m=list(DROPS),
           source={str(p):_hash(p) for p in (prior.PLAN,prior.GEOMETRY,
                       Path('artifacts/tt79_impulse_fixture/protocol.json'))},
           untouched_table=True,inboard_base_m=EDGE_BASE_INSET,plate_height_m=EDGE_PLATE_HEIGHT,
           separation_tol_m=TOL,min_setback_definition='Exact stock base geometry against the actual unchanged tabletop '
                                                         'at the chosen height, with 1 mm minimum clearance',
           scope='Modify only the fixed base placement in an isolated CAD diagnostic. Do not move the table, opponent, '
                 'arm links, held paddle hardware, cameras, or their inertias. A ghost diagnostic is not a valid '
                 'new fixture. Pay no native movement trial absent a substantially different buildable stage.')
    if not PLAN.exists():_write(PLAN,d)
    if _read(PLAN)!=d:raise ValueError('Changed source fixture or commissioned geometry')
    return d


def find_first(lo,hi,ok,rounds=16):
    """Conservative edge of a monotonically feasible bounded interval."""
    if ok(lo):return lo
    if not ok(hi):return None
    for _ in range(rounds):
        m=(lo+hi)/2.
        if ok(m):hi=m
        else:lo=m
    return hi


def world_bbox(m,d,g):
    v=int(m.geom_dataid[g])
    if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError('Base was not compiled with original CAD meshes')
    a,n=m.mesh_vertadr[v],m.mesh_vertnum[v]
    xyz=m.mesh_vert[a:a+n] @ d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
    return np.vstack([xyz.min(0),xyz.max(0)])


def prior_shelves():
    d=_read(prior.GEOMETRY)
    out=[]
    for z in d['rows']:
        if not z['name'].startswith('low-shelf'):continue
        out.append(dict(name=z['name'],supported=z.get('support',{}).get('safe',z.get('static',{}).get('safe')),
                        alternate=z.get('commission'),row_summary={k:z[k] for k in (
                            'ordinary_covered','search_ready','ready_clear','fallback_ready','live_eligible',
                            'stock_ready_clear','notes') if k in z},available=list(z)))
    return out


def cad(a):
    m,d=a.model,a.data
    bid=m.body('learner_base').id
    original=m.body_pos[bid].copy()
    base=np.flatnonzero((m.geom_bodyid==bid)&(m.geom_group!=3))
    tables=[m.geom(n).id for n in a.table_panels]
    clamp=m.body('tt20_table_end_clamp').id
    clamp_geoms=np.flatnonzero(m.geom_bodyid==clamp)
    shoulder=np.flatnonzero(m.geom_bodyid==m.body('learner_shoulder').id)
    guard=ArmClearance(m,tolerance=.00015)
    def offset(drop,back=0.):
        m.body_pos[bid]=original-np.array([0.,back,drop])
        mujoco.mj_kinematics(m,d)
    def groups(geoms,others):
        values=[(mujoco.mj_geomDistance(m,d,int(i),int(j),.20,None),int(i),int(j))
                for i in geoms for j in others]
        k,i,j=min(values)
        return dict(m=float(k),a=guard.labels[i],b=guard.labels[j])
    def patched(drop,back=0.):
        offset(drop,back)
        return groups(base,tables)
    try:
        table_z=max(float(d.geom_xpos[i,2]+m.geom_size[i,2]) for i in tables)
        under=min(float(d.geom_xpos[i,2]-m.geom_size[i,2]) for i in tables)
        end=min(float(d.geom_xpos[i,1]-m.geom_size[i,1]) for i in tables)
        foot=np.vstack([world_bbox(m,d,i) for i in base])
        result=[]
        for h in DROPS:
            by=patched(h)
            current=dict(drop=h,at_original_xy_table=by,at_original_xy_clamp=groups(base,clamp_geoms),
                        at_original_xy_shoulder_table=groups(shoulder,tables),
                        stock_ready_contacts=sorted([list(q) for q in guard.violations(d)],key=lambda t:t[-1])[:3])
            if h and by['m']<SURVEY_GAP-1.e-8:
                s=find_first(0.,.125,lambda back:patched(h,back)['m']>=SURVEY_GAP-1.e-8)
                if s is not None:
                    offset(h,s)
                    current.update(min_retreat_m=s,retreated_table=groups(base,tables),
                                   retreated_stock_ready_contacts=sorted([list(q) for q in guard.violations(d)],
                                                                         key=lambda t:t[-1])[:3])
            result.append(current)
        first_crossing=find_first(0.,.012,lambda h:patched(h)['m']<0.)
        tolerated_crossing=find_first(0.,.012,lambda h:patched(h)['m']< -TOL)
        first_underclear=find_first(.100,.170,lambda h:patched(h)['m']>=0.)
        return dict(base_origin=original.tolist(),table_top_m=table_z,table_underside_m=under,table_end_y_m=end,
                    base_min=foot.min(0).tolist(),base_max=foot.max(0).tolist(),rows=result,
                    first_aligned_penetration_m=first_crossing,
                    max_z_only_down_before_penetration_m=tolerated_crossing,
                    first_aligned_clear_below_table_m=first_underclear)
    finally:offset(0.)


def survey():
    protocol()
    ready=_read(prior.PLAN)['ready']
    with mpc.centered(ready):
        a=mpc.arena(width=64,height=48,detail='cad')
        try:res=cad(a)
        finally:a.close()
    d=dict(protocol=_hash(PLAN),previous_shelves=prior_shelves(),**res)
    _write(OUT,d)
    print('aligned threshold',d['max_z_only_down_before_penetration_m'],
          'footprint bounds',d['base_min'],d['base_max'],'table underside',d['table_underside_m'],flush=True)
    for r in d['rows']:
        print(r['drop'],r['at_original_xy_table']['m'],r.get('min_retreat_m'),
              r['at_original_xy_shoulder_table']['m'],flush=True)


def stock_plan():
    protocol()
    source=_read(STOCK_COURSE)
    if len(source['rows'])!=192:raise ValueError('Use the exact 192 native original-body points')
    cases=[];observations={};seen=set()
    for i,(c,r) in enumerate(zip(source['cards'],source['rows'])):
        for o in r['placements']['delivered']:
            line=o.get('receive_line')
            if not line:continue
            x=line['xyz'][0]
            z=float(projected_height(line));center=abs(x)<.10
            h='low' if z<1. else 'higher'
            group=('central-' if center else 'wing-')+h
            a=observations.setdefault(group,dict(offers=0,contacts=0,legal=0))
            a['offers']+=1;a['contacts']+=bool(o['near_contact']);a['legal']+=bool(o['near_landed'])
            if not o['near_contact']:continue
            role=None
            if group=='central-low':role=group
            elif group=='wing-low' and group not in seen:role=group
            elif group=='central-higher' and z>=1.047 and group not in seen:role='central-routine'
            if role:
                seen.add(group)
                cases.append(dict(i=i,id=c['id'],leg=o['leg'],role=role,x=x,height=z,
                                  legal=bool(o['near_landed']),contact=o['near_contact']))
    if len([r for r in cases if r['role']=='central-low'])!=10 or not {'central-higher','wing-low'}<=seen:
        raise ValueError('Archive is not the expected complete stock course')
    d=dict(geometry=_hash(OUT),source_sha256=_hash(STOCK_COURSE),cases=cases,observations=observations,
           rule='Audit all ten native observed stock contacts below 1 m at x within 10 cm. Two independent contrast '
                'roles use the first measured touch in archive order on a low wing and a routine central offer '
                '(>=1.047 m), with no landing or successful-return requirement. CAD and truth are evaluator-only. '
                'Do not alter the original mount, shot, random goal or issued controls. These physically realized '
                'cases are diagnostic, not samples of a new donor.')
    if not STOCK_PLAN.exists():_write(STOCK_PLAN,d)
    if _read(STOCK_PLAN)!=d:raise ValueError('Changed exact native stock contact roster')
    return d,source


def replay_stock():
    p,source=stock_plan()
    signature=dict(protocol=_hash(STOCK_PLAN),source=_hash(STOCK_COURSE))
    book=_read(STOCK_OUT) if STOCK_OUT.exists() else dict(**signature,rows=[])
    if any(book[k]!=v for k,v in signature.items()):raise ValueError('Replay carry changed')
    with enabled(),mpc.centered(source['ready']):
        a=mpc.arena(width=64,height=48,detail='cad')
        guard=GripClearance(a.model,stock=True)
        try:
            for q in p['cases'][len(book['rows']):]:
                c=source['cards'][q['i']];r=source['rows'][q['i']]
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
                guarded(a,guard)
                k=q['leg'];o=r['placements']['delivered'][k]
                nxt=r['placements']['delivered'][k+1:k+2]
                stop=nxt[0]['near_bounce']['step']+1 if nxt and nxt[0].get('near_bounce') else len(r['actions'])
                hits=[]
                with physical_contacts(a,hits):
                    for u in r['actions'][:stop]:a.exchange(u,mpc.FAR_COMMAND)
                expected=[e for e in r['events'] if e['time']<=a.data.time+1.e-8]
                if digest_json(a.events)!=digest_json(expected):raise ValueError('Original native event tape differed')
                t=o['near_contact']['time']
                hit=next(v for v in hits if v['side']==1 and abs(v['time_s']-t)<1.e-7)
                departure=next((e for e in a.events if e.get('collider')=='learner_racket' and t<e['time']<t+.10),None)
                clear=a.clearance_result()
                if clear['samples']!=round(a.data.time/a.model.opt.timestep):raise ValueError('Stock CAD skipped a solver step')
                book['rows'].append(dict(**q,native=hit,departure=departure,interior=bool(hit['radial_m']<=.058
                    and abs(hit['face_alignment'])>=.75),clearance=clear,answered=bool(q['legal'] and nxt and nxt[0].get('near_bounce')),
                    event_sha256=digest_json(expected),ticks=stop))
                book['complete']=len(book['rows'])==len(p['cases'])
                _write(STOCK_OUT,book)
                print('original',q['id'],k,q['role'],round(1000*hit['radial_m'],2),q['legal'],clear['penetration_samples'],flush=True)
        finally:a.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('plan','geometry','stock-plan','stock-replay'))
    a=p.parse_args()
    {'plan':protocol,'geometry':survey,'stock-plan':stock_plan,'stock-replay':replay_stock}[a.stage]()
